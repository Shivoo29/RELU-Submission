from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
import sqlite3, json, os, re, time, requests, asyncio
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from thefuzz import fuzz
import warnings
from bs4 import XMLParsedAsHTMLWarning
warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

load_dotenv()

# ---- CONFIG ----
API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"

app = FastAPI(title="Company Research Agent")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ---- WebSocket log broadcaster ----
class LogBroadcaster:
    def __init__(self):
        self.connections: list[WebSocket] = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.connections.append(ws)

    def disconnect(self, ws: WebSocket):
        self.connections.remove(ws)

    async def broadcast(self, msg: str):
        for ws in self.connections[:]:
            try:
                await ws.send_text(msg)
            except:
                self.connections.remove(ws)

broadcaster = LogBroadcaster()

@app.websocket("/ws/logs")
async def ws_logs(ws: WebSocket):
    await broadcaster.connect(ws)
    try:
        while True:
            await ws.receive_text()
    except WebSocketDisconnect:
        broadcaster.disconnect(ws)

def log(msg: str):
    print(msg)
    asyncio.run(broadcaster.broadcast(msg))

# ---- DB ----
DB_PATH = "results.db"
def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""CREATE TABLE IF NOT EXISTS companies (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        url TEXT UNIQUE,
        website_name TEXT,
        company_name TEXT,
        data TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""")
    conn.commit()
    conn.close()
init_db()

# ---- SCRAPING ----
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}
RELEVANT_KEYWORDS = ["about", "contact", "services", "team", "company", "solution", "product", "who we are"]

def fetch_page(url, timeout=10):
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout, allow_redirects=True, verify=False)
        resp.raise_for_status()
        return resp.text, resp.url
    except:
        return None, None

def extract_relevant_links(base_url, soup, max_links=3):
    base_domain = urlparse(base_url).netloc
    scored = []
    for a in soup.find_all("a", href=True):
        try:
            href = a.get("href")
            if not href:
                continue
            href = href.strip()
            text = a.get_text(strip=True).lower()
            full_url = urljoin(base_url, href)
            if urlparse(full_url).netloc != base_domain:
                continue
            if href.startswith(("#", "javascript:", "mailto:", "tel:")):
                continue
            score = max(fuzz.partial_ratio(text, kw) for kw in RELEVANT_KEYWORDS)
            if score > 55:
                scored.append((score, full_url))
        except:
            continue
    seen, results = set(), []
    for score, url in sorted(scored, reverse=True):
        if url not in seen:
            seen.add(url)
            results.append(url)
        if len(results) >= max_links:
            break
    return results

def clean_html(html, max_chars=6000):
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript", "iframe"]):
        tag.decompose()
    for tag in soup.find_all(True):
        try:
            if not hasattr(tag, 'attrs') or tag.attrs is None:
                continue
            cls = " ".join(tag.get("class", [])).lower()
            tid = (tag.get("id") or "").lower()
            if any(kw in cls or kw in tid for kw in ["cookie", "banner", "popup", "modal", "overlay", "gdpr"]):
                tag.decompose()
        except:
            continue
    text = soup.get_text(separator=" ", strip=True)
    text = re.sub(r'\s+', ' ', text).strip()
    return text[:max_chars]

def try_sitemap(base_url):
    try:
        resp = requests.get(urljoin(base_url, "/sitemap.xml"), headers=HEADERS, timeout=8, verify=False)
        if resp.status_code == 200:
            soup = BeautifulSoup(resp.text, "lxml-xml")
            urls = [loc.text for loc in soup.find_all("loc")]
            relevant = []
            for u in urls:
                path = urlparse(u).path.lower()
                if any(fuzz.partial_ratio(path, kw) > 60 for kw in RELEVANT_KEYWORDS):
                    relevant.append(u)
            return relevant[:3]
    except:
        pass
    return []

def call_gemini(prompt: str, retries=3) -> str:
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.1, "maxOutputTokens": 3000}
    }
    headers = {"Content-Type": "application/json", "x-goog-api-key": API_KEY}
    for attempt in range(retries):
        try:
            resp = requests.post(GEMINI_URL, json=payload, headers=headers, timeout=60)
            if resp.status_code == 429:
                time.sleep(15 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(10)
    return None

def _enforce_schema(data: dict, url: str) -> dict:
    return {
        "website_name": str(data.get("website_name") or urlparse(url).netloc),
        "company_name": str(data.get("company_name") or data.get("website_name") or ""),
        "address": str(data.get("address") or ""),
        "mobile_number": str(data.get("mobile_number") or ""),
        "mail": list(data.get("mail") or []),
        "core_service": str(data.get("core_service") or ""),
        "target_customer": str(data.get("target_customer") or ""),
        "probable_pain_point": str(data.get("probable_pain_point") or ""),
        "outreach_opener": str(data.get("outreach_opener") or ""),
    }

def _make_empty(url: str) -> dict:
    return {
        "website_name": urlparse(url).netloc,
        "company_name": "", "address": "", "mobile_number": "",
        "mail": [], "core_service": "", "target_customer": "",
        "probable_pain_point": "", "outreach_opener": "",
    }

def enrich_company(url: str, log_fn=print) -> dict:
    log_fn(f"[→] Fetching homepage: {url}")
    html, final_url = fetch_page(url)
    if not html:
        alt = url.replace("https://", "http://") if url.startswith("https://") else url.replace("http://", "https://")
        html, final_url = fetch_page(alt)
    if not html:
        log_fn(f"[WARN] Could not fetch {url}")
        return _make_empty(url)

    base_url = final_url if final_url else url
    soup = BeautifulSoup(html, "html.parser")
    homepage_text = clean_html(html, max_chars=4000)
    log_fn(f"[✓] Homepage fetched — {len(homepage_text)} chars")

    relevant_urls = try_sitemap(base_url)
    if not relevant_urls:
        relevant_urls = extract_relevant_links(base_url, soup, max_links=3)
    log_fn(f"[→] Subpages found: {relevant_urls}")

    extra_texts = []
    for sub_url in relevant_urls[:2]:
        time.sleep(1.5)
        sub_html, _ = fetch_page(sub_url)
        if sub_html:
            extra_texts.append(clean_html(sub_html, max_chars=2500))
            log_fn(f"[✓] Scraped: {sub_url}")
        else:
            log_fn(f"[WARN] Skipped: {sub_url}")

    combined_text = f"[HOMEPAGE]\n{homepage_text}\n\n"
    for i, t in enumerate(extra_texts):
        combined_text += f"[SUBPAGE {i+1}]\n{t}\n\n"
    combined_text = combined_text[:9000]
    log_fn(f"[→] Total text: {len(combined_text)} chars — sending to Gemini...")

    prompt = f"""You are a B2B research analyst. Extract ONLY information EXPLICITLY present in the text below.

CRITICAL RULES:
- If a field is NOT found, return empty string "" or empty list [] — NEVER invent data
- Extract emails and phone numbers ONLY if literally visible in the text
- Do NOT hallucinate any details

Website URL: {url}

Text:
{combined_text}

Return ONLY a valid JSON object, no markdown, no explanation, no backticks:
{{
  "website_name": "short brand name",
  "company_name": "full legal company name if found, else brand name",
  "address": "full address if found, else empty string",
  "mobile_number": "phone number if found, else empty string",
  "mail": ["emails found, empty list if none"],
  "core_service": "1-2 sentence description of primary service or product",
  "target_customer": "who they serve — industry, size, type",
  "probable_pain_point": "inferred pain point their customers face",
  "outreach_opener": "personalized 2-sentence cold outreach opener"
}}"""

    raw = call_gemini(prompt)
    if not raw:
        log_fn("[ERROR] Gemini returned no response")
        return _make_empty(url)

    try:
        raw = re.sub(r'```json\s*', '', raw)
        raw = re.sub(r'```\s*', '', raw)
        raw = raw.strip()
        data = json.loads(raw)
        result = _enforce_schema(data, url)
        log_fn(f"[✅] Done: {result['company_name'] or result['website_name']}")
        return result
    except Exception as e:
        log_fn(f"[ERROR] Parse failed: {e}")
        return _make_empty(url)

# ---- API ----
class EnrichRequest(BaseModel):
    url: str
    website_name: str = ""

@app.post("/enrich")
async def enrich_endpoint(req: EnrichRequest):
    url = req.url.strip()
    if not url.startswith("http"):
        url = "https://" + url

    logs = []
    def log_fn(msg):
        logs.append(msg)
        print(msg)
        # fire and forget broadcast
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                asyncio.ensure_future(broadcaster.broadcast(msg))
        except:
            pass

    try:
        data = enrich_company(url, log_fn=log_fn)
        if req.website_name:
            data["website_name"] = req.website_name
        conn = sqlite3.connect(DB_PATH)
        conn.execute("""INSERT INTO companies (url, website_name, company_name, data)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(url) DO UPDATE SET data=excluded.data, website_name=excluded.website_name""",
            (url, data["website_name"], data["company_name"], json.dumps(data)))
        conn.commit()
        conn.close()
        return {"status": "success", "data": data, "logs": logs}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/results")
def get_results():
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT data FROM companies ORDER BY created_at DESC").fetchall()
    conn.close()
    return [json.loads(r[0]) for r in rows]

@app.get("/", response_class=HTMLResponse)
def frontend():
    return HTML_PAGE

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Company Research Agent</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Segoe UI',sans-serif;background:#0f172a;color:#e2e8f0;min-height:100vh}
.container{max-width:1200px;margin:0 auto;padding:2rem}
h1{color:#38bdf8;font-size:1.8rem;margin-bottom:.3rem}
.subtitle{color:#94a3b8;margin-bottom:2rem}
.card{background:#1e293b;border-radius:12px;padding:1.5rem;margin-bottom:1.5rem;border:1px solid #334155}
.card h2{color:#7dd3fc;margin-bottom:1rem;font-size:1.1rem}
.input-row{display:flex;gap:.75rem;flex-wrap:wrap}
input[type=text]{flex:1;min-width:200px;padding:.6rem 1rem;border-radius:8px;border:1px solid #475569;background:#0f172a;color:#e2e8f0;font-size:.95rem}
input[type=text]:focus{outline:none;border-color:#38bdf8}
button{padding:.6rem 1.4rem;border-radius:8px;border:none;cursor:pointer;font-weight:600;font-size:.9rem;transition:all .2s}
.btn-primary{background:#0ea5e9;color:#fff}
.btn-primary:hover{background:#38bdf8}
.btn-secondary{background:#334155;color:#e2e8f0}
.btn-secondary:hover{background:#475569}
.btn-primary:disabled{background:#475569;cursor:not-allowed}

/* TERMINAL */
.terminal{background:#000;border:1px solid #1e3a5f;border-radius:8px;padding:1rem;margin-top:1rem;display:none;font-family:'Courier New',monospace;font-size:.8rem;height:180px;overflow-y:auto}
.terminal.active{display:block}
.terminal-header{color:#64748b;margin-bottom:.5rem;font-size:.75rem}
.log-line{margin:.15rem 0;line-height:1.4}
.log-line.info{color:#38bdf8}
.log-line.success{color:#22c55e}
.log-line.warn{color:#f59e0b}
.log-line.error{color:#ef4444}
.log-line.default{color:#94a3b8}
.cursor{display:inline-block;width:8px;height:14px;background:#38bdf8;animation:blink 1s step-end infinite;vertical-align:middle}
@keyframes blink{50%{opacity:0}}

.status{margin-top:.75rem;padding:.6rem 1rem;border-radius:8px;font-size:.9rem;display:none}
.status.success{background:#14532d;border:1px solid #22c55e;color:#86efac;display:block}
.status.error{background:#4c1d1d;border:1px solid #ef4444;color:#fca5a5;display:block}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(460px,1fr));gap:1rem;margin-top:1rem}
.result-card{background:#0f172a;border:1px solid #334155;border-radius:10px;padding:1.2rem}
.result-card h3{color:#38bdf8;font-size:1rem;margin-bottom:.75rem}
.field{margin-bottom:.5rem;font-size:.88rem}
.field-label{color:#64748b;font-size:.75rem;text-transform:uppercase;letter-spacing:.05em;margin-bottom:.15rem}
.field-value{color:#cbd5e1;line-height:1.5}
.tag{display:inline-block;background:#1e40af;color:#bfdbfe;padding:.2rem .6rem;border-radius:20px;font-size:.78rem;margin:.15rem .15rem 0 0}
.empty{color:#475569;text-align:center;padding:2rem;font-style:italic}
.inline-result{margin-top:1rem}
</style>
</head>
<body>
<div class="container">
  <h1>🔍 Company Research Agent</h1>
  <p class="subtitle">AI-powered B2B prospect enrichment — scrapes & analyzes company websites instantly</p>

  <div class="card">
    <h2>⚡ Enrich a Company</h2>
    <div class="input-row">
      <input type="text" id="websiteName" placeholder="Website Label (optional)" style="max-width:220px">
      <input type="text" id="urlInput" placeholder="https://company.com">
      <button class="btn-primary" id="enrichBtn" onclick="enrichCompany()">🚀 Enrich</button>
    </div>

    <!-- TERMINAL -->
    <div class="terminal" id="terminal">
      <div class="terminal-header">▶ agent log</div>
      <div id="terminalBody"></div>
    </div>

    <div class="status" id="enrichStatus"></div>
    <div class="inline-result" id="inlineResult"></div>
  </div>

  <div class="card">
    <h2>📊 All Enriched Companies</h2>
    <button class="btn-secondary" onclick="loadResults()">🔄 Show All Results</button>
    <div id="resultsContainer"></div>
  </div>
</div>

<script>
let ws = null;

function connectWS() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  ws = new WebSocket(`${proto}://${location.host}/ws/logs`);
  ws.onmessage = (e) => addLog(e.data);
  ws.onclose = () => setTimeout(connectWS, 2000);
}
connectWS();

function addLog(msg) {
  const body = document.getElementById('terminalBody');
  const line = document.createElement('div');
  line.className = 'log-line ' + getLogClass(msg);
  line.textContent = '> ' + msg;
  body.appendChild(line);
  body.scrollTop = body.scrollHeight;
}

function getLogClass(msg) {
  if (msg.includes('[✅]') || msg.includes('[✓]')) return 'success';
  if (msg.includes('[WARN]')) return 'warn';
  if (msg.includes('[ERROR]')) return 'error';
  if (msg.includes('[→]')) return 'info';
  return 'default';
}

function clearTerminal() {
  document.getElementById('terminalBody').innerHTML = '';
}

async function enrichCompany() {
  const url = document.getElementById('urlInput').value.trim();
  const name = document.getElementById('websiteName').value.trim();
  if (!url) return alert('Please enter a URL');

  const btn = document.getElementById('enrichBtn');
  const status = document.getElementById('enrichStatus');
  const resultDiv = document.getElementById('inlineResult');
  const terminal = document.getElementById('terminal');

  btn.disabled = true;
  resultDiv.innerHTML = '';
  status.style.display = 'none';
  terminal.className = 'terminal active';
  clearTerminal();
  addLog('Starting enrichment for: ' + url);

  try {
    const res = await fetch('/enrich', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({url, website_name: name})
    });
    const json = await res.json();
    if (!res.ok) throw new Error(json.detail || 'Enrichment failed');

    // also render logs from response in case WS missed any
    if (json.logs) json.logs.forEach(l => addLog(l));
    addLog('✅ Enrichment complete!');

    status.className = 'status success';
    status.innerHTML = '✅ Enrichment complete!';
    resultDiv.innerHTML = renderCard(json.data);
  } catch(e) {
    addLog('ERROR: ' + e.message);
    status.className = 'status error';
    status.innerHTML = '❌ Error: ' + e.message;
  } finally {
    btn.disabled = false;
  }
}

async function loadResults() {
  const container = document.getElementById('resultsContainer');
  container.innerHTML = '<p style="color:#94a3b8;margin-top:1rem">Loading...</p>';
  try {
    const res = await fetch('/results');
    const data = await res.json();
    if (!data.length) {
      container.innerHTML = '<p class="empty">No results yet. Enrich some companies first!</p>';
      return;
    }
    container.innerHTML = '<div class="grid">' + data.map(renderCard).join('') + '</div>';
  } catch(e) {
    container.innerHTML = '<p class="empty">Failed to load: ' + e.message + '</p>';
  }
}

function renderCard(d) {
  const emails = Array.isArray(d.mail) ? d.mail : [];
  return `<div class="result-card">
    <h3>${esc(d.company_name || d.website_name)}</h3>
    ${field('🌐 Website', d.website_name)}
    ${field('📍 Address', d.address)}
    ${field('📞 Phone', d.mobile_number)}
    ${emails.length ? `<div class="field"><div class="field-label">📧 Email</div><div>${emails.map(e => `<span class="tag">${esc(e)}</span>`).join('')}</div></div>` : ''}
    ${field('🎯 Core Service', d.core_service)}
    ${field('👥 Target Customer', d.target_customer)}
    ${field('⚠️ Pain Point', d.probable_pain_point)}
    ${field('💬 Outreach Opener', d.outreach_opener)}
  </div>`;
}

function field(label, val) {
  if (!val) return '';
  return `<div class="field"><div class="field-label">${label}</div><div class="field-value">${esc(val)}</div></div>`;
}

function esc(s) {
  return String(s || '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
}
</script>
</body>
</html>"""