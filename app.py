"""
Stock News Analyzer — FREE edition (Groq)
=========================================
Paste a news article URL -> the app fetches the page, then a free Groq-hosted
model analyzes it and returns the stocks mentioned, related peers, market
impact, and sentiment.

SETUP
-----
1. pip install flask groq requests beautifulsoup4 python-dotenv
2. Get a FREE key at https://console.groq.com/keys  (it starts with 'gsk_')
3. Create a .env file next to this one containing:
       GROQ_API_KEY=gsk_your-key-here
4. python app.py
5. Open http://localhost:5000
"""

import json
import os
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from flask import Flask, request, jsonify
from groq import Groq

# Load the .env file that sits right next to this script.
load_dotenv(Path(__file__).with_name(".env"))

API_KEY = os.environ.get("GROQ_API_KEY")
if not API_KEY:
    raise RuntimeError(
        "GROQ_API_KEY not found.\n"
        "Make sure a file named EXACTLY '.env' (not '.env.txt') sits in the "
        "same folder as app.py and contains this single line:\n"
        "    GROQ_API_KEY=gsk_your_real_key_here\n"
        "Get a free key at https://console.groq.com/keys (it starts with 'gsk_')."
    )

app = Flask(__name__)
client = Groq(api_key=API_KEY)

# Free Groq model. If you hit a rate limit, switch to "llama-3.1-8b-instant".
MODEL = "llama-3.3-70b-versatile"


def fetch_article(url: str):
    """Download the page and pull out the readable text."""
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    }
    r = requests.get(url, headers=headers, timeout=20)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "html.parser")

    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form", "noscript"]):
        tag.decompose()

    title = soup.title.string.strip() if soup.title and soup.title.string else ""
    text = " ".join(soup.get_text(separator=" ").split())
    return title, text[:30000]


# ── Real market-data verification (Yahoo Finance, no API key needed) ──────────
_UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
       "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36"}


def _yahoo_quote(symbol: str):
    """Return real data for a symbol, or None if it isn't a listed security."""
    try:
        url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?interval=1d&range=1d"
        r = requests.get(url, headers=_UA, timeout=8)
        if r.status_code != 200:
            return None
        res = (r.json().get("chart") or {}).get("result")
        if not res:
            return None
        meta = res[0].get("meta", {})
        price = meta.get("regularMarketPrice")
        if price is None:
            return None
        return {
            "ticker": meta.get("symbol", symbol),
            "price": round(float(price), 2),
            "currency": meta.get("currency", ""),
            "exchange": meta.get("exchangeName", ""),
        }
    except Exception:  # noqa: BLE001
        return None


def _search_symbol(name: str):
    """Find a company's real exchange symbol from its name via Yahoo search."""
    try:
        url = "https://query1.finance.yahoo.com/v1/finance/search?q=" + requests.utils.quote(name)
        r = requests.get(url, headers=_UA, timeout=8)
        if r.status_code != 200:
            return None
        for q in (r.json().get("quotes") or []):
            if q.get("quoteType") == "EQUITY" and q.get("symbol"):
                return q["symbol"]
    except Exception:  # noqa: BLE001
        return None
    return None


def verify_stock(st: dict):
    """Resolve a stock to real market data. Returns the enriched stock, or None
    if it can't be confirmed as a real listed company."""
    ticker = (st.get("ticker") or "").strip().upper()
    name = (st.get("company") or "").strip()

    # 1) Try the model's ticker, including Indian NSE/BSE variants.
    candidates = []
    if ticker:
        candidates.append(ticker)
        if "." not in ticker:
            candidates += [ticker + ".NS", ticker + ".BO"]
    for sym in candidates:
        data = _yahoo_quote(sym)
        if data:
            st.update(data)
            return st

    # 2) Fall back to resolving by company name (more reliable for Indian stocks).
    if name:
        sym = _search_symbol(name)
        if sym:
            data = _yahoo_quote(sym)
            if data:
                st.update(data)
                return st
    return None


def build_prompt(url: str, title: str, body: str) -> str:
    return f"""You are an equity research analyst. Analyze the news article below. Identify EVERY publicly traded company named anywhere in the article, infer the likely market impact, and judge sentiment.

URL: {url}
HEADLINE: {title}

ARTICLE TEXT:
\"\"\"
{body}
\"\"\"

Respond with ONLY a valid JSON object using this exact schema:

{{
  "article": {{ "title": "string", "source": "publication name if known", "summary": "2-3 sentence neutral summary" }},
  "primaryStocks": [
    {{ "ticker": "SYMBOL", "company": "Full Co. Name", "sentiment": "positive|negative|neutral", "confidence": 0-100, "reasoning": "1-2 sentences on why this article is bullish/bearish/neutral for this stock" }}
  ],
  "relatedStocks": [
    {{ "ticker": "SYMBOL", "company": "Full Co. Name", "sentiment": "positive|negative|neutral", "relationship": "short note on how it relates (competitor, supplier, same sector, etc.)" }}
  ],
  "marketImpact": {{ "summary": "2-4 sentences on likely impact", "sectors": ["sector1","sector2"], "magnitude": "high|medium|low", "timeframe": "short-term|medium-term|long-term" }},
  "overallSentiment": "positive|negative|neutral"
}}

Rules: List EVERY publicly traded company that is named in the article under primaryStocks — do not leave any out, and do not cap the count. If a ticker is uncertain, use your best estimate and lower the confidence. If the article names no public companies, return empty arrays and explain in the summary. primaryStocks = every company actually named in the article; relatedStocks = peer companies NOT named in the article (up to 6)."""


@app.route("/analyze", methods=["POST"])
def analyze():
    url = (request.json or {}).get("url", "").strip()
    if not url.startswith(("http://", "https://")):
        return jsonify({"error": "Please enter a full URL starting with http:// or https://"}), 400

    # 1) Fetch the article
    try:
        title, body = fetch_article(url)
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": f"Couldn't fetch that page (it may block bots or require login): {e}"}), 502

    if len(body) < 200:
        return jsonify({"error": "Couldn't read enough text from that page. It may be paywalled or load content with JavaScript."}), 502

    # 2) Analyze with Groq (JSON mode)
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "You are a precise financial analyst that responds only with valid JSON."},
                {"role": "user", "content": build_prompt(url, title, body)},
            ],
            response_format={"type": "json_object"},
            temperature=0.3,
            max_tokens=4000,
        )
        text = resp.choices[0].message.content or ""
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end == -1:
            return jsonify({"error": "The model didn't return readable analysis. Try another article."}), 502
        data = json.loads(text[start:end + 1])

        # Check every suggested stock against real market data. This drops
        # fabricated tickers and attaches the true exchange symbol + live price.
        # Related stocks that can't be verified are removed entirely; primary
        # stocks (named in the article) are kept even if no price is found.
        for key, drop_unverified in (("primaryStocks", False), ("relatedStocks", True)):
            cleaned = []
            for st in (data.get(key) or []):
                verified = verify_stock(dict(st))
                if verified:
                    cleaned.append(verified)
                elif not drop_unverified:
                    cleaned.append(st)
            data[key] = cleaned

        return jsonify(data)
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": str(e)}), 500


@app.route("/")
def index():
    return PAGE


# ── Inline frontend ──────────────────────────────────────────────────────────
PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>The Ticker Tape</title>
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,600;9..144,900&family=Newsreader:ital,opsz,wght@0,6..72,400;0,6..72,500&family=JetBrains+Mono:wght@400;500;700&display=swap');
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:'Newsreader',Georgia,serif;color:#ece7da;min-height:100vh;padding:0 0 80px;
  background:radial-gradient(1200px 500px at 80% -10%,rgba(232,176,75,.10),transparent 60%),linear-gradient(180deg,#0d0e10,#0a0a0c)}
.wrap{max-width:940px;margin:0 auto;padding:0 24px}
.mast{border-bottom:1px solid rgba(232,176,75,.28);padding:40px 0 22px;margin-bottom:30px}
.kick{font-family:'JetBrains Mono',monospace;font-size:11px;letter-spacing:.32em;text-transform:uppercase;color:#e8b04b;display:flex;align-items:center;gap:10px}
.pulse{width:7px;height:7px;border-radius:50%;background:#5ccb8f;box-shadow:0 0 8px #5ccb8f;animation:blink 1.8s infinite}
@keyframes blink{0%,100%{opacity:1}50%{opacity:.25}}
h1{font-family:'Fraunces',serif;font-weight:900;font-size:clamp(34px,6vw,58px);line-height:.95;letter-spacing:-.02em;margin:14px 0 8px}
h1 em{font-style:italic;color:#e8b04b}
.sub{font-size:17px;color:#9a958a;max-width:560px;line-height:1.5}
.form{display:flex;gap:12px;margin-bottom:12px;flex-wrap:wrap}
input{flex:1;min-width:240px;background:rgba(255,255,255,.03);border:1px solid rgba(255,255,255,.12);border-radius:10px;
  padding:16px 18px;color:#ece7da;font-family:'JetBrains Mono',monospace;font-size:14px}
input::placeholder{color:#6b675f}
input:focus{outline:none;border-color:#e8b04b;background:rgba(232,176,75,.05)}
button{background:#e8b04b;color:#0a0a0c;border:none;border-radius:10px;padding:0 30px;font-family:'JetBrains Mono',monospace;
  font-weight:700;font-size:13px;letter-spacing:.08em;text-transform:uppercase;cursor:pointer;transition:transform .12s,box-shadow .2s}
button:hover:not(:disabled){transform:translateY(-2px);box-shadow:0 8px 24px rgba(232,176,75,.3)}
button:disabled{opacity:.5;cursor:not-allowed}
.hint{font-family:'JetBrains Mono',monospace;font-size:11px;color:#6b675f}
.loading{text-align:center;padding:70px 0;font-family:'JetBrains Mono',monospace;color:#e8b04b;letter-spacing:.2em;font-size:13px}
.bars{display:flex;gap:5px;justify-content:center;align-items:flex-end;height:40px;margin-bottom:18px}
.bars span{width:6px;background:#e8b04b;border-radius:2px;animation:eq 1s ease-in-out infinite}
.bars span:nth-child(2){animation-delay:.15s}.bars span:nth-child(3){animation-delay:.3s}
.bars span:nth-child(4){animation-delay:.45s}.bars span:nth-child(5){animation-delay:.6s}
@keyframes eq{0%,100%{height:8px}50%{height:38px}}
.error{border:1px solid rgba(240,113,106,.4);background:rgba(240,113,106,.08);border-radius:10px;padding:18px 20px;color:#f0a39e;margin-top:24px}
.sec{margin-top:34px}
.sechd{font-family:'JetBrains Mono',monospace;font-size:11px;letter-spacing:.28em;text-transform:uppercase;color:#9a958a;
  padding-bottom:10px;border-bottom:1px solid rgba(255,255,255,.09);margin-bottom:16px;display:flex;justify-content:space-between}
.sechd span{color:#e8b04b}
.card{background:rgba(255,255,255,.025);border:1px solid rgba(255,255,255,.08);border-radius:10px;padding:20px 22px}
.card.lead{border-left:3px solid #e8b04b}
.card h2{font-family:'Fraunces',serif;font-weight:600;font-size:22px;line-height:1.2;margin-bottom:8px}
.src{font-family:'JetBrains Mono',monospace;font-size:11px;color:#e8b04b;letter-spacing:.1em;text-transform:uppercase}
.muted{color:#c4bfb3;font-size:16px;line-height:1.6;margin-top:10px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:14px}
.stock{background:rgba(255,255,255,.025);border:1px solid rgba(255,255,255,.08);border-radius:10px;padding:18px 20px}
.top{display:flex;justify-content:space-between;align-items:flex-start;gap:10px}
.tick{font-family:'JetBrains Mono',monospace;font-weight:700;font-size:20px}
.co{font-size:14px;color:#9a958a;margin-top:2px}
.price{font-family:'JetBrains Mono',monospace;font-weight:700;font-size:13px;color:#5ccb8f;margin-top:4px}
.badge{font-family:'JetBrains Mono',monospace;font-size:10px;font-weight:700;letter-spacing:.1em;text-transform:uppercase;
  padding:5px 9px;border-radius:6px;white-space:nowrap;display:inline-flex;align-items:center;gap:6px}
.dot{width:6px;height:6px;border-radius:50%}
.reason{font-size:15px;color:#c4bfb3;line-height:1.55;margin-top:11px}
.rel{font-family:'JetBrains Mono',monospace;font-size:11px;color:#8a8579;margin-top:9px}
.conf{margin-top:12px}
.conflbl{font-family:'JetBrains Mono',monospace;font-size:9px;letter-spacing:.14em;text-transform:uppercase;color:#6b675f;display:flex;justify-content:space-between;margin-bottom:5px}
.confbar{height:4px;background:rgba(255,255,255,.08);border-radius:3px;overflow:hidden}
.conffill{height:100%;border-radius:3px}
.tags{display:flex;gap:8px;flex-wrap:wrap;margin-top:14px}
.tag{font-family:'JetBrains Mono',monospace;font-size:11px;padding:5px 11px;border-radius:20px;background:rgba(232,176,75,.1);border:1px solid rgba(232,176,75,.25);color:#e8b04b}
.meta{display:flex;gap:28px;flex-wrap:wrap;margin-top:16px;padding-top:14px;border-top:1px solid rgba(255,255,255,.07)}
.meta .l{font-family:'JetBrains Mono',monospace;font-size:9px;letter-spacing:.16em;text-transform:uppercase;color:#6b675f}
.meta .v{font-family:'JetBrains Mono',monospace;font-weight:700;font-size:14px;margin-top:4px}
.overall{display:flex;align-items:center;gap:16px}
.ring{width:56px;height:56px;border-radius:50%;display:grid;place-items:center;flex-shrink:0;font-family:'JetBrains Mono',monospace;font-size:22px}
.ot{font-family:'Fraunces',serif;font-size:24px;font-weight:600}
.disc{margin-top:38px;font-size:13px;color:#6b675f;line-height:1.6;font-style:italic;border-top:1px solid rgba(255,255,255,.07);padding-top:18px}
</style>
</head>
<body>
<div class="wrap">
  <div class="mast">
    <div class="kick"><span class="pulse"></span> Market Intelligence ·</div>
    <h1>The News Analyzer for  <em> stocks</em></h1>
    <p class="sub">Paste any financial news link. We read the story and surface the stocks, their peers, the likely market impact, and the mood of the market.</p>
  </div>
  <div class="form">
    <input id="url" placeholder="https://example.com/markets/article…" onkeydown="if(event.key==='Enter')go()">
    <button id="btn" onclick="go()">Analyze</button>
  </div>
  <div class="hint">Works best with public news articles. Press Enter to run.</div>
  <div id="out"></div>
</div>

<script>
const SENT={positive:{label:'Positive',color:'#5ccb8f',bg:'rgba(92,203,143,.12)',sym:'▲'},
            negative:{label:'Negative',color:'#f0716a',bg:'rgba(240,113,106,.12)',sym:'▼'},
            neutral:{label:'Neutral',color:'#c9b58a',bg:'rgba(201,181,138,.12)',sym:'■'}};
const MAG={high:'#f0716a',medium:'#e8b04b',low:'#5ccb8f'};
const CUR={INR:'₹',USD:'$',EUR:'€',GBP:'£',JPY:'¥'};
const cur=c=>CUR[c]||(c?c+' ':'');
const fmt=n=>Number(n).toLocaleString();
const sent=s=>SENT[(s||'neutral').toLowerCase()]||SENT.neutral;
const esc=s=>(s==null?'':String(s)).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));

async function go(){
  const url=document.getElementById('url').value.trim();
  if(!url)return;
  const out=document.getElementById('out'), btn=document.getElementById('btn');
  btn.disabled=true; btn.textContent='Reading…';
  out.innerHTML='<div class="loading"><div class="bars"><span></span><span></span><span></span><span></span><span></span></div>FETCHING ARTICLE · SCANNING TICKERS · GAUGING SENTIMENT</div>';
  try{
    const r=await fetch('/analyze',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({url})});
    const d=await r.json();
    if(d.error){out.innerHTML='<div class="error">⚠ '+esc(d.error)+'</div>';return;}
    render(d,out);
  }catch(e){out.innerHTML='<div class="error">⚠ '+esc(e.message)+'</div>';}
  finally{btn.disabled=false; btn.textContent='Analyze';}
}

function stockCard(st,withConf){
  const s=sent(st.sentiment);
  let h='<div class="stock"><div class="top"><div><div class="tick">'+esc(st.ticker||'—')+'</div><div class="co">'+esc(st.company)+'</div>'+(st.price?'<div class="price">'+esc(cur(st.currency))+fmt(st.price)+'</div>':'')+'</div>';
  h+='<div class="badge" style="background:'+s.bg+';color:'+s.color+'"><span class="dot" style="background:'+s.color+'"></span>'+s.label+'</div></div>';
  if(withConf&&typeof st.confidence==='number'){
    h+='<div class="conf"><div class="conflbl"><span>Confidence</span><span>'+st.confidence+'%</span></div>';
    h+='<div class="confbar"><div class="conffill" style="width:'+st.confidence+'%;background:'+s.color+'"></div></div></div>';
  }
  if(st.reasoning)h+='<div class="reason">'+esc(st.reasoning)+'</div>';
  if(st.relationship)h+='<div class="rel">↳ '+esc(st.relationship)+'</div>';
  return h+'</div>';
}

function render(d,out){
  let h='';
  const a=d.article||{};
  h+='<div class="sec"><div class="sechd">The Story <span>SOURCE</span></div><div class="card lead">';
  if(a.source)h+='<div class="src">'+esc(a.source)+'</div>';
  if(a.title)h+='<h2>'+esc(a.title)+'</h2>';
  if(a.summary)h+='<div class="muted">'+esc(a.summary)+'</div>';
  h+='</div></div>';

  const o=sent(d.overallSentiment);
  h+='<div class="sec"><div class="sechd">Overall Sentiment <span>MOOD</span></div><div class="card overall">';
  h+='<div class="ring" style="background:'+o.bg+';border:2px solid '+o.color+';color:'+o.color+'">'+o.sym+'</div>';
  h+='<div><div class="ot" style="color:'+o.color+'">'+o.label+'</div><div class="co">The article\'s net tone toward the companies involved.</div></div></div></div>';

  const secs=(d.marketImpact&&d.marketImpact.sectors)||[];
  if(secs.length){
    h+='<div class="sec"><div class="sechd">Sectors <span>'+secs.length+'</span></div><div class="card"><div class="tags">'+secs.map(s=>'<span class="tag">'+esc(s)+'</span>').join('')+'</div></div></div>';
  }

  const p=d.primaryStocks||[];
  h+='<div class="sec"><div class="sechd">Stocks Mentioned <span>'+p.length+' FOUND</span></div>';
  h+=p.length?'<div class="grid">'+p.map(s=>stockCard(s,true)).join('')+'</div>':'<div class="card"><div class="muted">No publicly traded companies were named in this article.</div></div>';
  h+='</div>';

  const rel=d.relatedStocks||[];
  if(rel.length){h+='<div class="sec"><div class="sechd">Related Stocks <span>PEERS</span></div><div class="grid">'+rel.map(s=>stockCard(s,false)).join('')+'</div></div>';}

  const m=d.marketImpact;
  if(m){
    h+='<div class="sec"><div class="sechd">Market Impact <span>OUTLOOK</span></div><div class="card">';
    if(m.summary)h+='<div class="muted">'+esc(m.summary)+'</div>';
    h+='<div class="meta">';
    if(m.magnitude)h+='<div><div class="l">Magnitude</div><div class="v" style="color:'+(MAG[(m.magnitude||'').toLowerCase()]||'#ece7da')+'">'+esc(m.magnitude.toUpperCase())+'</div></div>';
    if(m.timeframe)h+='<div><div class="l">Timeframe</div><div class="v">'+esc(m.timeframe)+'</div></div>';
    h+='</div></div></div>';
  }

  h+='<div class="disc">This analysis is AI-generated for informational purposes only and may contain errors, including incorrect tickers or sentiment. It is not investment advice. Always verify with primary sources and consult a licensed financial professional before making decisions.</div>';
  out.innerHTML=h;
}
</script>
</body>
</html>"""


if __name__ == "__main__":
    app.run(debug=True, port=5000)