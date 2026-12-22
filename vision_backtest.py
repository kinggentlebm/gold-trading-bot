import os, json, time, base64, io, re
import requests
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import datetime, timezone

SYMBOL = os.environ.get("SYMBOL", "XAUUSD")
REST = "https://api.gateio.ws/api/v4"

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL_SECRET = os.environ.get("GROQ_MODEL", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
TG_TOKEN = os.environ.get("TG_TOKEN", "")
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "")
STARTING_CAPITAL = float(os.environ.get("STARTING_CAPITAL", "10.0"))

# ===== BITGET XAUUSD.s SPECS =====
CONTRACT_SIZE = 100.0
LOT_SIZE = 0.01
SPREAD_PER_OZ = 0.27
LEVERAGE = 2000.0
STOP_OUT_LEVEL = 0.50
MIN_EQUITY = 1.0

# ===== ZIGZAG / DETECTION =====
ZZ_THRESHOLD_4H = 0.006    # 0.6% reversal on 4H -> ~$22 on Gold
ZZ_THRESHOLD_1H = 0.004    # 0.4% reversal on 1H -> ~$15 on Gold
ZONE_TOL_PCT = 0.004       # 0.4% clustering tolerance
ZONE_MIN_TOUCHES = 2
MAX_ZONES = 3
TL_BODY_TOL = 0.005        # 0.5% body break tolerance
TL_MIN_TOUCHES = 2

# ===== RISK / MODES =====
SWITCH_CAPITAL = 50.0
LOW_MODE_LOTS = 0.03       # $10 mode: 3 x 0.01
HIGH_MODE_L1 = 0.03
HIGH_MODE_L2 = 0.03
HIGH_MODE_L3 = 0.05
LAYER_TP_BUFFER = 0.20

PIP_VALUE = 0.10
MIN_SL_PIPS = 15
MAX_SL_PIPS_LOW = 20       # $10 mode tight cap
MAX_SL_PIPS_HIGH = 60      # $50+ mode
MIN_RR = 1.2
FALLBACK_TP_PIPS = 30
MAX_HOLD_MINUTES = 180
MIN_CONFIDENCE = 70
MAX_ZONE_DIST_PIPS = 12
MAX_RISK_PCT_LOW = 0.45    # max SL risk as % of equity in $10 mode
MAX_RISK_PCT_HIGH = 0.10   # max SL risk as % of equity in $50+ mode

STRONG_PATTERNS = {"double_bottom","double_top","h_and_s","ih_and_s","trendline","rbs","sbr","triangle","wedge","flag"}

MAX_CANDIDATES = 15
SAMPLE_DAYS = 30
ENTRY_COOLDOWN_HOURS = 4
SLEEP_BETWEEN_CALLS = 8
REQUEST_TIMEOUT = 40
MAX_RETRIES_PER_PROVIDER = 2
RETRY_SLEEP = 15

ARTIFACT_DIR = "artifacts"
os.makedirs(ARTIFACT_DIR, exist_ok=True)

NFP_DATES = ["2024-09-06","2024-10-04","2024-11-01","2024-12-06",
             "2025-01-03","2025-02-07","2025-03-07","2025-04-04",
             "2025-05-02","2025-06-06","2025-07-04","2025-08-01",
             "2025-09-05","2025-10-03","2025-11-07","2025-12-05"]
FOMC_DATES = ["2024-01-31","2024-03-20","2024-05-01","2024-06-12",
              "2024-07-31","2024-09-18","2024-11-07","2024-12-18",
              "2025-01-29","2025-03-19","2025-05-07","2025-06-18",
              "2025-07-30","2025-09-17","2025-10-29","2025-12-10"]
BLACKOUT_SECONDS = 30 * 60

def _build_blackout():
    s = set()
    for d in NFP_DATES:
        dt = datetime.strptime(d, "%Y-%m-%d").replace(hour=13, minute=30, tzinfo=timezone.utc)
        s.add(int(dt.timestamp()))
    for d in FOMC_DATES:
        dt = datetime.strptime(d, "%Y-%m-%d").replace(hour=19, minute=0, tzinfo=timezone.utc)
        s.add(int(dt.timestamp()))
    return s

_BLACKOUT = _build_blackout()

def is_news_window(ts):
    return any(abs(ts - e) <= BLACKOUT_SECONDS for e in _BLACKOUT)

def tg(msg):
    if not TG_TOKEN or not TG_CHAT_ID: return
    try:
        requests.post(f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage",
                      json={"chat_id": TG_CHAT_ID, "text": msg, "parse_mode": "Markdown"}, timeout=10)
    except: pass

def tg_photo(caption, photo_path):
    if not TG_TOKEN or not TG_CHAT_ID: return
    try:
        with open(photo_path, "rb") as f:
            requests.post(f"https://api.telegram.org/bot{TG_TOKEN}/sendPhoto",
                          data={"chat_id": TG_CHAT_ID, "caption": caption, "parse_mode": "Markdown"},
                          files={"photo": f}, timeout=30)
    except: pass

def fetch_tradfi(symbol, kline_type, limit=1000):
    out = []
    end_time = int(time.time())
    while len(out) < limit:
        req_limit = min(500, limit - len(out))
        r = requests.get(f"{REST}/tradfi/symbols/{symbol}/klines",
                         params={"kline_type": kline_type, "limit": req_limit, "end_time": end_time}, timeout=20)
        if r.status_code != 200: break
        rows = r.json().get("data", {}).get("list", [])
        if not rows: break
        batch = [{"t": int(x["t"]), "o": float(x["o"]), "h": float(x["h"]),
                  "l": float(x["l"]), "c": float(x["c"])} for x in rows]
        batch.sort(key=lambda x: x["t"])
        out = batch + out
        end_time = batch[0]["t"] - 1
        time.sleep(0.1)
    return out

# ================= ZIGZAG =================
def zigzag_pivots(candles, threshold_pct):
    """Alternating major highs and lows. Only significant reversals."""
    n = len(candles)
    if n < 3: return []
    pivots = []
    direction = None
    extreme_idx = 0
    extreme = candles[0]["c"]
    
    for i in range(1, n):
        c = candles[i]
        if direction is None:
            if (c["h"] - extreme) / extreme >= threshold_pct:
                direction = "up"; extreme = c["h"]; extreme_idx = i
            elif (extreme - c["l"]) / extreme >= threshold_pct:
                direction = "down"; extreme = c["l"]; extreme_idx = i
        elif direction == "up":
            if c["h"] > extreme:
                extreme = c["h"]; extreme_idx = i
            elif (extreme - c["l"]) / extreme >= threshold_pct:
                pivots.append((extreme_idx, extreme, "H"))
                direction = "down"; extreme = c["l"]; extreme_idx = i
        elif direction == "down":
            if c["l"] < extreme:
                extreme = c["l"]; extreme_idx = i
            elif (c["h"] - extreme) / extreme >= threshold_pct:
                pivots.append((extreme_idx, extreme, "L"))
                direction = "up"; extreme = c["h"]; extreme_idx = i
    
    if direction == "up":
        pivots.append((extreme_idx, extreme, "H"))
    elif direction == "down":
        pivots.append((extreme_idx, extreme, "L"))
    return pivots

def label_pivots(pivots):
    """Attach HH/HL/LH/LL label by comparing to previous same-type pivot."""
    out = []
    for i, (idx, price, ptype) in enumerate(pivots):
        label = ""
        for j in range(i-1, -1, -1):
            if pivots[j][2] == ptype:
                prev_price = pivots[j][1]
                if ptype == "H":
                    label = "HH" if price > prev_price else "LH"
                else:
                    label = "HL" if price > prev_price else "LL"
                break
        out.append((idx, price, ptype, label))
    return out

def find_major_zones(pivots, max_zones=MAX_ZONES, tol=ZONE_TOL_PCT, min_touches=ZONE_MIN_TOUCHES):
    """Cluster pivot prices into major SNR zones, keep top N by touch count."""
    prices = sorted(p[1] for p in pivots)
    if not prices: return []
    clusters = []
    for p in prices:
        if clusters and abs(p - clusters[-1][-1]) / clusters[-1][-1] <= tol:
            clusters[-1].append(p)
        else:
            clusters.append([p])
    major = [c for c in clusters if len(c) >= min_touches]
    major.sort(key=lambda c: -len(c))
    return [sum(c) / len(c) for c in major[:max_zones]]

def fit_trendline(candles, pivots, ptype):
    """Fit line through last 2-3 same-type pivots, validate no body breaks."""
    same = [p for p in pivots if p[2] == ptype]
    if len(same) < TL_MIN_TOUCHES: return None
    for n in [2, 3]:
        if len(same) < n: continue
        pts = same[-n:]
        xs = np.array([p[0] for p in pts], dtype=float)
        ys = np.array([p[1] for p in pts], dtype=float)
        try:
            slope, intercept = np.polyfit(xs, ys, 1)
        except Exception:
            continue
        # Body-break validation
        ok = True
        for i, c in enumerate(candles):
            lv = slope * i + intercept
            if ptype == "H" and c["c"] > lv * (1 + TL_BODY_TOL):
                ok = False; break
            if ptype == "L" and c["c"] < lv * (1 - TL_BODY_TOL):
                ok = False; break
        if not ok: continue
        # Slope sanity: not absurd
        if abs(slope) > candles[0]["c"] * 0.03: continue
        return {"slope": float(slope), "intercept": float(intercept),
                "x_start": int(pts[0][0]), "touches": n}
    return None

def compute_atr(candles, n=14):
    if len(candles) < n + 1: return None
    trs = []
    for k in range(1, len(candles)):
        c = candles[k]; prev = candles[k-1]["c"]
        trs.append(max(c["h"]-c["l"], abs(c["h"]-prev), abs(c["l"]-prev)))
    return sum(trs[-n:]) / n

# ================= DRAWING =================
def draw_panel(ax, candles, title, pivots, tl_upper, tl_lower, sup_zones, res_zones):
    plt.style.use("dark_background")
    n = len(candles)
    for i, c in enumerate(candles):
        color = "#26a69a" if c["c"] >= c["o"] else "#ef5350"
        ax.plot([i, i], [c["l"], c["h"]], color=color, linewidth=0.5, alpha=0.9)
        ax.plot([i, i], [min(c["o"], c["c"]), max(c["o"], c["c"])], color=color, linewidth=1.4)
    
    # Shaded major SNR zones only (2-3 boxes)
    for z in res_zones:
        half = z * 0.002
        ax.axhspan(z - half, z + half, color="#ef5350", alpha=0.18)
        ax.axhline(z, color="#ef5350", linestyle="--", linewidth=1.0, alpha=0.65)
    for z in sup_zones:
        half = z * 0.002
        ax.axhspan(z - half, z + half, color="#26a69a", alpha=0.18)
        ax.axhline(z, color="#26a69a", linestyle="--", linewidth=1.0, alpha=0.65)
    
    # Validated trendlines (white)
    x_end = n + 8
    if tl_upper:
        s, i0 = tl_upper["slope"], tl_upper["intercept"]
        x0 = tl_upper["x_start"]
        ax.plot([x0, x_end], [s*x0 + i0, s*x_end + i0], color="white", linewidth=1.4, alpha=0.85)
    if tl_lower:
        s, i0 = tl_lower["slope"], tl_lower["intercept"]
        x0 = tl_lower["x_start"]
        ax.plot([x0, x_end], [s*x0 + i0, s*x_end + i0], color="white", linewidth=1.4, alpha=0.85)
    
    # HH/HL labels only on major zigzag pivots
    for idx, price, ptype, label in pivots:
        if not label: continue
        color = "yellow" if ptype == "H" else "cyan"
        offset = price * 0.002
        if ptype == "H":
            ax.text(idx, price + offset, label, color=color, fontsize=7,
                    ha="center", va="bottom", fontweight="bold")
        else:
            ax.text(idx, price - offset, label, color=color, fontsize=7,
                    ha="center", va="top", fontweight="bold")
    
    # Current price
    current = candles[-1]["c"]
    ax.axhline(current, color="cyan", linestyle="-", linewidth=1.0, alpha=0.85)
    ax.text(x_end, current, f" {current:.2f}", color="cyan", fontsize=9, va="center", ha="left", fontweight="bold")
    
    ax.set_title(title, fontsize=10, color="white", pad=8)
    ax.set_xlim(-2, n + 12)
    ax.set_xticks([])
    ax.grid(alpha=0.15, color="gray")
    ax.set_facecolor("#0d1117")

def analyze_panel(candles, threshold):
    """Compute all drawing elements for a panel."""
    pivots_raw = zigzag_pivots(candles, threshold)
    pivots = label_pivots(pivots_raw)
    tl_upper = fit_trendline(candles, pivots, "H")
    tl_lower = fit_trendline(candles, pivots, "L")
    sup_zones = find_major_zones([p for p in pivots if p[2] == "L"])
    res_zones = find_major_zones([p for p in pivots if p[2] == "H"])
    return {"pivots": pivots, "tl_upper": tl_upper, "tl_lower": tl_lower,
            "sup_zones": sup_zones, "res_zones": res_zones}

def render_lineup(m4h, m1h, ts, entry):
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    info_4h = analyze_panel(m4h, ZZ_THRESHOLD_4H)
    info_1h = analyze_panel(m1h, ZZ_THRESHOLD_1H)
    ts_str = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    draw_panel(axes[0], m4h, f"4H — {SYMBOL} — {ts_str}",
               info_4h["pivots"], info_4h["tl_upper"], info_4h["tl_lower"],
               info_4h["sup_zones"], info_4h["res_zones"])
    draw_panel(axes[1], m1h, f"1H — Setup @ {entry:.2f}",
               info_1h["pivots"], info_1h["tl_upper"], info_1h["tl_lower"],
               info_1h["sup_zones"], info_1h["res_zones"])
    fig.suptitle("King GBM Lineup", fontsize=13, color="white")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=70, bbox_inches="tight", facecolor="black")
    plt.close(fig)
    return buf.getvalue(), info_4h, info_1h

def render_trade_chart(m15_window, trade, out_path):
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, c in enumerate(m15_window):
        color = "#26a69a" if c["c"] >= c["o"] else "#ef5350"
        ax.plot([i, i], [c["l"], c["h"]], color=color, linewidth=0.6)
        ax.plot([i, i], [min(c["o"], c["c"]), max(c["o"], c["c"])], color=color, linewidth=1.3)
    ax.axhline(trade["entry"], color="cyan", linestyle="-", linewidth=1.3,
               label=f"Entry {trade['entry']:.2f}")
    ax.axhline(trade["sl"], color="red", linestyle="--", linewidth=1.3,
               label=f"SL {trade['sl']:.2f} ({trade.get('sl_pips', 0):.0f}p)")
    ax.axhline(trade["tp"], color="green", linestyle="--", linewidth=1.3,
               label=f"TP {trade['tp']:.2f} ({trade.get('tp_pips', 0):.0f}p)")
    ax.set_title(f"{SYMBOL} {trade['decision']} | Entry {trade['entry']:.2f}", fontsize=10, color="white")
    ax.set_xticks([])
    ax.grid(alpha=0.15, color="gray")
    ax.legend(loc="upper left", fontsize=8)
    fig.savefig(out_path, format="png", dpi=80, bbox_inches="tight", facecolor="black")
    plt.close(fig)
    return out_path

# ================= AI =================
WORKING_PROVIDER = None
WORKING_MODEL = None

def probe_providers():
    global WORKING_PROVIDER, WORKING_MODEL
    if GROQ_API_KEY:
        models = []
        if GROQ_MODEL_SECRET: models.append(GROQ_MODEL_SECRET)
        models += ["qwen/qwen3.8-27b","qwen/qwen3.6-27b",
                   "meta-llama/llama-4-scout-17b-16e-instruct"]
        for m in models:
            try:
                r = requests.post("https://api.groq.com/openai/v1/chat/completions",
                                  headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
                                  json={"model": m, "messages": [{"role":"user","content":"Reply OK"}], "max_tokens": 5},
                                  timeout=REQUEST_TIMEOUT)
                if r.status_code == 200:
                    print(f"✅ Groq OK: {m}")
                    WORKING_PROVIDER = "groq"; WORKING_MODEL = m; return
            except: pass
    if GEMINI_API_KEY:
        for m in ["gemini-3.5-flash-lite","gemini-3.8-flash","gemini-3.5-flash"]:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={GEMINI_API_KEY}"
            try:
                r = requests.post(url, json={"contents":[{"parts":[{"text":"Reply OK"}]}]}, timeout=REQUEST_TIMEOUT)
                if r.status_code == 200:
                    print(f"✅ Gemini OK: {m}")
                    WORKING_PROVIDER = "gemini"; WORKING_MODEL = m; return
            except: pass

def call_groq_raw(prompt, img_bytes):
    payload = {
        "model": WORKING_MODEL,
        "messages": [{"role":"user","content":[
            {"type":"text","text":prompt},
            {"type":"image_url","image_url":{"url":f"data:image/png;base64,{base64.b64encode(img_bytes).decode()}"}}
        ]}],
        "max_tokens":500,"temperature":0.15
    }
    headers = {"Authorization":f"Bearer {GROQ_API_KEY}","Content-Type":"application/json"}
    for _ in range(MAX_RETRIES_PER_PROVIDER):
        r = requests.post("https://api.groq.com/openai/v1/chat/completions", headers=headers, json=payload, timeout=REQUEST_TIMEOUT)
        if r.status_code == 200: return r.json()["choices"][0]["message"]["content"]
        if r.status_code == 429: time.sleep(RETRY_SLEEP); continue
        return None
    return None

def call_gemini_raw(prompt, img_bytes):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{WORKING_MODEL}:generateContent?key={GEMINI_API_KEY}"
    payload = {"contents":[{"parts":[
        {"text":prompt},
        {"inline_data":{"mime_type":"image/png","data":base64.b64encode(img_bytes).decode()}}
    ]}],"generationConfig":{"temperature":0.15,"maxOutputTokens":500}}
    for _ in range(MAX_RETRIES_PER_PROVIDER):
        r = requests.post(url, json=payload, timeout=REQUEST_TIMEOUT)
        if r.status_code == 200:
            try: return r.json()["candidates"][0]["content"]["parts"][0]["text"]
            except: return None
        if r.status_code == 429: time.sleep(RETRY_SLEEP); continue
        return None
    return None

def ask_vision(prompt, img_bytes):
    global WORKING_MODEL, WORKING_PROVIDER
    if WORKING_PROVIDER == "groq":
        t = call_groq_raw(prompt, img_bytes)
        if t: return t
        if GEMINI_API_KEY:
            for m in ["gemini-3.5-flash-lite","gemini-3.8-flash"]:
                WORKING_MODEL = m
                t = call_gemini_raw(prompt, img_bytes)
                if t: WORKING_PROVIDER = "gemini"; return t
    elif WORKING_PROVIDER == "gemini":
        t = call_gemini_raw(prompt, img_bytes)
        if t: return t
        if GROQ_API_KEY:
            for m in [GROQ_MODEL_SECRET,"qwen/qwen3.8-27b"]:
                if not m: continue
                WORKING_MODEL = m
                t = call_groq_raw(prompt, img_bytes)
                if t: WORKING_PROVIDER = "groq"; return t
    return None

def parse_ai_json(text):
    if not text: return None
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```\w*\n?", "", text); text = re.sub(r"\n?```$", "", text)
    s = text.find("{"); e = text.rfind("}")
    if s == -1 or e == -1: return None
    try: return json.loads(text[s:e+1])
    except:
        try:
            frag = text[s:]
            dec = re.search(r'"decision"\s*:\s*"(BUY|SELL|WAIT)"', frag)
            conf = re.search(r'"confidence"\s*:\s*(\d+)', frag)
            pat = re.search(r'"pattern"\s*:\s*"([^"]+)"', frag)
            trig = re.search(r'"trigger_quality"\s*:\s*"([^"]+)"', frag)
            if dec and conf:
                return {"decision": dec.group(1), "confidence": int(conf.group(1)),
                        "pattern": pat.group(1) if pat else "none",
                        "trigger_quality": trig.group(1) if trig else "none",
                        "reason": "repaired"}
        except: pass
    return None

def build_prompt(cand):
    return f"""You are King GBM, a Gold SCALPER (15-30 pips, 2h max).

You see two panels:
- TOP: 4H with ZigZag major pivots, validated white diagonal trendlines through major highs/lows, shaded major SNR boxes (red resistance, green support), HH/HL/LH/LL labels
- BOTTOM: 1H with same drawings

Setup being evaluated:
- 1H close (entry candidate): {cand['entry']:.2f}
- 1H touch zone: {cand['touched'][0]} @ {cand['zone']:.2f} (distance {cand['dist_pips']:.1f} pips)
- 1H trend (SMA20): {cand['trend']}

Rules:
1. Look at the WHITE TRENDLINES - does price respect them (bounce from lower, reject from upper, or break them cleanly)?
2. Look at the SHADED MAJOR SNR BOXES - is the touch inside one? That is the strong zone.
3. HH/HL/LH/LL labels - is the 1H structure aligned with the trade direction?
4. Any clear pattern from the drawn structure: double top/bottom, H&S, wedge, triangle, flag, trendline bounce.
5. Direction: BUY only if 1H trend UP + at support box. SELL only if 1H trend DOWN + at resistance box.
6. If anything is unclear, return WAIT.

Return ONLY JSON:
{{"decision":"BUY"|"SELL"|"WAIT","confidence":0-100,"pattern":"double_bottom"|"double_top"|"h_and_s"|"ih_and_s"|"trendline"|"rbs"|"sbr"|"triangle"|"wedge"|"flag"|"none","trigger_quality":"clean"|"weak"|"none","reason":"short"}}
"""

# ================= EXITS =================
def check_15m_rejection(m15, zone, direction):
    """Recent 15m candle must show rejection wick at zone."""
    if len(m15) < 3: return None
    for c in m15[-3:]:
        body = abs(c["c"] - c["o"]) or 0.0001
        if direction == "BUY":
            lw = min(c["o"], c["c"]) - c["l"]
            if lw >= body * 1.2 and c["l"] <= zone * 1.002:
                return c
        else:
            uw = c["h"] - max(c["o"], c["c"])
            if uw >= body * 1.2 and c["h"] >= zone * 0.998:
                return c
    return None

def compute_exits(decision, entry, zone, rej_candle, sup_zones, res_zones, equity):
    """Structural SL beyond rejection wick; TP at next opposing zone or 1.5R."""
    is_low_mode = equity < SWITCH_CAPITAL
    max_sl_pips = MAX_SL_PIPS_LOW if is_low_mode else MAX_SL_PIPS_HIGH
    max_risk_pct = MAX_RISK_PCT_LOW if is_low_mode else MAX_RISK_PCT_HIGH
    
    if decision == "BUY":
        sl_raw = rej_candle["l"] - 5 * PIP_VALUE
        sl_dist = entry - sl_raw
        if sl_dist < MIN_SL_PIPS * PIP_VALUE:
            sl_dist = MIN_SL_PIPS * PIP_VALUE
        if sl_dist > max_sl_pips * PIP_VALUE:
            return None
        sl = entry - sl_dist
        above = [r for r in res_zones if r > entry + 5 * PIP_VALUE]
        if above:
            tp_raw = min(above)
            tp_dist = tp_raw - entry
        else:
            tp_dist = FALLBACK_TP_PIPS * PIP_VALUE
        if tp_dist < MIN_RR * sl_dist:
            tp_dist = MIN_RR * 1.3 * sl_dist
        tp = entry + tp_dist
    else:
        sl_raw = rej_candle["h"] + 5 * PIP_VALUE
        sl_dist = sl_raw - entry
        if sl_dist < MIN_SL_PIPS * PIP_VALUE:
            sl_dist = MIN_SL_PIPS * PIP_VALUE
        if sl_dist > max_sl_pips * PIP_VALUE:
            return None
        sl = entry + sl_dist
        below = [s for s in sup_zones if s < entry - 5 * PIP_VALUE]
        if below:
            tp_raw = max(below)
            tp_dist = entry - tp_raw
        else:
            tp_dist = FALLBACK_TP_PIPS * PIP_VALUE
        if tp_dist < MIN_RR * sl_dist:
            tp_dist = MIN_RR * 1.3 * sl_dist
        tp = entry - tp_dist
    
    # Risk check for account
    oz_l1 = LOW_MODE_LOTS * CONTRACT_SIZE
    potential_loss = sl_dist * oz_l1
    if potential_loss / equity > max_risk_pct:
        return None
    
    return {"sl": sl, "tp": tp,
            "sl_pips": sl_dist / PIP_VALUE, "tp_pips": tp_dist / PIP_VALUE,
            "rr": tp_dist / sl_dist if sl_dist > 0 else 0}

# ================= SIMULATION =================
def simulate_trade(sig, m5_list, equity_start):
    decision = sig["decision"]; entry = sig["entry"]
    sl = sig["sl"]; tp_l1 = sig["tp"]
    
    if equity_start < SWITCH_CAPITAL:
        layers = [{"entry": entry, "oz": LOW_MODE_LOTS, "tp": tp_l1, "active": True, "level": 1}]
        mode_used = "low"
    else:
        sl_dist = abs(entry - sl)
        if decision == "BUY":
            l2_trig = entry - sl_dist / 3
            l3_trig = entry - sl_dist * 2/3
            l2_tp = entry - LAYER_TP_BUFFER
            l3_tp = l2_trig - LAYER_TP_BUFFER
        else:
            l2_trig = entry + sl_dist / 3
            l3_trig = entry + sl_dist * 2/3
            l2_tp = entry + LAYER_TP_BUFFER
            l3_tp = l2_trig + LAYER_TP_BUFFER
        layers = [
            {"entry": entry, "oz": HIGH_MODE_L1, "tp": tp_l1, "active": True, "level": 1},
            {"entry": l2_trig, "oz": HIGH_MODE_L2, "tp": l2_tp, "active": False, "trigger": l2_trig, "level": 2},
            {"entry": l3_trig, "oz": HIGH_MODE_L3, "tp": l3_tp, "active": False, "trigger": l3_trig, "level": 3},
        ]
        mode_used = "high"
    
    start_ts = sig["ts"] + 300
    end_ts = sig["ts"] + MAX_HOLD_MINUTES * 60
    total_pnl = 0.0
    outcomes = []
    last_c = entry
    
    for mts, mo, mh, ml, mc in m5_list:
        if mts < start_ts: continue
        if mts > end_ts: break
        last_c = mc
        
        # Layer activation
        for layer in layers:
            if layer["active"] or "trigger" not in layer: continue
            trig = layer["trigger"]
            if decision == "BUY" and ml <= trig: layer["active"] = True
            elif decision == "SELL" and mh >= trig: layer["active"] = True
        
        # SL check
        sl_hit = (ml <= sl) if decision == "BUY" else (mh >= sl)
        if sl_hit:
            for layer in layers:
                if not layer["active"]: continue
                pnl = ((sl - layer["entry"]) if decision == "BUY" else (layer["entry"] - sl)) * layer["oz"] - SPREAD_PER_OZ * layer["oz"]
                total_pnl += pnl
                outcomes.append({"level": layer["level"], "outcome": "SL", "pnl": pnl})
                layer["active"] = False
            break
        
        # TP per layer
        for layer in layers:
            if not layer["active"]: continue
            tp = layer["tp"]
            tp_hit = (mh >= tp) if decision == "BUY" else (ml <= tp)
            if tp_hit:
                pnl = ((tp - layer["entry"]) if decision == "BUY" else (layer["entry"] - tp)) * layer["oz"] - SPREAD_PER_OZ * layer["oz"]
                total_pnl += pnl
                outcomes.append({"level": layer["level"], "outcome": "TP", "pnl": pnl})
                layer["active"] = False
        
        if not any(l["active"] for l in layers):
            break
    
    # Time stop
    for layer in layers:
        if not layer["active"]: continue
        pnl = ((last_c - layer["entry"]) if decision == "BUY" else (layer["entry"] - last_c)) * layer["oz"] - SPREAD_PER_OZ * layer["oz"]
        total_pnl += pnl
        outcomes.append({"level": layer["level"], "outcome": "TIME_STOP", "pnl": pnl})
        layer["active"] = False
    
    return {"pnl": total_pnl, "outcomes": outcomes, "mode": mode_used}

# ================= MAIN =================
def main():
    global WORKING_PROVIDER, WORKING_MODEL
    if not GROQ_API_KEY and not GEMINI_API_KEY:
        print("ERROR: missing AI keys"); return
    probe_providers()
    if not WORKING_PROVIDER:
        print("ERROR: no working AI model"); return

    print(f"King GBM v6 | ZigZag + validated trendlines | ${STARTING_CAPITAL} | Bitget 2000x")
    h4 = fetch_tradfi(SYMBOL, "4h", 500)
    h1 = fetch_tradfi(SYMBOL, "1h", 2500)
    m15 = fetch_tradfi(SYMBOL, "15m", 6000)
    m5 = fetch_tradfi(SYMBOL, "5m", 15000)
    print(f"Loaded 4H {len(h4)} | 1H {len(h1)} | 15m {len(m15)} | 5m {len(m5)}")
    m5_list = [(c["t"], c["o"], c["h"], c["l"], c["c"]) for c in m5]

    now_ts = h1[-1]["t"]
    start_ts = now_ts - SAMPLE_DAYS * 86400

    candidates = []
    last_cand_ts = 0

    for i in range(150, len(h1)):
        hour_ts = h1[i]["t"]
        if hour_ts < start_ts: continue
        if len(candidates) >= MAX_CANDIDATES: break
        if hour_ts - last_cand_ts < ENTRY_COOLDOWN_HOURS * 3600: continue
        
        h1_prior = h1[i-150:i]
        if len(h1_prior) < 100: continue
        sma20 = sum(c["c"] for c in h1[i-20:i]) / 20
        prev_close = h1[i-1]["c"]
        trend = "up" if prev_close > sma20 else "down"
        
        # Use ZigZag major pivots only for zones
        pvt = zigzag_pivots(h1_prior, ZZ_THRESHOLD_1H)
        sup_zones = find_major_zones([p for p in pvt if p[2] == "L"])
        res_zones = find_major_zones([p for p in pvt if p[2] == "H"])
        
        hour_m5 = [c for c in m5 if c["t"] >= hour_ts and c["t"] < hour_ts + 3600]
        if not hour_m5: continue
        
        found = None
        if trend == "up":
            for c5 in hour_m5:
                for z in sup_zones:
                    if abs(c5["c"] - z) / PIP_VALUE <= MAX_ZONE_DIST_PIPS and c5["l"] <= z * 1.003:
                        found = {"ts": c5["t"], "entry": c5["c"], "zone": z,
                                 "touched": ("support", z), "trend": trend,
                                 "sup_zones": sup_zones, "res_zones": res_zones,
                                 "dist_pips": abs(c5["c"] - z) / PIP_VALUE}
                        break
                if found: break
        else:
            for c5 in hour_m5:
                for z in res_zones:
                    if abs(c5["c"] - z) / PIP_VALUE <= MAX_ZONE_DIST_PIPS and c5["h"] >= z * 0.997:
                        found = {"ts": c5["t"], "entry": c5["c"], "zone": z,
                                 "touched": ("resistance", z), "trend": trend,
                                 "sup_zones": sup_zones, "res_zones": res_zones,
                                 "dist_pips": abs(c5["c"] - z) / PIP_VALUE}
                        break
                if found: break
        
        if not found or is_news_window(found["ts"]): continue
        
        # Check 15m rejection at zone
        m15_prior = [c for c in m15 if c["t"] <= found["ts"]]
        if len(m15_prior) < 20: continue
        direction = "BUY" if trend == "up" else "SELL"
        rej = check_15m_rejection(m15_prior, found["zone"], direction)
        if not rej:
            # Also try SELL rejection if trend didn't match
            continue
        
        found["rej_candle"] = rej
        found["m15_window"] = m15_prior[-120:]
        found["m1h_window"] = h1[i-100:i]
        found["m4h_window"] = [c for c in h4 if c["t"] <= found["ts"]][-100:]
        found["atr"] = compute_atr(m15_prior[-20:])
        
        candidates.append(found)
        last_cand_ts = found["ts"]
        print(f"Candidate {len(candidates)}: {datetime.fromtimestamp(found['ts'], tz=timezone.utc).strftime('%Y-%m-%d %H:%M')} {found['trend']} {found['touched'][0]}@{found['zone']:.2f} entry={found['entry']:.2f}")

    print(f"\nFound {len(candidates)} candidates. Running Vision AI...\n")

    trade_signals = []
    ai_errors = 0

    for idx, cand in enumerate(candidates):
        print(f"[{idx+1}/{len(candidates)}] {datetime.fromtimestamp(cand['ts'], tz=timezone.utc).strftime('%Y-%m-%d %H:%M')} {cand['trend']} {cand['touched'][0]}@{cand['zone']:.2f} entry={cand['entry']:.2f}")
        
        lineup_png, info_4h, info_1h = render_lineup(
            cand["m4h_window"], cand["m1h_window"], cand["ts"], cand["entry"]
        )
        lineup_path = os.path.join(ARTIFACT_DIR, f"lineup_{idx+1:02d}.png")
        with open(lineup_path, "wb") as f: f.write(lineup_png)
        
        text = ask_vision(build_prompt(cand), lineup_png)
        parsed = parse_ai_json(text)
        
        if not parsed:
            print(f"  AI error")
            tg_photo(f"#{idx+1} — AI error\nTouch @ {cand['entry']:.2f}", lineup_path)
            ai_errors += 1
            time.sleep(SLEEP_BETWEEN_CALLS); continue
        
        decision = (parsed.get("decision") or "WAIT").upper()
        conf = parsed.get("confidence", 0)
        pattern = parsed.get("pattern", "none")
        trigger = parsed.get("trigger_quality", "none")
        reason = parsed.get("reason", "")
        print(f"  AI: {decision} conf={conf} pattern={pattern} trigger={trigger}")
        
        # Send lineup with verdict
        tg_photo(
            f"#{idx+1} *{decision}* (conf {conf}) {pattern}\nTouch @ {cand['entry']:.2f} | {cand['trend']} 1H",
            lineup_path
        )
        
        valid = decision in ("BUY","SELL") and conf >= MIN_CONFIDENCE
        if valid:
            if decision == "BUY" and cand["trend"] != "up": valid = False
            if decision == "SELL" and cand["trend"] != "down": valid = False
        if valid:
            if not (trigger == "clean" or (trigger == "weak" and pattern in STRONG_PATTERNS)):
                valid = False
        if not valid:
            time.sleep(SLEEP_BETWEEN_CALLS); continue
        
        exits = compute_exits(decision, cand["entry"], cand["zone"], cand["rej_candle"],
                              cand["sup_zones"], cand["res_zones"], STARTING_CAPITAL)
        if exits is None:
            print(f"  skipped: exits invalid (risk/range)")
            time.sleep(SLEEP_BETWEEN_CALLS); continue
        
        sl, tp = exits["sl"], exits["tp"]
        sl_pips, tp_pips, rr = exits["sl_pips"], exits["tp_pips"], exits["rr"]
        
        trade_signals.append({
            "idx": idx+1, "ts": cand["ts"], "decision": decision,
            "entry": cand["entry"], "sl": sl, "tp": tp,
            "pattern": pattern, "conf": conf,
            "sl_pips": sl_pips, "tp_pips": tp_pips, "rr": rr
        })
        
        chart_path = os.path.join(ARTIFACT_DIR, f"trade_{idx+1:02d}_{decision}.png")
        render_trade_chart(cand["m15_window"],
                           {"decision": decision, "entry": cand["entry"],
                            "sl": sl, "tp": tp, "sl_pips": sl_pips, "tp_pips": tp_pips},
                           chart_path)
        tg_photo(
            f"📊 *{SYMBOL} {decision}* {pattern} conf={conf}\n"
            f"Entry {cand['entry']:.2f} | SL {sl:.2f} ({sl_pips:.0f}p) | TP {tp:.2f} ({tp_pips:.0f}p) | RR {rr:.2f}",
            chart_path
        )
        time.sleep(SLEEP_BETWEEN_CALLS)

    print(f"\n=== AI DONE: {len(trade_signals)} valid signals, {ai_errors} errors ===")

    # Simulate dynamic mode
    equity = STARTING_CAPITAL
    peak = equity
    max_dd = 0.0
    trade_log = []
    modes = []
    
    for sig in trade_signals:
        if equity < MIN_EQUITY:
            trade_log.append({"outcome": "SKIP_LOW_EQUITY", "pnl": 0, "equity": equity})
            continue
        
        result = simulate_trade(sig, m5_list, equity)
        pnl = result["pnl"]
        mode = result["mode"]
        modes.append(mode)
        equity += pnl
        
        trade_log.append({
            "outcome": "|".join(f"L{o['level']}:{o['outcome']}" for o in result["outcomes"]) or "NONE",
            "pnl": pnl, "equity": equity, "mode": mode
        })
        if equity > peak: peak = equity
        dd = (peak - equity) / peak * 100 if peak > 0 else 0
        if dd > max_dd: max_dd = dd

    print(f"\n=== DYNAMIC MODE RESULTS ===")
    print(f"{'#':>3} {'Mode':>5} {'Outcome':<25} {'PnL':>8} {'Equity':>9}")
    for i, t in enumerate(trade_log, 1):
        print(f"{i:>3} {t.get('mode','-'):>5} {t.get('outcome',''):<25} ${t.get('pnl',0):>+7.2f} ${t.get('equity',0):>8.2f}")

    print(f"\n=== FINAL ===")
    print(f"Starting: ${STARTING_CAPITAL:.2f}")
    print(f"Final equity: ${equity:.2f}")
    print(f"Return: {((equity - STARTING_CAPITAL)/STARTING_CAPITAL*100):+.2f}%")
    print(f"Max DD: {max_dd:.1f}%")
    print(f"Trades: {len([t for t in trade_log if t.get('pnl', 0) != 0])}")
    print(f"Modes: low={modes.count('low')} high={modes.count('high')}")

if __name__ == "__main__":
    main()
