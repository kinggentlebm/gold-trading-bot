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

# ===== DYNAMIC MODE =====
SWITCH_CAPITAL = 50.0
LOW_OPTIONS = [0.03, 0.02, 0.01]   # try 3, fallback 2, fallback 1 oz-equivalent lots (3/2/1 oz)
HIGH_L1 = 0.03
HIGH_L2 = 0.03
HIGH_L3 = 0.05
LAYER_TP_BUFFER = 0.20

# ===== RISK / PIP =====
PIP_VALUE = 0.10
MIN_SL_PIPS = 15
MAX_SL_PIPS = 60
MIN_RR = 1.5
MAX_RR = 3.0
MAX_HOLD_MINUTES = 180
MIN_CONFIDENCE = 70
MAX_RISK_LOW = 0.38
MAX_RISK_HIGH = 0.20

# ===== SAMPLE (small first test for speed) =====
MAX_CANDIDATES = 6
SAMPLE_DAYS = 30
ENTRY_COOLDOWN_HOURS = 6
SLEEP_BETWEEN_CALLS = 8
REQUEST_TIMEOUT = 45
MAX_RETRIES = 2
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

# ================= RENDER RAW CHART (for Pass 1 AI) =================
def render_raw_lineup(m4h, m1h, ts, entry):
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    panels = [(m4h, "4H RAW"), (m1h, "1H RAW Setup")]
    for ax, (data, title) in zip(axes, panels):
        n = len(data)
        for i, c in enumerate(data):
            color = "#26a69a" if c["c"] >= c["o"] else "#ef5350"
            ax.plot([i, i], [c["l"], c["h"]], color=color, linewidth=0.5, alpha=0.9)
            ax.plot([i, i], [min(c["o"], c["c"]), max(c["o"], c["c"])], color=color, linewidth=1.4)
        ax.axhline(data[-1]["c"], color="cyan", linestyle="-", linewidth=1.0, alpha=0.85)
        ax.text(n - 1, data[-1]["c"], f" {data[-1]['c']:.2f}", color="cyan", fontsize=9, va="bottom", ha="right", fontweight="bold")
        ax.set_title(f"{title} | bars 0..{n-1} (left→right)", fontsize=10, color="white")
        ax.set_xlim(-1, n)
        ax.set_xticks([0, n//4, n//2, 3*n//4, n-1])
        ax.tick_params(colors="gray", labelsize=8)
        ax.grid(alpha=0.15, color="gray")
        ax.set_facecolor("#0d1117")
    ts_str = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    fig.suptitle(f"King GBM RAW Lineup | {SYMBOL} | {ts_str} | Touch {entry:.2f}", fontsize=12, color="white")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=72, bbox_inches="tight", facecolor="black")
    plt.close(fig)
    return buf.getvalue()

# ================= DRAW AI-PROVIDED LINES =================
def draw_ai_panel(ax, data, title, ai_trendlines, ai_zones, pattern_name):
    n = len(data)
    for i, c in enumerate(data):
        color = "#26a69a" if c["c"] >= c["o"] else "#ef5350"
        ax.plot([i, i], [c["l"], c["h"]], color=color, linewidth=0.5, alpha=0.9)
        ax.plot([i, i], [min(c["o"], c["c"]), max(c["o"], c["c"])], color=color, linewidth=1.4)
    for z in ai_zones:
        try:
            price = float(z["price"]); ztype = z.get("type", "support")
        except: continue
        half = price * 0.0025
        col = "#ef5350" if ztype == "resistance" else "#26a69a"
        ax.axhspan(price - half, price + half, color=col, alpha=0.20)
        ax.axhline(price, color=col, linestyle="--", linewidth=1.0, alpha=0.8)
    for tl in ai_trendlines:
        try:
            x1 = int(tl["start_bar"]); y1 = float(tl["start_price"])
            x2 = int(tl["end_bar"]); y2 = float(tl["end_price"])
        except: continue
        if x1 < 0 or x2 < 0 or x1 >= n or x2 >= n or x1 == x2: continue
        slope = (y2 - y1) / (x2 - x1)
        x_end = n + 6
        y_end = y2 + slope * (x_end - x2)
        ax.plot([x1, x_end], [y1, y_end], color="white", linewidth=1.5, alpha=0.9)
    ax.axhline(data[-1]["c"], color="cyan", linestyle="-", linewidth=1.0, alpha=0.85)
    ax.text(n - 1, data[-1]["c"], f" {data[-1]['c']:.2f}", color="cyan", fontsize=9, va="bottom", ha="right", fontweight="bold")
    ax.set_title(f"{title} | Pattern: {pattern_name}", fontsize=10, color="white")
    ax.set_xlim(-1, n + 8)
    ax.set_xticks([0, n//4, n//2, 3*n//4, n-1])
    ax.tick_params(colors="gray", labelsize=8)
    ax.grid(alpha=0.15, color="gray")
    ax.set_facecolor("#0d1117")

def render_ai_marked(m4h, m1h, ts, entry, ai_data):
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    tls = ai_data.get("trendlines", []) or []
    zones = ai_data.get("zones", []) or []
    tls_4h = [t for t in tls if str(t.get("timeframe", "1H")).upper() == "4H"]
    tls_1h = [t for t in tls if str(t.get("timeframe", "1H")).upper() != "4H"]
    zones_4h = [z for z in zones if str(z.get("timeframe", "1H")).upper() == "4H"]
    zones_1h = [z for z in zones if str(z.get("timeframe", "1H")).upper() != "4H"]
    pat_4h = ai_data.get("pattern_4h", "none")
    pat_1h = ai_data.get("pattern_1h", "none")
    draw_ai_panel(axes[0], m4h, "4H AI-marked", tls_4h, zones_4h, pat_4h)
    draw_ai_panel(axes[1], m1h, "1H AI-marked", tls_1h, zones_1h, pat_1h)
    ts_str = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    fig.suptitle(f"King GBM AI-marked | {SYMBOL} | {ts_str} | Touch {entry:.2f}", fontsize=12, color="white")
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=72, bbox_inches="tight", facecolor="black")
    plt.close(fig)
    return buf.getvalue()

def render_trade_chart(m15_window, trade, out_path):
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(10, 5))
    for i, c in enumerate(m15_window):
        color = "#26a69a" if c["c"] >= c["o"] else "#ef5350"
        ax.plot([i, i], [c["l"], c["h"]], color=color, linewidth=0.6)
        ax.plot([i, i], [min(c["o"], c["c"]), max(c["o"], c["c"])], color=color, linewidth=1.3)
    ax.axhline(trade["entry"], color="cyan", linestyle="-", linewidth=1.3, label=f"Entry {trade['entry']:.2f}")
    ax.axhline(trade["sl"], color="red", linestyle="--", linewidth=1.3, label=f"SL {trade['sl']:.2f} ({trade.get('sl_pips',0):.0f}p)")
    ax.axhline(trade["tp"], color="green", linestyle="--", linewidth=1.3, label=f"TP {trade['tp']:.2f} ({trade.get('tp_pips',0):.0f}p)")
    ax.set_title(f"{SYMBOL} {trade['decision']} | Entry {trade['entry']:.2f} | RR {trade.get('rr',0):.2f}", fontsize=10, color="white")
    ax.set_xticks([])
    ax.grid(alpha=0.15, color="gray")
    ax.legend(loc="upper left", fontsize=8)
    fig.savefig(out_path, format="png", dpi=80, bbox_inches="tight", facecolor="black")
    plt.close(fig)
    return out_path

# ================= AI PROVIDERS =================
WORKING_PROVIDER = None
WORKING_MODEL = None

def probe_providers():
    global WORKING_PROVIDER, WORKING_MODEL
    if GROQ_API_KEY:
        models = []
        if GROQ_MODEL_SECRET: models.append(GROQ_MODEL_SECRET)
        models += ["qwen/qwen3.8-27b","qwen/qwen3.6-27b","meta-llama/llama-4-scout-17b-16e-instruct"]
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
    payload = {"model": WORKING_MODEL, "messages": [{"role":"user","content":[
        {"type":"text","text":prompt},
        {"type":"image_url","image_url":{"url":f"data:image/png;base64,{base64.b64encode(img_bytes).decode()}"}}]}],
        "max_tokens":700,"temperature":0.15}
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    for _ in range(MAX_RETRIES):
        r = requests.post("https://api.groq.com/openai/v1/chat/completions", headers=headers, json=payload, timeout=REQUEST_TIMEOUT)
        if r.status_code == 200: return r.json()["choices"][0]["message"]["content"]
        if r.status_code == 429: time.sleep(RETRY_SLEEP); continue
        return None
    return None

def call_gemini_raw(prompt, img_bytes):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{WORKING_MODEL}:generateContent?key={GEMINI_API_KEY}"
    payload = {"contents":[{"parts":[
        {"text":prompt},
        {"inline_data":{"mime_type":"image/png","data":base64.b64encode(img_bytes).decode()}}]}],
        "generationConfig":{"temperature":0.15,"maxOutputTokens":700}}
    for _ in range(MAX_RETRIES):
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

def parse_json_robust(text):
    if not text: return None
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```\w*\n?", "", text); text = re.sub(r"\n?```$", "", text)
    s = text.find("{"); e = text.rfind("}")
    if s == -1 or e == -1: return None
    try: return json.loads(text[s:e+1])
    except: return None

# ================= PROMPTS =================
CLASS_RULES = """King GBM class rules:
- Look left first: major SNR zones with 2+ clear rejections = strong; SBR/RBS flips add strength.
- Structure: HH/HL = uptrend, LH/LL = downtrend.
- Patterns: Double Top/Bottom, Triple Top/Bottom, Head & Shoulders / Inverse, Ascending/Descending/Symmetrical Triangle, Channel Up/Down, Rising/Falling Wedge, Rectangle, Flag, Pennant.
- Direction rules: Double/Triple Top, H&S, Rising Wedge, Descending Triangle, Channel Down = SELL only. Double/Triple Bottom, Inverse H&S, Falling Wedge, Ascending Triangle, Channel Up = BUY only. Rectangle/Symmetrical Triangle = breakout-dependent.
- Trendlines: drawn through 2-3 major swing highs/lows with body containment; a broken body invalidates the line.
- Scalper: 15-30 pips target, 2h max hold.
"""

def build_pass1_prompt(cand):
    return f"""You are King GBM, a Gold scalper. You see a RAW 4H + 1H chart (no lines drawn yet).
Each panel: bars indexed 0 (oldest, left) to N-1 (latest, right); y-axis is price; cyan line = current price.

{CLASS_RULES}

Task:
1. Identify any King GBM chart pattern on 4H and 1H.
2. Identify the relevant trendlines (upper resistance / lower support) using bar_index and price.
3. Identify 1-3 key horizontal SNR levels (support/resistance).
4. Current 1H price is touching {cand['touched'][0]} @ {cand['zone']:.2f}. 1H close = {cand['entry']:.2f}. 1H trend (SMA20) = {cand['trend']}.

Return ONLY JSON (no markdown):
{{
  "pattern_4h": "double_top|double_bottom|triple_top|triple_bottom|h_and_s|ih_and_s|ascending_triangle|descending_triangle|symmetrical_triangle|channel_up|channel_down|rising_wedge|falling_wedge|rectangle|flag|pennant|none",
  "pattern_1h": "same list",
  "direction_bias": "BUY|SELL|WAIT",
  "trendlines": [
    {{"timeframe":"4H|1H","type":"resistance|support","start_bar":int,"start_price":float,"end_bar":int,"end_price":float}}
  ],
  "zones": [
    {{"timeframe":"4H|1H","type":"support|resistance","price":float}}
  ],
  "reason": "short"
}}
Use only bars that exist in the chart (0..N-1). Maximum 3 trendlines total and 4 zones total. If no valid pattern or no clear lines, return empty lists and "none"/"WAIT".
"""

def build_pass2_prompt(cand, ai_data):
    return f"""You are King GBM. This is the SAME chart, now MARKED with the trendlines/zones you previously identified:
- pattern_4h = {ai_data.get('pattern_4h')}
- pattern_1h = {ai_data.get('pattern_1h')}
- direction_bias = {ai_data.get('direction_bias')}
- current 1H close = {cand['entry']:.2f}, touching {cand['touched'][0]} @ {cand['zone']:.2f}, 1H trend = {cand['trend']}

Be adversarial — try to INVALIDATE your own drawing and pattern:
1. Are white trendlines drawn on real swing points? Did any candle body break them?
2. Is the identified pattern actually textbook (not forced)?
3. Is price at the pattern boundary / key zone with a 15m rejection?
4. Direction must obey King rule (Double/Triple Top, H&S, Rising Wedge = SELL only; Double/Triple Bottom, Inverse H&S, Falling Wedge = BUY only).
5. Give Entry, SL (beyond rejection wick / pattern boundary, min 15 pips) and TP (next opposing zone, RR 1.5-3.0).
6. If anything is unclear → decision WAIT.

Return ONLY JSON (no markdown):
{{
  "drawing_valid": true|false,
  "decision": "BUY|SELL|WAIT",
  "confidence": 0-100,
  "entry": float|null,
  "sl": float|null,
  "tp": float|null,
  "trigger_quality": "clean|weak|none",
  "pattern": "same list|none",
  "reason": "short"
}}
"""

# ================= 15m REJECTION / EXITS =================
def check_15m_rejection(m15, zone, direction):
    if len(m15) < 3: return None
    for c in m15[-3:]:
        body = abs(c["c"] - c["o"]) or 0.0001
        if direction == "BUY":
            lw = min(c["o"], c["c"]) - c["l"]
            if lw >= body * 1.2 and c["l"] <= zone * 1.003:
                return c
        else:
            uw = c["h"] - max(c["o"], c["c"])
            if uw >= body * 1.2 and c["h"] >= zone * 0.997:
                return c
    return None

def validate_exits(decision, entry, ai_sl, ai_tp, rej_candle, sup_zones, res_zones, equity, mode):
    """Enforce structural SL min 15p, TP RR 1.5-3, risk cap, 3/2/1 oz ladder in low mode."""
    if decision == "BUY":
        struct_sl = rej_candle["l"] - 5 * PIP_VALUE
    else:
        struct_sl = rej_candle["h"] + 5 * PIP_VALUE
    # Use structural SL unless AI SL is even wider (safer) but within max
    if ai_sl is not None:
        if decision == "BUY": sl = min(struct_sl, ai_sl)
        else: sl = max(struct_sl, ai_sl)
    else:
        sl = struct_sl
    sl_dist = abs(entry - sl)
    sl_dist = max(sl_dist, MIN_SL_PIPS * PIP_VALUE)
    sl_dist = min(sl_dist, MAX_SL_PIPS * PIP_VALUE)
    sl = entry - sl_dist if decision == "BUY" else entry + sl_dist
    
    # TP: AI tp if valid RR, else next zone, else 2R
    tp = ai_tp
    valid_tp = False
    if tp is not None:
        rr0 = abs(tp - entry) / sl_dist
        if MIN_RR <= rr0 <= MAX_RR:
            valid_tp = True
    if not valid_tp:
        if decision == "BUY":
            above = [z for z in res_zones if z > entry + 3 * PIP_VALUE]
            tp = min(above) if above else entry + 2.0 * sl_dist
        else:
            below = [z for z in sup_zones if z < entry - 3 * PIP_VALUE]
            tp = max(below) if below else entry - 2.0 * sl_dist
    tp_dist = abs(tp - entry)
    rr = tp_dist / sl_dist
    if rr < MIN_RR: tp_dist = 2.0 * sl_dist
    elif rr > MAX_RR: tp_dist = MAX_RR * sl_dist
    rr_final = tp_dist / sl_dist
    tp = entry + tp_dist if decision == "BUY" else entry - tp_dist
    
    # Sizing with 3/2/1 oz ladder in low mode (and risk cap)
    max_risk = MAX_RISK_LOW if mode == "low" else MAX_RISK_HIGH
    if mode == "low":
        oz_opts = [o * CONTRACT_SIZE for o in LOW_OPTIONS]  # 3, 2, 1 oz
    else:
        oz_opts = [HIGH_L1 * CONTRACT_SIZE]
    oz_chosen = None
    for oz in oz_opts:
        total_risk = (sl_dist + SPREAD_PER_OZ) * oz
        if total_risk <= equity * max_risk:
            oz_chosen = oz; break
    if oz_chosen is None:
        return None
    return {"sl": sl, "tp": tp, "sl_pips": sl_dist / PIP_VALUE,
            "tp_pips": tp_dist / PIP_VALUE, "rr": rr_final, "oz": oz_chosen}

# ================= SIMULATION =================
def simulate_trade(sig, m5_list, oz_first, mode):
    decision = sig["decision"]; entry = sig["entry"]; sl = sig["sl"]; tp_l1 = sig["tp"]
    if mode == "low":
        layers = [{"entry": entry, "oz": oz_first, "tp": tp_l1, "active": True, "level": 1}]
    else:
        sl_dist = abs(entry - sl)
        if decision == "BUY":
            l2_trig = entry - sl_dist / 3; l3_trig = entry - sl_dist * 2 / 3
            l2_tp = entry - LAYER_TP_BUFFER; l3_tp = l2_trig - LAYER_TP_BUFFER
        else:
            l2_trig = entry + sl_dist / 3; l3_trig = entry + sl_dist * 2 / 3
            l2_tp = entry + LAYER_TP_BUFFER; l3_tp = l2_trig + LAYER_TP_BUFFER
        layers = [
            {"entry": entry, "oz": HIGH_L1 * CONTRACT_SIZE, "tp": tp_l1, "active": True, "level": 1},
            {"entry": l2_trig, "oz": HIGH_L2 * CONTRACT_SIZE, "tp": l2_tp, "active": False, "trigger": l2_trig, "level": 2},
            {"entry": l3_trig, "oz": HIGH_L3 * CONTRACT_SIZE, "tp": l3_tp, "active": False, "trigger": l3_trig, "level": 3},
        ]
    start_ts = sig["ts"] + 300; end_ts = sig["ts"] + MAX_HOLD_MINUTES * 60
    total_pnl = 0.0; outcomes = []; last_c = entry
    for mts, mo, mh, ml, mc in m5_list:
        if mts < start_ts: continue
        if mts > end_ts: break
        last_c = mc
        for layer in layers:
            if layer["active"] or "trigger" not in layer: continue
            trig = layer["trigger"]
            if decision == "BUY" and ml <= trig: layer["active"] = True
            elif decision == "SELL" and mh >= trig: layer["active"] = True
        sl_hit = (ml <= sl) if decision == "BUY" else (mh >= sl)
        if sl_hit:
            for layer in layers:
                if not layer["active"]: continue
                pnl = ((sl - layer["entry"]) if decision == "BUY" else (layer["entry"] - sl)) * layer["oz"] - SPREAD_PER_OZ * layer["oz"]
                total_pnl += pnl; outcomes.append({"level": layer["level"], "outcome": "SL", "pnl": pnl}); layer["active"] = False
            break
        for layer in layers:
            if not layer["active"]: continue
            tp = layer["tp"]
            tp_hit = (mh >= tp) if decision == "BUY" else (ml <= tp)
            if tp_hit:
                pnl = ((tp - layer["entry"]) if decision == "BUY" else (layer["entry"] - tp)) * layer["oz"] - SPREAD_PER_OZ * layer["oz"]
                total_pnl += pnl; outcomes.append({"level": layer["level"], "outcome": "TP", "pnl": pnl}); layer["active"] = False
        if not any(l["active"] for l in layers): break
    for layer in layers:
        if not layer["active"]: continue
        pnl = ((last_c - layer["entry"]) if decision == "BUY" else (layer["entry"] - last_c)) * layer["oz"] - SPREAD_PER_OZ * layer["oz"]
        total_pnl += pnl; outcomes.append({"level": layer["level"], "outcome": "TIME_STOP", "pnl": pnl}); layer["active"] = False
    return {"pnl": total_pnl, "outcomes": outcomes, "mode": mode}

# ================= MAIN =================
def main():
    global WORKING_PROVIDER, WORKING_MODEL
    if not GROQ_API_KEY and not GEMINI_API_KEY:
        print("ERROR: missing AI keys"); return
    probe_providers()
    if not WORKING_PROVIDER:
        print("ERROR: no working AI model"); return
    print(f"King GBM v10 | AI-first 2-pass drawing | ${STARTING_CAPITAL} | Bitget 2000x")
    h4 = fetch_tradfi(SYMBOL, "4h", 600); h1 = fetch_tradfi(SYMBOL, "1h", 2000)
    m15 = fetch_tradfi(SYMBOL, "15m", 4000); m5 = fetch_tradfi(SYMBOL, "5m", 12000)
    print(f"Loaded 4H {len(h4)} | 1H {len(h1)} | 15m {len(m15)} | 5m {len(m5)}")
    m5_list = [(c["t"], c["o"], c["h"], c["l"], c["c"]) for c in m5]
    now_ts = h1[-1]["t"]; start_ts = now_ts - SAMPLE_DAYS * 86400
    candidates = []; last_cand_ts = 0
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
        # Candidate just based on price touching a swing low/high cluster (no drawn lines)
        hour_m5 = [c for c in m5 if c["t"] >= hour_ts and c["t"] < hour_ts + 3600]
        if not hour_m5: continue
        # simple reference zone: recent 24h low/high midpoint
        recent = h1[i-48:i]
        lo = min(c["l"] for c in recent); hi = max(c["h"] for c in recent)
        found = None
        if trend == "up":
            for c5 in hour_m5:
                if abs(c5["l"] - lo) / PIP_VALUE <= 20:
                    found = {"ts": c5["t"], "entry": c5["c"], "zone": lo, "touched": ("support", lo), "trend": trend}
                    break
        else:
            for c5 in hour_m5:
                if abs(c5["h"] - hi) / PIP_VALUE <= 20:
                    found = {"ts": c5["t"], "entry": c5["c"], "zone": hi, "touched": ("resistance", hi), "trend": trend}
                    break
        if not found or is_news_window(found["ts"]): continue
        m15_prior = [c for c in m15 if c["t"] <= found["ts"]]
        if len(m15_prior) < 20: continue
        found["m15_window"] = m15_prior[-120:]
        found["m1h_window"] = h1[i-100:i]
        found["m4h_window"] = [c for c in h4 if c["t"] <= found["ts"]][-100:]
        candidates.append(found); last_cand_ts = found["ts"]
        print(f"Candidate {len(candidates)}: {datetime.fromtimestamp(found['ts'], tz=timezone.utc).strftime('%Y-%m-%d %H:%M')} {found['trend']} {found['touched'][0]}@{found['zone']:.2f}")
    print(f"\nFound {len(candidates)} candidates. Running AI-first 2-pass pipeline...\n")
    equity = STARTING_CAPITAL; peak = equity; max_dd = 0.0; trade_log = []; ai_errors = 0
    for idx, cand in enumerate(candidates):
        print(f"[{idx+1}/{len(candidates)}] eq=${equity:.2f} {cand['trend']} {cand['touched'][0]}@{cand['zone']:.2f}")
        raw_png = render_raw_lineup(cand["m4h_window"], cand["m1h_window"], cand["ts"], cand["entry"])
        raw_path = os.path.join(ARTIFACT_DIR, f"raw_{idx+1:02d}.png")
        with open(raw_path, "wb") as f: f.write(raw_png)
        tg_photo(f"RAW #{idx+1} {cand['trend']} touch @ {cand['entry']:.2f} (Pass1)", raw_path)
        
        # PASS 1
        p1_text = ask_vision(build_pass1_prompt(cand), raw_png)
        ai1 = parse_json_robust(p1_text)
        if not ai1:
            print("  Pass1 AI error"); ai_errors += 1; time.sleep(SLEEP_BETWEEN_CALLS); continue
        print(f"  Pass1: pat4h={ai1.get('pattern_4h')} pat1h={ai1.get('pattern_1h')} bias={ai1.get('direction_bias')} lines={len(ai1.get('trendlines',[]))} zones={len(ai1.get('zones',[]))}")
        
        # DRAW AI lines
        marked_png = render_ai_marked(cand["m4h_window"], cand["m1h_window"], cand["ts"], cand["entry"], ai1)
        marked_path = os.path.join(ARTIFACT_DIR, f"marked_{idx+1:02d}.png")
        with open(marked_path, "wb") as f: f.write(marked_png)
        tg_photo(f"AI-MARKED #{idx+1} pat1H={ai1.get('pattern_1h')} bias={ai1.get('direction_bias')}", marked_path)
        
        # PASS 2
        p2_text = ask_vision(build_pass2_prompt(cand, ai1), marked_png)
        ai2 = parse_json_robust(p2_text)
        if not ai2:
            print("  Pass2 AI error"); ai_errors += 1; time.sleep(SLEEP_BETWEEN_CALLS); continue
        drawing_valid = bool(ai2.get("drawing_valid"))
        decision = (ai2.get("decision") or "WAIT").upper()
        conf = ai2.get("confidence", 0)
        trigger = ai2.get("trigger_quality", "none")
        print(f"  Pass2: valid={drawing_valid} {decision} conf={conf} trigger={trigger}")
        tg_photo(f"VERIFY #{idx+1} valid={drawing_valid} {decision} conf={conf} trig={trigger}", marked_path)
        
        if not drawing_valid or decision not in ("BUY","SELL") or conf < MIN_CONFIDENCE or trigger == "none":
            time.sleep(SLEEP_BETWEEN_CALLS); continue
        
        # Enforce pattern-direction from AI Pass1/Pass2 pattern
        pat_name = ai2.get("pattern") or ai1.get("pattern_1h") or "none"
        pat_lower = str(pat_name).lower()
        dir_ok = True
        if ("top" in pat_lower or "h_and_s" in pat_lower or "rising_wedge" in pat_lower or "channel_down" in pat_lower) and "bottom" not in pat_lower:
            if decision != "SELL": dir_ok = False
        if ("bottom" in pat_lower or "ih_and_s" in pat_lower or "falling_wedge" in pat_lower or "channel_up" in pat_lower):
            if decision != "BUY": dir_ok = False
        if not dir_ok:
            print("  skipped: pattern-direction mismatch"); time.sleep(SLEEP_BETWEEN_CALLS); continue
        
        # 15m rejection required
        rej = check_15m_rejection(cand["m15_window"], cand["zone"], decision)
        if not rej:
            print("  skipped: no 15m rejection"); time.sleep(SLEEP_BETWEEN_CALLS); continue
        
        mode = "low" if equity < SWITCH_CAPITAL else "high"
        zones_1h = [float(z["price"]) for z in (ai1.get("zones") or []) if str(z.get("timeframe","1H")).upper() != "4H" and "price" in z]
        sup_zones = [z for z in zones_1h if z < cand["entry"]]
        res_zones = [z for z in zones_1h if z > cand["entry"]]
        exits = validate_exits(decision, cand["entry"], ai2.get("sl"), ai2.get("tp"), rej, sup_zones, res_zones, equity, mode)
        if exits is None:
            print(f"  skipped: no viable exit for eq ${equity:.2f}"); time.sleep(SLEEP_BETWEEN_CALLS); continue
        
        sig = {"ts": cand["ts"], "decision": decision, "entry": cand["entry"], "sl": exits["sl"], "tp": exits["tp"]}
        result = simulate_trade(sig, m5_list, exits["oz"], mode)
        pnl = result["pnl"]; equity += pnl
        if equity > peak: peak = equity
        dd = (peak - equity) / peak * 100 if peak > 0 else 0
        if dd > max_dd: max_dd = dd
        outcome_str = "|".join(f"L{o['level']}:{o['outcome']}" for o in result["outcomes"]) or "NONE"
        trade_log.append({"idx": idx+1, "mode": mode, "pattern": pat_name, "outcome": outcome_str, "pnl": pnl, "equity": equity,
                          "sl_pips": exits["sl_pips"], "tp_pips": exits["tp_pips"], "rr": exits["rr"], "oz": exits["oz"]})
        chart_path = os.path.join(ARTIFACT_DIR, f"trade_{idx+1:02d}_{decision}.png")
        render_trade_chart(cand["m15_window"],
                           {"decision": decision, "entry": cand["entry"], "sl": exits["sl"], "tp": exits["tp"],
                            "sl_pips": exits["sl_pips"], "tp_pips": exits["tp_pips"], "rr": exits["rr"]}, chart_path)
        tg_photo(f"📊 *{SYMBOL} {decision}* {pat_name} conf={conf}\nEntry {cand['entry']:.2f} | SL {exits['sl']:.2f} ({exits['sl_pips']:.0f}p) | TP {exits['tp']:.2f} ({exits['tp_pips']:.0f}p) | RR {exits['rr']:.2f}\nSize {exits['oz']:.0f} oz | {outcome_str} | PnL ${pnl:+.2f} | Eq ${equity:.2f}", chart_path)
        time.sleep(SLEEP_BETWEEN_CALLS)
    print("\n=== DYNAMIC MODE TRADE LOG ===")
    print(f"{'#':>3} {'Mode':>4} {'Pattern':<20} {'Outcome':<20} {'SLp':>4} {'TPp':>4} {'RR':>5} {'Oz':>3} {'PnL':>8} {'Eq':>8}")
    for t in trade_log:
        print(f"{t['idx']:>3} {t['mode']:>4} {t['pattern'][:20]:<20} {t['outcome']:<20} {t['sl_pips']:>4.0f} {t['tp_pips']:>4.0f} {t['rr']:>5.2f} {t['oz']:>3.0f} ${t['pnl']:>+7.2f} ${t['equity']:>7.2f}")
    print("\n=== FINAL ===")
    print(f"AI errors: {ai_errors}")
    print(f"Starting: ${STARTING_CAPITAL:.2f}")
    print(f"Final equity: ${equity:.2f}")
    print(f"Return: {((equity - STARTING_CAPITAL)/STARTING_CAPITAL*100):+.2f}%")
    print(f"Max DD: {max_dd:.1f}%")
    print(f"Trades taken: {len(trade_log)}")
    print(f"Modes: low={sum(1 for t in trade_log if t['mode']=='low')} high={sum(1 for t in trade_log if t['mode']=='high')}")

if __name__ == "__main__":
    main()
