import os, json, time, base64, io, re
import requests
import pandas as pd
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

# ===== KING GBM PARAMS =====
SMA_LEN_1H = 20
SNR_LOOKBACK = 100
SNR_SWING_WIN = 3
SNR_CLUSTER_TOL = 0.005
SNR_MIN_TOUCHES = 2
TOUCH_TOL_UP = 0.003
TOUCH_TOL_DOWN = 0.008
SL_BUFFER_PCT = 0.0005
MAX_HOLD_MINUTES = 120
MIN_CONFIDENCE = 70
MAX_ZONE_DIST_PIPS = 12
PIP_VALUE = 0.10

# ===== DYNAMIC MODE =====
SWITCH_CAPITAL = 50.0
LOW_MODE_LOTS = 0.03         # $10 mode: 3 x 0.01
HIGH_MODE_L1 = 0.03          # $50+ L1: 3 x 0.01
HIGH_MODE_L2 = 0.03          # $50+ L2: 3 x 0.01
HIGH_MODE_L3 = 0.05          # $50+ L3: 5 x 0.01
LAYER_TP_BUFFER = 0.20       # "little above/below" = 2 pips

STRONG_PATTERNS = {"double_bottom","double_top","h_and_s","ih_and_s","trendline","rbs","sbr","triangle","wedge","flag"}

MAX_CANDIDATES = 20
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

def detect_pivots(candles, w=SNR_SWING_WIN):
    """Return (highs, lows) lists of (idx, price)"""
    highs, lows = [], []
    n = len(candles)
    for i in range(w, n - w):
        win_h = [c["h"] for c in candles[i-w:i+w+1]]
        win_l = [c["l"] for c in candles[i-w:i+w+1]]
        if candles[i]["h"] == max(win_h):
            highs.append((i, candles[i]["h"]))
        if candles[i]["l"] == min(win_l):
            lows.append((i, candles[i]["l"]))
    return highs, lows

def cluster_pivots(prices, tol=SNR_CLUSTER_TOL, min_t=SNR_MIN_TOUCHES):
    if not prices: return []
    prices = sorted(prices)
    clusters = []
    for p in prices:
        if clusters and abs(p - clusters[-1][-1]) / clusters[-1][-1] <= tol:
            clusters[-1].append(p)
        else:
            clusters.append([p])
    return [sum(cl)/len(cl) for cl in clusters if len(cl) >= min_t]

def fit_trendline(points):
    """Fit line through last 2-3 points. Returns (slope, intercept) in (x, price) space."""
    if len(points) < 2: return None
    if len(points) >= 3:
        pts = points[-3:]
        xs = np.array([p[0] for p in pts], dtype=float)
        ys = np.array([p[1] for p in pts], dtype=float)
        try:
            slope, intercept = np.polyfit(xs, ys, 1)
            pred = slope * xs + intercept
            max_err = np.max(np.abs(ys - pred) / ys)
            if max_err < 0.005:
                return (float(slope), float(intercept))
        except: pass
    p1, p2 = points[-2], points[-1]
    if p2[0] == p1[0]: return None
    slope = (p2[1] - p1[1]) / (p2[0] - p1[0])
    intercept = p1[1] - slope * p1[0]
    return (float(slope), float(intercept))

def compute_atr(candles, n=14):
    if len(candles) < n + 1: return None
    trs = []
    for k in range(1, len(candles)):
        c = candles[k]
        prev = candles[k-1]["c"]
        trs.append(max(c["h"]-c["l"], abs(c["h"]-prev), abs(c["l"]-prev)))
    return sum(trs[-n:]) / n

def draw_lineup_panel(ax, candles, title):
    """Draw candles + trendlines + SNR boxes + HH/HL labels."""
    n = len(candles)
    if n < 20:
        ax.text(0.5, 0.5, "Not enough data", transform=ax.transAxes, ha="center")
        ax.set_title(title, fontsize=10, color="white")
        return {"highs": [], "lows": [], "res_zones": [], "sup_zones": []}
    
    # Candles
    for i, c in enumerate(candles):
        color = "#26a69a" if c["c"] >= c["o"] else "#ef5350"
        ax.plot([i, i], [c["l"], c["h"]], color=color, linewidth=0.5, alpha=0.9)
        body_top = max(c["o"], c["c"])
        body_bot = min(c["o"], c["c"])
        ax.plot([i, i], [body_bot, body_top], color=color, linewidth=1.2)
    
    highs, lows = detect_pivots(candles, SNR_SWING_WIN)
    
    # Trendlines
    upper_fit = fit_trendline(highs)
    lower_fit = fit_trendline(lows)
    x_end = n + 15
    
    if upper_fit is not None:
        slope, intercept = upper_fit
        x_start = highs[-2][0] if len(highs) >= 2 else 0
        y_start = slope * x_start + intercept
        y_end = slope * x_end + intercept
        ax.plot([x_start, x_end], [y_start, y_end], color="white", linewidth=1.3, alpha=0.75)
    
    if lower_fit is not None:
        slope, intercept = lower_fit
        x_start = lows[-2][0] if len(lows) >= 2 else 0
        y_start = slope * x_start + intercept
        y_end = slope * x_end + intercept
        ax.plot([x_start, x_end], [y_start, y_end], color="white", linewidth=1.3, alpha=0.75)
    
    # SNR boxes
    res_zones = cluster_pivots([p for _, p in highs])
    sup_zones = cluster_pivots([p for _, p in lows])
    for z in res_zones:
        half = z * 0.0025
        ax.fill_between([0, x_end], z - half, z + half, color="#ef5350", alpha=0.18)
    for z in sup_zones:
        half = z * 0.0025
        ax.fill_between([0, x_end], z - half, z + half, color="#26a69a", alpha=0.18)
    
    # HH/HL/LH/LL labels
    if len(highs) >= 2:
        last_h = highs[-4:]
        for idx in range(1, len(last_h)):
            i, price = last_h[idx]
            prev_price = last_h[idx-1][1]
            label = "HH" if price > prev_price else "LH"
            ax.text(i, price + price * 0.0015, label, color="yellow", fontsize=7, ha="center", va="bottom")
    if len(lows) >= 2:
        last_l = lows[-4:]
        for idx in range(1, len(last_l)):
            i, price = last_l[idx]
            prev_price = last_l[idx-1][1]
            label = "HL" if price > prev_price else "LL"
            ax.text(i, price - price * 0.0015, label, color="cyan", fontsize=7, ha="center", va="top")
    
    # Current price line
    current = candles[-1]["c"]
    ax.axhline(current, color="cyan", linestyle="-", linewidth=1.0, alpha=0.8)
    ax.text(x_end, current, f" {current:.2f}", color="cyan", fontsize=8, va="center", ha="left")
    
    ax.set_title(title, fontsize=10, color="white")
    ax.set_xticks([])
    ax.grid(alpha=0.12, color="gray")
    return {"highs": highs, "lows": lows, "res_zones": res_zones, "sup_zones": sup_zones,
            "upper_fit": upper_fit, "lower_fit": lower_fit}

def render_lineup(m4h, m1h, ts, entry, decision_label="?"):
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    ts_str = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    info_4h = draw_lineup_panel(axes[0], m4h[-100:], f"4H — {SYMBOL} — {ts_str}")
    info_1h = draw_lineup_panel(axes[1], m1h[-100:], f"1H — Setup @ {entry:.2f}")
    fig.suptitle(f"King GBM Lineup | {decision_label}", fontsize=12, color="white")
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
    ax.axhline(trade["entry"], color="cyan", linestyle="-", linewidth=1.3, label=f"Entry {trade['entry']:.2f}")
    ax.axhline(trade["sl"], color="red", linestyle="--", linewidth=1.3, label=f"SL {trade['sl']:.2f}")
    ax.axhline(trade["tp"], color="green", linestyle="--", linewidth=1.3, label=f"TP {trade['tp']:.2f}")
    ax.set_title(f"{SYMBOL} {trade['decision']} | Entry {trade['entry']:.2f}", fontsize=10, color="white")
    ax.set_xticks([])
    ax.grid(alpha=0.12, color="gray")
    ax.legend(loc="upper left", fontsize=8)
    fig.savefig(out_path, format="png", dpi=80, bbox_inches="tight", facecolor="black")
    plt.close(fig)
    return out_path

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

You are looking at 2 panels:
- TOP: 4H chart with drawn diagonal trendlines (upper through recent swing highs, lower through recent swing lows), shaded SNR boxes (red resistance, green support), HH/HL/LH/LL labels on major swings
- BOTTOM: 1H chart with same drawings, showing the current setup touch

Setup being considered:
- 1H trend (SMA20): {cand['trend']}
- Current 1H/15m close: {cand['entry']:.2f}
- Touching 1H {cand['touched'][0]} zone at {cand['zone']:.2f}
- Distance: {cand['dist_pips']:.1f} pips

Rules for confirmation:
1. LOOK AT THE DRAWN TRENDLINES - do price and structure respect them?
2. LOOK AT THE SNR BOXES - is the current touch at a shaded box (strong zone)?
3. HH/HL/LH/LL labels - does the 1H/4H structure align with the trade direction?
4. Any chart pattern visible (double bottom/top, H&S, wedge, triangle, flag, trendline bounce)?
5. Direction: BUY if 1H trend UP + support zone + bullish structure. SELL if 1H trend DOWN + resistance zone + bearish structure.
6. Confidence 70+ for clear setups, 80+ for textbook.

Return ONLY JSON:
{{"decision":"BUY"|"SELL"|"WAIT","confidence":0-100,"pattern":"double_bottom"|"double_top"|"h_and_s"|"ih_and_s"|"trendline"|"rbs"|"sbr"|"triangle"|"wedge"|"flag"|"none","trigger_quality":"clean"|"weak"|"none","reason":"short"}}
"""

def simulate_trade(sig, m5_list, equity_start):
    """Simulate trade with dynamic mode. Returns (total_pnl, outcomes)."""
    decision = sig["decision"]
    entry = sig["entry"]
    sl = sig["sl"]
    tp_l1 = sig["tp"]
    
    if equity_start < SWITCH_CAPITAL:
        # $10 mode: 3 x 0.01 at entry, no layers
        layers = [{"entry": entry, "oz": LOW_MODE_LOTS, "tp": tp_l1, "active": True, "level": 1}]
        mode_used = "low"
    else:
        # $50+ mode: 3 layers
        sl_dist = abs(entry - sl)
        if decision == "BUY":
            l2_trig = entry - sl_dist * (1/3)
            l3_trig = entry - sl_dist * (2/3)
            l2_tp = entry - LAYER_TP_BUFFER
            l3_tp = l2_trig - LAYER_TP_BUFFER
        else:
            l2_trig = entry + sl_dist * (1/3)
            l3_trig = entry + sl_dist * (2/3)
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
        
        # Activations first
        for layer in layers:
            if layer["active"]: continue
            if "trigger" not in layer: continue
            trig = layer["trigger"]
            if decision == "BUY":
                if ml <= trig: layer["active"] = True
            else:
                if mh >= trig: layer["active"] = True
        
        # SL check
        sl_hit = (ml <= sl) if decision == "BUY" else (mh >= sl)
        if sl_hit:
            for layer in layers:
                if layer["active"]:
                    if decision == "BUY":
                        pnl = (sl - layer["entry"]) * layer["oz"] - SPREAD_PER_OZ * layer["oz"]
                    else:
                        pnl = (layer["entry"] - sl) * layer["oz"] - SPREAD_PER_OZ * layer["oz"]
                    total_pnl += pnl
                    outcomes.append({"level": layer["level"], "outcome": "SL", "pnl": pnl})
                    layer["active"] = False
            break
        
        # TP check for active layers
        for layer in layers:
            if not layer["active"]: continue
            tp = layer["tp"]
            tp_hit = (mh >= tp) if decision == "BUY" else (ml <= tp)
            if tp_hit:
                if decision == "BUY":
                    pnl = (tp - layer["entry"]) * layer["oz"] - SPREAD_PER_OZ * layer["oz"]
                else:
                    pnl = (layer["entry"] - tp) * layer["oz"] - SPREAD_PER_OZ * layer["oz"]
                total_pnl += pnl
                outcomes.append({"level": layer["level"], "outcome": "TP", "pnl": pnl})
                layer["active"] = False
        
        if not any(layer["active"] for layer in layers):
            break
    
    # Time-stop remaining
    for layer in layers:
        if layer["active"]:
            if decision == "BUY":
                pnl = (last_c - layer["entry"]) * layer["oz"] - SPREAD_PER_OZ * layer["oz"]
            else:
                pnl = (layer["entry"] - last_c) * layer["oz"] - SPREAD_PER_OZ * layer["oz"]
            total_pnl += pnl
            outcomes.append({"level": layer["level"], "outcome": "TIME_STOP", "pnl": pnl})
            layer["active"] = False
    
    return {"pnl": total_pnl, "outcomes": outcomes, "mode": mode_used}

def main():
    global WORKING_PROVIDER, WORKING_MODEL
    if not GROQ_API_KEY and not GEMINI_API_KEY:
        print("ERROR: missing AI keys"); return
    probe_providers()
    if not WORKING_PROVIDER:
        print("ERROR: no working AI model"); return

    print(f"King GBM Gold v5 | Dynamic $10/$50 mode | ${STARTING_CAPITAL} | Bitget 2000x")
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

    for i in range(SNR_LOOKBACK + SMA_LEN_1H, len(h1)):
        hour_ts = h1[i]["t"]
        if hour_ts < start_ts: continue
        if len(candidates) >= MAX_CANDIDATES: break
        if hour_ts - last_cand_ts < ENTRY_COOLDOWN_HOURS * 3600: continue

        h1_closed = h1[i - SNR_LOOKBACK:i]
        if len(h1_closed) < SMA_LEN_1H: continue
        sma20 = sum(c["c"] for c in h1[i - SMA_LEN_1H:i]) / SMA_LEN_1H
        prev_close = h1[i-1]["c"]
        trend = "up" if prev_close > sma20 else "down"
        
        highs_h, lows_h = detect_pivots(h1_closed, SNR_SWING_WIN)
        supports = cluster_pivots([p for _, p in lows_h])
        resistances = cluster_pivots([p for _, p in highs_h])

        hour_m5 = [c for c in m5 if c["t"] >= hour_ts and c["t"] < hour_ts + 3600]
        if not hour_m5: continue

        found = None
        if trend == "up":
            for c5 in hour_m5:
                for sup in supports:
                    if abs(c5["c"] - sup) / PIP_VALUE <= MAX_ZONE_DIST_PIPS and c5["l"] <= sup * (1 + TOUCH_TOL_UP):
                        found = {"ts": c5["t"], "entry": c5["c"], "zone": sup,
                                 "touched": ("support", sup), "trend": trend,
                                 "supports": supports, "resistances": resistances,
                                 "dist_pips": abs(c5["c"] - sup) / PIP_VALUE}
                        break
                if found: break
        else:
            for c5 in hour_m5:
                for res in resistances:
                    if abs(c5["c"] - res) / PIP_VALUE <= MAX_ZONE_DIST_PIPS and c5["h"] >= res * (1 - TOUCH_TOL_DOWN):
                        found = {"ts": c5["t"], "entry": c5["c"], "zone": res,
                                 "touched": ("resistance", res), "trend": trend,
                                 "supports": supports, "resistances": resistances,
                                 "dist_pips": abs(c5["c"] - res) / PIP_VALUE}
                        break
                if found: break

        if not found or is_news_window(found["ts"]): continue

        m15_prior = [c for c in m15 if c["t"] <= found["ts"]]
        atr = compute_atr(m15_prior[-20:])
        if atr is None or atr <= 0: continue
        found["atr"] = atr
        found["m15_window"] = m15_prior[-120:]
        found["m1h_window"] = h1[i-100:i]  # last 100 1H candles
        found["m4h_window"] = [c for c in h4 if c["t"] <= found["ts"]][-100:]

        candidates.append(found)
        last_cand_ts = found["ts"]
        print(f"Candidate {len(candidates)}: {datetime.fromtimestamp(found['ts'], tz=timezone.utc).strftime('%Y-%m-%d %H:%M')} {found['trend']} {found['touched'][0]}@{found['zone']:.2f} entry={found['entry']:.2f}")

    print(f"\nFound {len(candidates)} candidates. Running Vision AI with 4H+1H lineup charts...\n")

    trade_signals = []
    ai_errors = 0

    for idx, cand in enumerate(candidates):
        print(f"[{idx+1}/{len(candidates)}] {datetime.fromtimestamp(cand['ts'], tz=timezone.utc).strftime('%Y-%m-%d %H:%M')} {cand['trend']} {cand['touched'][0]}@{cand['zone']:.2f} entry={cand['entry']:.2f}")
        
        # Render lineup (4H + 1H panels with trendlines, boxes, HH/HL)
        lineup_png, info_4h, info_1h = render_lineup(
            cand["m4h_window"], cand["m1h_window"], cand["ts"], cand["entry"], "pending AI"
        )
        
        # Run AI
        text = ask_vision(build_prompt(cand), lineup_png)
        parsed = parse_ai_json(text)
        
        if not parsed:
            print(f"  invalid JSON")
            lineup_path = os.path.join(ARTIFACT_DIR, f"lineup_{idx+1:02d}_error.png")
            with open(lineup_path, "wb") as f: f.write(lineup_png)
            tg_photo(f"#{idx+1} — AI error (no verdict)\nTouch @ {cand['entry']:.2f}", lineup_path)
            ai_errors += 1
            time.sleep(SLEEP_BETWEEN_CALLS)
            continue
        
        decision = (parsed.get("decision") or "WAIT").upper()
        conf = parsed.get("confidence", 0)
        pattern = parsed.get("pattern", "none")
        trigger = parsed.get("trigger_quality", "none")
        reason = parsed.get("reason", "")
        print(f"  AI: {decision} conf={conf} pattern={pattern} trigger={trigger} | {reason[:80]}")
        
        # Send lineup with AI verdict in caption
        lineup_path = os.path.join(ARTIFACT_DIR, f"lineup_{idx+1:02d}_{decision}.png")
        with open(lineup_path, "wb") as f: f.write(lineup_png)
        tg_photo(
            f"#{idx+1} *{decision}* (conf {conf})\nPattern: {pattern} | Trigger: {trigger}\nTouch @ {cand['entry']:.2f} ({cand['trend']} 1H)",
            lineup_path
        )

        # Validate for trade
        valid = decision in ("BUY","SELL") and conf >= MIN_CONFIDENCE
        if valid:
            if decision == "BUY" and cand["trend"] != "up": valid = False
            if decision == "SELL" and cand["trend"] != "down": valid = False
        if valid:
            if not (trigger == "clean" or (trigger == "weak" and pattern in STRONG_PATTERNS)):
                valid = False
        if not valid:
            time.sleep(SLEEP_BETWEEN_CALLS)
            continue

        # Build SL/TP: structural (below/above zone, wider than noise)
        entry = cand["entry"]
        zone = cand["zone"]
        if decision == "BUY":
            raw_sl = zone - abs(zone) * SL_BUFFER_PCT
            sl = raw_sl
            # TP: next resistance OR 30 pips fallback, but allow wider
            above = [r for r in cand["resistances"] if r > entry + 5 * PIP_VALUE]
            if above:
                tp = min(above)
                tp = min(tp, entry + 100 * PIP_VALUE)  # cap $10
            else:
                tp = entry + 30 * PIP_VALUE
        else:
            raw_sl = zone + abs(zone) * SL_BUFFER_PCT
            sl = raw_sl
            below = [s for s in cand["supports"] if s < entry - 5 * PIP_VALUE]
            if below:
                tp = max(below)
                tp = max(tp, entry - 100 * PIP_VALUE)
            else:
                tp = entry - 30 * PIP_VALUE

        sl_pips = abs(entry - sl) / PIP_VALUE
        tp_pips = abs(tp - entry) / PIP_VALUE
        rr = tp_pips / sl_pips if sl_pips > 0 else 0

        if rr < 1.0:
            print(f"  skipped: R:R {rr:.2f} too low")
            time.sleep(SLEEP_BETWEEN_CALLS)
            continue

        trade_signals.append({
            "idx": idx+1, "ts": cand["ts"], "decision": decision,
            "entry": entry, "sl": sl, "tp": tp,
            "pattern": pattern, "conf": conf, "reason": reason,
            "sl_pips": sl_pips, "tp_pips": tp_pips, "rr": rr
        })

        # Send 15m trigger chart
        chart_path = os.path.join(ARTIFACT_DIR, f"trade_{idx+1:02d}_{decision}.png")
        render_trade_chart(cand["m15_window"],
                           {"decision": decision, "entry": entry, "sl": sl, "tp": tp},
                           chart_path)
        tg_photo(
            f"📊 *{SYMBOL} {decision}* — {pattern} (conf {conf})\n"
            f"Entry {entry:.2f} | SL {sl:.2f} ({sl_pips:.0f}p) | TP {tp:.2f} ({tp_pips:.0f}p)\n"
            f"RR {rr:.2f}",
            chart_path
        )
        time.sleep(SLEEP_BETWEEN_CALLS)

    print(f"\n=== AI DONE: {len(trade_signals)} valid signals, {ai_errors} errors ===")

    # Simulate with dynamic $10/$50 mode
    equity = STARTING_CAPITAL
    peak = equity
    max_dd = 0.0
    trade_log = []
    modes = []
    
    for sig in trade_signals:
        if equity < MIN_EQUITY:
            trade_log.append({"outcome": "SKIP_LOW_EQUITY", "pnl": 0, "equity": equity})
            continue
        
        # Margin check for L1
        entry = sig["entry"]
        margin_l1 = (entry * LOW_MODE_LOTS * CONTRACT_SIZE / LOT_SIZE * 0.01) / LEVERAGE if False else (entry * (0.03 * 100)) / LEVERAGE
        # 0.03 lot = 3 oz, margin = 3 * entry / leverage
        oz_l1 = 0.03 * 100  # 3 oz
        margin_l1 = (entry * oz_l1) / LEVERAGE
        if margin_l1 * 1.05 > equity:
            trade_log.append({"outcome": "SKIP_MARGIN", "pnl": 0, "equity": equity})
            continue
        
        result = simulate_trade(sig, m5_list, equity)
        pnl = result["pnl"]
        mode = result["mode"]
        modes.append(mode)
        equity += pnl
        
        trade_log.append({
            "outcome": "+".join(f"L{o['level']}:{o['outcome']}" for o in result["outcomes"]) or "NONE",
            "pnl": pnl, "equity": equity, "mode": mode, "outcomes": result["outcomes"]
        })
        
        if equity > peak: peak = equity
        dd = (peak - equity) / peak * 100 if peak > 0 else 0
        if dd > max_dd: max_dd = dd

    print(f"\n=== DYNAMIC MODE SIMULATION ($10 start, switches to $50+ mode) ===")
    print(f"{'#':>3} {'Mode':>4} {'Outcome':<30} {'PnL':>8} {'Equity':>9}")
    for i, t in enumerate(trade_log, 1):
        print(f"{i:>3} {t.get('mode','-'):>4} {t.get('outcome',''):<30} ${t.get('pnl',0):>+7.2f} ${t.get('equity',0):>8.2f}")

    print(f"\n=== FINAL RESULT ===")
    print(f"Starting: ${STARTING_CAPITAL:.2f}")
    print(f"Final equity: ${equity:.2f}")
    print(f"Net return: {((equity - STARTING_CAPITAL)/STARTING_CAPITAL * 100):+.2f}%")
    print(f"Max drawdown: {max_dd:.1f}%")
    print(f"Trades taken: {len([t for t in trade_log if t.get('pnl', 0) != 0])}")
    print(f"Modes used: low={modes.count('low')}, high={modes.count('high')}")

if __name__ == "__main__":
    main()
