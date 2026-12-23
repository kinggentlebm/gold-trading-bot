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

CONTRACT_SIZE = 100.0
LOT_SIZE = 0.01
SPREAD_PER_OZ = 0.27
LEVERAGE = 2000.0
STOP_OUT_LEVEL = 0.50
MIN_EQUITY = 1.0

# ZigZag (major pivots)
ZZ_4H = 0.008
ZZ_1H = 0.005
ZONE_TOL_PCT = 0.006
ZONE_MIN_TOUCHES = 2
MAX_ZONES = 2
LABEL_KEEP = 4

# Dynamic mode
SWITCH_CAPITAL = 50.0
LOW_LOTS = 0.03
LOW_LOTS_FB = 0.02
HIGH_L1 = 0.03
HIGH_L2 = 0.03
HIGH_L3 = 0.05
LAYER_TP_BUFFER = 0.20

# Risk
PIP_VALUE = 0.10
MIN_SL_PIPS = 15
MAX_SL_PIPS = 40
MIN_RR = 1.5
MAX_RR = 3.0
MAX_HOLD_MINUTES = 180
MIN_CONFIDENCE = 70
MAX_ZONE_DIST_PIPS = 15
MAX_RISK_LOW = 0.55
MAX_RISK_HIGH = 0.20

# FIXED: real sample
MAX_CANDIDATES = 30
SAMPLE_DAYS = 90
ENTRY_COOLDOWN_HOURS = 4
SLEEP_BETWEEN_CALLS = 8
REQUEST_TIMEOUT = 40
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

def zigzag_pivots(candles, threshold_pct):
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

def label_pivots(pivots, keep=LABEL_KEEP):
    highs = [p for p in pivots if p[2] == "H"][-keep:]
    lows = [p for p in pivots if p[2] == "L"][-keep:]
    hids = set(p[0] for p in highs); lids = set(p[0] for p in lows)
    out = []
    for i, (idx, price, ptype) in enumerate(pivots):
        label = ""
        keep_it = (ptype == "H" and idx in hids) or (ptype == "L" and idx in lids)
        if keep_it:
            for j in range(i-1, -1, -1):
                if pivots[j][2] == ptype:
                    prev = pivots[j][1]
                    label = ("HH" if price > prev else "LH") if ptype == "H" else ("HL" if price > prev else "LL")
                    break
        out.append((idx, price, ptype, label))
    return out

def find_zones(pivots, ptype, max_zones=MAX_ZONES, tol=ZONE_TOL_PCT, min_t=ZONE_MIN_TOUCHES):
    prices = sorted([p[1] for p in pivots if p[2] == ptype])
    if not prices: return []
    clusters = []
    for p in prices:
        if clusters and abs(p - clusters[-1][-1]) / clusters[-1][-1] <= tol:
            clusters[-1].append(p)
        else:
            clusters.append([p])
    major = [c for c in clusters if len(c) >= min_t]
    major.sort(key=lambda c: -len(c))
    return [sum(c)/len(c) for c in major[:max_zones]]

def detect_pattern(pivots, candles):
    if len(pivots) < 3: return None
    hs = [p for p in pivots if p[2] == "H"]
    ls = [p for p in pivots if p[2] == "L"]
    if not hs or not ls: return None
    last_h = hs[-3:]; last_l = ls[-3:]
    n = len(candles)

    # Double / Triple Top
    if len(last_h) >= 2:
        h2, h3 = last_h[-2], last_h[-1]
        if abs(h3[1] - h2[1]) / h2[1] <= 0.006:
            between = [l[1] for l in ls if h2[0] < l[0] < h3[0]]
            if between:
                name = "Triple Top" if len(last_h) >= 3 and abs(last_h[-3][1] - h2[1]) / h2[1] <= 0.006 else "Double Top"
                return {"name": name, "top": (h2[1] + h3[1]) / 2, "neckline": min(between),
                        "upper": None, "lower": None, "touches": len(last_h)}

    # Double / Triple Bottom
    if len(last_l) >= 2:
        l2, l3 = last_l[-2], last_l[-1]
        if abs(l3[1] - l2[1]) / l2[1] <= 0.006:
            between = [h[1] for h in hs if l2[0] < h[0] < l3[0]]
            if between:
                name = "Triple Bottom" if len(last_l) >= 3 and abs(last_l[-3][1] - l2[1]) / l2[1] <= 0.006 else "Double Bottom"
                return {"name": name, "bottom": (l2[1] + l3[1]) / 2, "neckline": max(between),
                        "upper": None, "lower": None, "touches": len(last_l)}

    # Head & Shoulders
    if len(last_h) >= 3:
        h1, h2, h3 = last_h[-3], last_h[-2], last_h[-1]
        if h2[1] > h1[1] and h2[1] > h3[1] and abs(h1[1] - h3[1]) / h1[1] <= 0.015:
            lows_between = [l[1] for l in ls if h1[0] < l[0] < h3[0]]
            if len(lows_between) >= 2:
                neck = (max(lows_between[:len(lows_between)//2]) + min(lows_between[len(lows_between)//2:])) / 2
                return {"name": "Head and Shoulders", "neckline": neck, "head": h2[1],
                        "upper": None, "lower": None, "touches": 3}

    # Inverse Head & Shoulders
    if len(last_l) >= 3:
        l1, l2, l3 = last_l[-3], last_l[-2], last_l[-1]
        if l2[1] < l1[1] and l2[1] < l3[1] and abs(l1[1] - l3[1]) / l1[1] <= 0.015:
            highs_between = [h[1] for h in hs if l1[0] < h[0] < l3[0]]
            if len(highs_between) >= 2:
                neck = (min(highs_between[:len(highs_between)//2]) + max(highs_between[len(highs_between)//2:])) / 2
                return {"name": "Inverse Head and Shoulders", "neckline": neck, "head": l2[1],
                        "upper": None, "lower": None, "touches": 3}

    # Trendline patterns (Triangle / Channel / Wedge / Rectangle)
    recent_h = [p for p in hs if p[0] >= n - 100][-3:]
    recent_l = [p for p in ls if p[0] >= n - 100][-3:]
    if len(recent_h) >= 2 and len(recent_l) >= 2:
        hx = np.array([p[0] for p in recent_h], float); hy = np.array([p[1] for p in recent_h], float)
        lx = np.array([p[0] for p in recent_l], float); ly = np.array([p[1] for p in recent_l], float)
        try:
            sh, ih = np.polyfit(hx, hy, 1)
            sl, il = np.polyfit(lx, ly, 1)
        except Exception:
            return None
        span = max(recent_h[-1][0], recent_l[-1][0]) - min(recent_h[0][0], recent_l[0][0])
        if span < 5: return None
        avg_p = float(np.mean([p[1] for p in recent_h + recent_l]))
        ch_h = sh * span / avg_p
        ch_l = sl * span / avg_p
        flat = 0.004
        conv = abs(sh - sl) * span / avg_p
        name = None
        if abs(ch_h) <= flat and abs(ch_l) <= flat:
            name = "Rectangle"
        elif abs(ch_h) <= flat and ch_l > flat:
            name = "Ascending Triangle"
        elif abs(ch_l) <= flat and ch_h < -flat:
            name = "Descending Triangle"
        elif ch_h < -flat and ch_l > flat:
            name = "Symmetrical Triangle"
        elif ch_h > flat and ch_l > flat:
            if conv <= 0.5 * max(abs(ch_h), abs(ch_l)):
                name = "Channel Up"
            elif sl > sh:
                name = "Rising Wedge"
            else:
                name = "Channel Up"
        elif ch_h < -flat and ch_l < -flat:
            if conv <= 0.5 * max(abs(ch_h), abs(ch_l)):
                name = "Channel Down"
            elif sl < sh:
                name = "Falling Wedge"
            else:
                name = "Channel Down"
        if name:
            return {"name": name, "upper": (sh, ih), "lower": (sl, il),
                    "touches": len(recent_h) + len(recent_l), "span": span}
    return None

def pattern_direction(pat_name):
    """King GBM rule: pattern → allowed trade direction.
    Returns 'BUY', 'SELL', or None (breakout-dependent / skip)."""
    if not pat_name: return None
    name = pat_name.lower()
    # Reversals with strict direction
    if "double top" in name or "triple top" in name: return "SELL"
    if "head and shoulders" in name and "inverse" not in name: return "SELL"
    if "double bottom" in name or "triple bottom" in name: return "BUY"
    if "inverse head" in name: return "BUY"
    # Continuations / wedges with bias
    if "ascending triangle" in name: return "BUY"
    if "descending triangle" in name: return "SELL"
    if "falling wedge" in name: return "BUY"
    if "rising wedge" in name: return "SELL"
    if "channel up" in name: return "BUY"
    if "channel down" in name: return "SELL"
    # Ambiguous / breakout-dependent
    if "rectangle" in name: return None
    if "symmetrical" in name: return None
    return None

def compute_atr(candles, n=14):
    if len(candles) < n + 1: return None
    trs = []
    for k in range(1, len(candles)):
        c = candles[k]; prev = candles[k-1]["c"]
        trs.append(max(c["h"] - c["l"], abs(c["h"] - prev), abs(c["l"] - prev)))
    return sum(trs[-n:]) / n

def draw_panel(ax, candles, title, pivots, pattern, sup_zones, res_zones):
    plt.style.use("dark_background")
    n = len(candles)
    for i, c in enumerate(candles):
        color = "#26a69a" if c["c"] >= c["o"] else "#ef5350"
        ax.plot([i, i], [c["l"], c["h"]], color=color, linewidth=0.5, alpha=0.9)
        ax.plot([i, i], [min(c["o"], c["c"]), max(c["o"], c["c"])], color=color, linewidth=1.4)
    for z in res_zones:
        half = z * 0.003
        ax.axhspan(z - half, z + half, color="#ef5350", alpha=0.20)
        ax.axhline(z, color="#ef5350", linestyle="--", linewidth=1.0, alpha=0.7)
    for z in sup_zones:
        half = z * 0.003
        ax.axhspan(z - half, z + half, color="#26a69a", alpha=0.20)
        ax.axhline(z, color="#26a69a", linestyle="--", linewidth=1.0, alpha=0.7)
    if pattern:
        x_end = n + 8
        if pattern.get("upper"):
            s, i0 = pattern["upper"]
            ax.plot([0, x_end], [i0, s * x_end + i0], color="white", linewidth=1.5, alpha=0.9)
        if pattern.get("lower"):
            s, i0 = pattern["lower"]
            ax.plot([0, x_end], [i0, s * x_end + i0], color="white", linewidth=1.5, alpha=0.9)
        if pattern.get("neckline"):
            ax.axhline(pattern["neckline"], color="orange", linestyle="--", linewidth=1.4, alpha=0.9)
        if pattern.get("top"):
            ax.axhline(pattern["top"], color="red", linestyle="-", linewidth=1.4, alpha=0.9)
        if pattern.get("bottom"):
            ax.axhline(pattern["bottom"], color="green", linestyle="-", linewidth=1.4, alpha=0.9)
    for idx, price, ptype, label in pivots:
        if not label: continue
        color = "yellow" if ptype == "H" else "cyan"
        offset = price * 0.003
        if ptype == "H":
            ax.text(idx, price + offset, label, color=color, fontsize=8, ha="center", va="bottom", fontweight="bold")
        else:
            ax.text(idx, price - offset, label, color=color, fontsize=8, ha="center", va="top", fontweight="bold")
    current = candles[-1]["c"]
    ax.axhline(current, color="cyan", linestyle="-", linewidth=1.0, alpha=0.85)
    ax.text(n + 4, current, f" {current:.2f}", color="cyan", fontsize=9, va="center", ha="left", fontweight="bold")
    ax.set_title(title + (f" | Pattern: {pattern['name']}" if pattern else " | Pattern: none"),
                 fontsize=10, color="white", pad=8)
    ax.set_xlim(-2, n + 14)
    ax.set_xticks([])
    ax.grid(alpha=0.12, color="gray")
    ax.set_facecolor("#0d1117")

def analyze_panel(candles, threshold):
    pvt_raw = zigzag_pivots(candles, threshold)
    pvt = label_pivots(pvt_raw)
    pattern = detect_pattern(pvt, candles)
    sup = find_zones(pvt, "L")
    res = find_zones(pvt, "H")
    return {"pivots": pvt, "pattern": pattern, "sup_zones": sup, "res_zones": res}

def render_lineup(m4h, m1h, ts, entry):
    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    info_4h = analyze_panel(m4h, ZZ_4H)
    info_1h = analyze_panel(m1h, ZZ_1H)
    ts_str = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    draw_panel(axes[0], m4h, f"4H — {SYMBOL} — {ts_str}", info_4h["pivots"], info_4h["pattern"],
               info_4h["sup_zones"], info_4h["res_zones"])
    draw_panel(axes[1], m1h, f"1H — Setup @ {entry:.2f}", info_1h["pivots"], info_1h["pattern"],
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
        "max_tokens":500,"temperature":0.15}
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
        "generationConfig":{"temperature":0.15,"maxOutputTokens":500}}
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
    pat_1h = cand["pattern_1h"]["name"] if cand.get("pattern_1h") else "none"
    pat_4h = cand["pattern_4h"]["name"] if cand.get("pattern_4h") else "none"
    expected_dir = cand.get("expected_dir", "?")
    return f"""You are King GBM, a Gold SCALPER (15-30 pips, 2h max).

Charts:
- TOP: 4H with ZigZag major pivots, ONLY the detected pattern lines drawn (if any), 2 major SNR boxes, last 4 HH/HL/LH/LL labels. Detected 4H pattern: {pat_4h}
- BOTTOM: 1H with same. Detected 1H pattern: {pat_1h}

Setup:
- 1H trend: {cand['trend']}
- Entry: {cand['entry']:.2f}
- Touching 1H {cand['touched'][0]} @ {cand['zone']:.2f} (dist {cand['dist_pips']:.1f} pips)
- 15m rejection candle at zone
- Expected direction from pattern rule: {expected_dir}

Rules:
1. Confirm the detected 1H pattern ({pat_1h}) is valid on the chart, not random lines.
2. Confirm the pattern-direction rule: Double/Triple Top, H&S → SELL. Double/Triple Bottom, Inverse H&S → BUY.
3. Is the current price at the pattern boundary / key SNR box with rejection?
4. Is 1H structure aligned (HH/HL for BUY, LH/LL for SELL)?
5. If the pattern or direction is unclear → WAIT. Confidence 70+ for clear, 80+ for textbook.

Return ONLY JSON:
{{"decision":"BUY"|"SELL"|"WAIT","confidence":0-100,"pattern":"double_bottom"|"double_top"|"h_and_s"|"ih_and_s"|"trendline"|"rbs"|"sbr"|"triangle"|"wedge"|"flag"|"rectangle"|"channel"|"none","trigger_quality":"clean"|"weak"|"none","reason":"short"}}
"""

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

def compute_exits(decision, entry, rej_candle, sup_zones, res_zones, equity, mode):
    if decision == "BUY":
        sl_dist = entry - (rej_candle["l"] - 5 * PIP_VALUE)
    else:
        sl_dist = (rej_candle["h"] + 5 * PIP_VALUE) - entry
    sl_dist = max(sl_dist, MIN_SL_PIPS * PIP_VALUE)
    sl_dist = min(sl_dist, MAX_SL_PIPS * PIP_VALUE)
    max_risk = MAX_RISK_LOW if mode == "low" else MAX_RISK_HIGH
    oz_opts = ([LOW_LOTS * CONTRACT_SIZE, LOW_LOTS_FB * CONTRACT_SIZE] if mode == "low" else [HIGH_L1 * CONTRACT_SIZE])
    oz_chosen = None
    for oz in oz_opts:
        total_risk = (sl_dist + SPREAD_PER_OZ) * oz  # FIXED: include spread
        if total_risk <= equity * max_risk:
            oz_chosen = oz; break
    if oz_chosen is None: return None
    if decision == "BUY":
        above = [z for z in res_zones if z > entry + 3 * PIP_VALUE]
        tp_dist = (min(above) - entry) if above else 2.0 * sl_dist
    else:
        below = [z for z in sup_zones if z < entry - 3 * PIP_VALUE]
        tp_dist = (entry - max(below)) if below else 2.0 * sl_dist
    rr = tp_dist / sl_dist
    if rr < MIN_RR: tp_dist = 2.0 * sl_dist
    elif rr > MAX_RR: tp_dist = MAX_RR * sl_dist
    rr_final = tp_dist / sl_dist
    sl = entry - sl_dist if decision == "BUY" else entry + sl_dist
    tp = entry + tp_dist if decision == "BUY" else entry - tp_dist
    return {"sl": sl, "tp": tp, "sl_pips": sl_dist / PIP_VALUE,
            "tp_pips": tp_dist / PIP_VALUE, "rr": rr_final, "oz": oz_chosen}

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

def main():
    global WORKING_PROVIDER, WORKING_MODEL
    if not GROQ_API_KEY and not GEMINI_API_KEY:
        print("ERROR: missing AI keys"); return
    probe_providers()
    if not WORKING_PROVIDER:
        print("ERROR: no working AI model"); return
    print(f"King GBM v9 | Pattern-direction enforced | 90d sample | min SL 15p | ${STARTING_CAPITAL} | Bitget 2000x")
    h4 = fetch_tradfi(SYMBOL, "4h", 1200); h1 = fetch_tradfi(SYMBOL, "1h", 5000)
    m15 = fetch_tradfi(SYMBOL, "15m", 12000); m5 = fetch_tradfi(SYMBOL, "5m", 30000)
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
        info_1h = analyze_panel(h1_prior, ZZ_1H)
        pattern_1h = info_1h["pattern"]
        if pattern_1h is None: continue
        expected_dir = pattern_direction(pattern_1h["name"])
        if expected_dir is None: continue  # ambiguous patterns skipped
        # Enforce trend alignment with pattern direction
        if expected_dir == "BUY" and trend != "up": continue
        if expected_dir == "SELL" and trend != "down": continue
        sup_zones = info_1h["sup_zones"]; res_zones = info_1h["res_zones"]
        hour_m5 = [c for c in m5 if c["t"] >= hour_ts and c["t"] < hour_ts + 3600]
        if not hour_m5: continue
        found = None
        if expected_dir == "BUY":
            for c5 in hour_m5:
                for z in sup_zones:
                    if abs(c5["c"] - z) / PIP_VALUE <= MAX_ZONE_DIST_PIPS and c5["l"] <= z * 1.003:
                        found = {"ts": c5["t"], "entry": c5["c"], "zone": z, "touched": ("support", z),
                                 "trend": trend, "sup_zones": sup_zones, "res_zones": res_zones,
                                 "dist_pips": abs(c5["c"] - z) / PIP_VALUE, "pattern_1h": pattern_1h,
                                 "expected_dir": expected_dir}
                        break
                if found: break
        else:
            for c5 in hour_m5:
                for z in res_zones:
                    if abs(c5["c"] - z) / PIP_VALUE <= MAX_ZONE_DIST_PIPS and c5["h"] >= z * 0.997:
                        found = {"ts": c5["t"], "entry": c5["c"], "zone": z, "touched": ("resistance", z),
                                 "trend": trend, "sup_zones": sup_zones, "res_zones": res_zones,
                                 "dist_pips": abs(c5["c"] - z) / PIP_VALUE, "pattern_1h": pattern_1h,
                                 "expected_dir": expected_dir}
                        break
                if found: break
        if not found or is_news_window(found["ts"]): continue
        m15_prior = [c for c in m15 if c["t"] <= found["ts"]]
        if len(m15_prior) < 20: continue
        rej = check_15m_rejection(m15_prior, found["zone"], expected_dir)
        if not rej: continue
        found["rej_candle"] = rej
        found["m15_window"] = m15_prior[-120:]
        found["m1h_window"] = h1[i-100:i]
        m4h_prior = [c for c in h4 if c["t"] <= found["ts"]][-100:]
        found["m4h_window"] = m4h_prior
        found["pattern_4h"] = analyze_panel(m4h_prior, ZZ_4H)["pattern"]
        found["atr"] = compute_atr(m15_prior[-20:])
        candidates.append(found); last_cand_ts = found["ts"]
        print(f"Candidate {len(candidates)}: {datetime.fromtimestamp(found['ts'], tz=timezone.utc).strftime('%Y-%m-%d %H:%M')} {found['trend']} {found['touched'][0]}@{found['zone']:.2f} pattern1H={pattern_1h['name']} → {expected_dir}")
    print(f"\nFound {len(candidates)} candidates. Running AI + dynamic simulation...\n")
    equity = STARTING_CAPITAL; peak = equity; max_dd = 0.0; trade_log = []; ai_errors = 0
    for idx, cand in enumerate(candidates):
        print(f"[{idx+1}/{len(candidates)}] eq=${equity:.2f} {cand['trend']} {cand['touched'][0]}@{cand['zone']:.2f} pattern={cand['pattern_1h']['name']} → {cand['expected_dir']}")
        lineup_png, _, _ = render_lineup(cand["m4h_window"], cand["m1h_window"], cand["ts"], cand["entry"])
        lineup_path = os.path.join(ARTIFACT_DIR, f"lineup_{idx+1:02d}.png")
        with open(lineup_path, "wb") as f: f.write(lineup_png)
        text = ask_vision(build_prompt(cand), lineup_png)
        parsed = parse_ai_json(text)
        if not parsed:
            print("  AI error"); tg_photo(f"#{idx+1} AI error pattern={cand['pattern_1h']['name']}", lineup_path)
            ai_errors += 1; time.sleep(SLEEP_BETWEEN_CALLS); continue
        decision = (parsed.get("decision") or "WAIT").upper()
        conf = parsed.get("confidence", 0)
        pattern = parsed.get("pattern", "none")
        trigger = parsed.get("trigger_quality", "none")
        print(f"  AI: {decision} conf={conf} pattern={pattern} trigger={trigger}")
        tg_photo(f"#{idx+1} *{decision}* conf={conf}\nPattern1H={cand['pattern_1h']['name']} → expected {cand['expected_dir']}\nTouch @ {cand['entry']:.2f} | eq ${equity:.2f}", lineup_path)
        valid = decision in ("BUY","SELL") and conf >= MIN_CONFIDENCE
        if valid:
            if decision != cand["expected_dir"]: valid = False  # FIXED: enforce pattern direction
        if valid:
            if trigger not in ("clean","weak"): valid = False
        if not valid:
            time.sleep(SLEEP_BETWEEN_CALLS); continue
        mode = "low" if equity < SWITCH_CAPITAL else "high"
        exits = compute_exits(decision, cand["entry"], cand["rej_candle"], cand["sup_zones"], cand["res_zones"], equity, mode)
        if exits is None:
            print(f"  skipped: no viable exit for eq ${equity:.2f}")
            time.sleep(SLEEP_BETWEEN_CALLS); continue
        sig = {"ts": cand["ts"], "decision": decision, "entry": cand["entry"], "sl": exits["sl"], "tp": exits["tp"]}
        result = simulate_trade(sig, m5_list, exits["oz"], mode)
        pnl = result["pnl"]; equity += pnl
        if equity > peak: peak = equity
        dd = (peak - equity) / peak * 100 if peak > 0 else 0
        if dd > max_dd: max_dd = dd
        outcome_str = "|".join(f"L{o['level']}:{o['outcome']}" for o in result["outcomes"]) or "NONE"
        trade_log.append({"idx": idx+1, "mode": mode, "outcome": outcome_str, "pnl": pnl, "equity": equity,
                          "sl_pips": exits["sl_pips"], "tp_pips": exits["tp_pips"], "rr": exits["rr"], "oz": exits["oz"],
                          "pattern": cand["pattern_1h"]["name"]})
        chart_path = os.path.join(ARTIFACT_DIR, f"trade_{idx+1:02d}_{decision}.png")
        render_trade_chart(cand["m15_window"],
                           {"decision": decision, "entry": cand["entry"], "sl": exits["sl"], "tp": exits["tp"],
                            "sl_pips": exits["sl_pips"], "tp_pips": exits["tp_pips"], "rr": exits["rr"]}, chart_path)
        tg_photo(f"📊 *{SYMBOL} {decision}* {cand['pattern_1h']['name']} conf={conf}\nEntry {cand['entry']:.2f} | SL {exits['sl']:.2f} ({exits['sl_pips']:.0f}p) | TP {exits['tp']:.2f} ({exits['tp_pips']:.0f}p) | RR {exits['rr']:.2f}\nSize {exits['oz']:.0f} oz | {outcome_str} | PnL ${pnl:+.2f} | Eq ${equity:.2f}", chart_path)
        time.sleep(SLEEP_BETWEEN_CALLS)
    print("\n=== DYNAMIC MODE TRADE LOG ===")
    print(f"{'#':>3} {'Mode':>4} {'Pattern':<24} {'Outcome':<20} {'SLp':>4} {'TPp':>4} {'RR':>5} {'Oz':>3} {'PnL':>8} {'Eq':>8}")
    for t in trade_log:
        print(f"{t['idx']:>3} {t['mode']:>4} {t['pattern']:<24} {t['outcome']:<20} {t['sl_pips']:>4.0f} {t['tp_pips']:>4.0f} {t['rr']:>5.2f} {t['oz']:>3.0f} ${t['pnl']:>+7.2f} ${t['equity']:>7.2f}")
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
