import os, json, time, base64, io, re
import requests
import pandas as pd
import mplfinance as mpf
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
OZ = LOT_SIZE * CONTRACT_SIZE   # 1 oz min
SPREAD_PER_OZ = 0.27            # 27 points
LEVERAGE = 2000.0
STOP_OUT_LEVEL = 0.50
MIN_EQUITY = 2.0

# ===== KING CLASS EXITS =====
SMA_LEN_1H = 20
SNR_LOOKBACK = 100
SNR_SWING_WIN = 3
SNR_CLUSTER_TOL = 0.005
SNR_MIN_TOUCHES = 2
TOUCH_TOL_UP = 0.003
TOUCH_TOL_DOWN = 0.008

PIP_VALUE = 0.10                # 1 pip = $0.10 price move
SL_BUFFER_PCT = 0.0005          # 0.05% buffer beyond zone (~$2 at $4000 = 20p)
MIN_SL_PIPS = 10                # floor $1.00
MAX_SL_PIPS = 60                # cap $6.00
BE_TRIGGER_PIPS = 10            # +10 pips -> move to breakeven
MIN_RR = 1.2                    # structural TP must be >= 1.2R else fallback
FALLBACK_TP_PIPS = 30
MAX_TP_PIPS = 100
MAX_HOLD_MINUTES = 120          # 2h scalper time stop
MIN_CONFIDENCE = 70
MAX_ZONE_DIST_PIPS = 12

STRONG_PATTERNS = {"double_bottom","double_top","h_and_s","ih_and_s","trendline","rbs","sbr","triangle","wedge","flag"}

MAX_CANDIDATES = 40
SAMPLE_DAYS = 90
ENTRY_COOLDOWN_HOURS = 4
SLEEP_BETWEEN_CALLS = 20
REQUEST_TIMEOUT = 45
MAX_RETRIES_PER_PROVIDER = 2
RETRY_SLEEP = 20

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

def detect_zones(candles, side):
    key = "l" if side == "low" else "h"
    vals = [c[key] for c in candles]
    w = SNR_SWING_WIN
    swings = []
    for i in range(w, len(vals) - w):
        win = vals[i-w:i+w+1]
        if side == "low" and vals[i] == min(win): swings.append(vals[i])
        elif side == "high" and vals[i] == max(win): swings.append(vals[i])
    if not swings: return []
    swings.sort()
    clusters = []
    for s in swings:
        if clusters and abs(s - clusters[-1][-1]) / clusters[-1][-1] <= SNR_CLUSTER_TOL:
            clusters[-1].append(s)
        else:
            clusters.append([s])
    return [sum(c)/len(c) for c in clusters if len(c) >= SNR_MIN_TOUCHES]

def compute_atr(candles, n=14):
    if len(candles) < n + 1: return None
    trs = []
    for k in range(1, len(candles)):
        c = candles[k]
        prev = candles[k-1]["c"]
        trs.append(max(c["h"]-c["l"], abs(c["h"]-prev), abs(c["l"]-prev)))
    return sum(trs[-n:]) / n

def render_multiframe(m4h, m1h, m15, supports, resistances, entry, ts):
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    panels = [(m4h, "4H Context (pullback OK)", False),
              (m1h, "1H Zones (decides direction)", True),
              (m15, "15m Entry Trigger", True)]
    for ax, (data, title, show_zones) in zip(axes, panels):
        if not data or len(data) < 5: continue
        d = data[-60:]
        for i, c in enumerate(d):
            color = "green" if c["c"] >= c["o"] else "red"
            ax.plot([i, i], [c["l"], c["h"]], color=color, linewidth=0.6)
            ax.plot([i-0.3, i+0.3], [c["c"], c["c"]], color=color, linewidth=1.2)
        if show_zones and title.startswith("1H"):
            for s in supports[-3:]:
                ax.axhline(s, color="green", linestyle=":", linewidth=1, alpha=0.7)
            for r in resistances[-3:]:
                ax.axhline(r, color="red", linestyle=":", linewidth=1, alpha=0.7)
        if title.startswith("15m"):
            ax.axhline(entry, color="blue", linewidth=1.5, linestyle="-")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([])
        ax.grid(alpha=0.15)
    fig.suptitle(f"{SYMBOL} @ {datetime.fromtimestamp(ts, tz=timezone.utc).strftime('%Y-%m-%d %H:%M UTC')} | 1H touch @ {entry:.2f}", fontsize=11)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=75, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()

def render_trade_chart(m15_window, trade, out_path):
    df = pd.DataFrame(m15_window[-120:]).copy()
    df["t"] = pd.to_datetime(df["t"], unit="s", utc=True)
    df = df.set_index("t").rename(columns={"o":"Open","h":"High","l":"Low","c":"Close"})
    fig, axes = mpf.plot(df[["Open","High","Low","Close"]], type="candle", style="yahoo",
                         returnfig=True, figsize=(10, 5),
                         title=f"{SYMBOL} {trade['decision']} | Entry {trade['entry']:.2f} | SL {trade['sl']:.2f} | TP {trade['tp']:.2f}")
    ax = axes[0]
    ax.axhline(trade["entry"], color="blue", linestyle="-", linewidth=1.5, label=f"Entry {trade['entry']:.2f}")
    ax.axhline(trade["sl"], color="red", linestyle="--", linewidth=1.5, label=f"SL {trade['sl']:.2f}")
    ax.axhline(trade["tp"], color="green", linestyle="--", linewidth=1.5, label=f"TP {trade['tp']:.2f}")
    if trade.get("be_price"):
        ax.axhline(trade["be_price"], color="orange", linestyle=":", linewidth=1.2, label=f"BE {trade['be_price']:.2f}")
    ax.legend(loc="upper left", fontsize=8)
    fig.savefig(out_path, format="png", dpi=90, bbox_inches="tight")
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
        "max_tokens":600,"temperature":0.15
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
    ]}],"generationConfig":{"temperature":0.15,"maxOutputTokens":600}}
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
        # crude repair for truncated JSON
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
    return f"""You are King GBM, a Gold scalper. You read 3-panel charts like a human.

LEFT=4H context (pullbacks allowed), MIDDLE=1H SNR zones (green=supp), RIGHT=15m entry with blue line current price touching 1H {cand['touched'][0]} @ {cand['zone']:.2f}.

Facts:
- 1H trend (SMA20): {cand['trend']}
- 15m close: {cand['entry']:.2f}
- Distance to zone: {cand['dist_pips']:.1f} pips
- 15m ATR(14): {cand['atr']:.2f}

Rules:
- Direction: BUY only if 1H trend UP and support zone. SELL only if 1H trend DOWN and resistance zone.
- 4H is context only. Opposite 4H = pullback, allowed.
- Zone strong if 2+ wicks rejecting. RBS/SBR flip adds strength.
- 15m trigger must be a rejection wick or engulfing at zone, not passing through.
- Chart patterns: double bottom/top, H&S, inverse H&S, wedge, flag, pennant, triangle, trendline bounce.
- Confidence 70-79 weak/acceptable, 80+ clean textbook.

Return ONLY JSON:
{{"decision":"BUY"|"SELL"|"WAIT","confidence":0-100,"pattern":"double_bottom"|"double_top"|"h_and_s"|"ih_and_s"|"trendline"|"rbs"|"sbr"|"triangle"|"wedge"|"flag"|"none","trigger_quality":"clean"|"weak"|"none","reason":"short"}}
"""

def compute_exits(decision, entry, zone, supports, resistances):
    """King class exits: structural SL below/above 1H zone; TP next 1H opposite zone."""
    if decision == "BUY":
        raw_sl = zone - abs(zone) * SL_BUFFER_PCT
        sl_dist = entry - raw_sl
        sl_dist = max(sl_dist, MIN_SL_PIPS * PIP_VALUE)
        sl_dist = min(sl_dist, MAX_SL_PIPS * PIP_VALUE)
        sl = entry - sl_dist
        risk = sl_dist
        # nearest resistance above entry
        above = [r for r in resistances if r > entry + 5 * PIP_VALUE]
        if above:
            res = min(above)
            tp_dist = res - entry
            if tp_dist > MAX_TP_PIPS * PIP_VALUE:
                tp_dist = MAX_TP_PIPS * PIP_VALUE
            if tp_dist / risk >= MIN_RR:
                tp = entry + tp_dist
            else:
                tp_dist = max(2 * risk, FALLBACK_TP_PIPS * PIP_VALUE)
                tp_dist = min(tp_dist, MAX_TP_PIPS * PIP_VALUE)
                tp = entry + tp_dist
        else:
            tp_dist = max(2 * risk, FALLBACK_TP_PIPS * PIP_VALUE)
            tp_dist = min(tp_dist, MAX_TP_PIPS * PIP_VALUE)
            tp = entry + tp_dist
        be_price = entry + SPREAD_PER_OZ  # net zero after spread
        return sl, tp, sl_dist / PIP_VALUE, tp_dist / PIP_VALUE, be_price
    else:
        raw_sl = zone + abs(zone) * SL_BUFFER_PCT
        sl_dist = raw_sl - entry
        sl_dist = max(sl_dist, MIN_SL_PIPS * PIP_VALUE)
        sl_dist = min(sl_dist, MAX_SL_PIPS * PIP_VALUE)
        sl = entry + sl_dist
        risk = sl_dist
        below = [s for s in supports if s < entry - 5 * PIP_VALUE]
        if below:
            sup = max(below)
            tp_dist = entry - sup
            if tp_dist > MAX_TP_PIPS * PIP_VALUE:
                tp_dist = MAX_TP_PIPS * PIP_VALUE
            if tp_dist / risk >= MIN_RR:
                tp = entry - tp_dist
            else:
                tp_dist = max(2 * risk, FALLBACK_TP_PIPS * PIP_VALUE)
                tp_dist = min(tp_dist, MAX_TP_PIPS * PIP_VALUE)
                tp = entry - tp_dist
        else:
            tp_dist = max(2 * risk, FALLBACK_TP_PIPS * PIP_VALUE)
            tp_dist = min(tp_dist, MAX_TP_PIPS * PIP_VALUE)
            tp = entry - tp_dist
        be_price = entry - SPREAD_PER_OZ
        return sl, tp, sl_dist / PIP_VALUE, tp_dist / PIP_VALUE, be_price

def simulate_bitget(trade_signals, m5_list, cap):
    equity = cap
    peak = equity
    max_dd = 0.0
    taken = []
    for sig in trade_signals:
        if equity < MIN_EQUITY:
            taken.append({"outcome": "SKIP_LOW_EQUITY"}); continue
        entry = sig["entry"]; decision = sig["decision"]
        sl = sig["sl"]; tp = sig["tp"]; be_price = sig["be_price"]

        margin = (entry * OZ) / LEVERAGE
        if margin * 1.05 > equity:
            taken.append({"outcome": "SKIP_MARGIN"}); continue

        max_loss_before_so = equity - margin * STOP_OUT_LEVEL
        so_price = entry - max_loss_before_so / OZ if decision == "BUY" else entry + max_loss_before_so / OZ

        start_ts = sig["ts"] + 300
        end_ts = sig["ts"] + MAX_HOLD_MINUTES * 60

        outcome = None
        exit_price = entry
        be_active = False
        cur_sl = sl

        for mts, mo, mh, ml, mc in m5_list:
            if mts < start_ts: continue
            if mts > end_ts: break

            if decision == "BUY":
                # Effective stop: higher of cur_sl and so_price (closer to entry)
                eff_stop = max(cur_sl, so_price)
                if ml <= eff_stop:
                    exit_price = eff_stop
                    outcome = "SL" if abs(eff_stop - cur_sl) < 1e-9 else "STOP_OUT"
                    # spread cost still applies
                    break
                # BE trigger check if not active
                if not be_active and mh >= entry + BE_TRIGGER_PIPS * PIP_VALUE:
                    be_active = True
                    cur_sl = be_price
                    # conservative: if same candle low hits BE price
                    if ml <= be_price:
                        exit_price = be_price
                        outcome = "BE"
                        break
                # TP check
                if mh >= tp:
                    exit_price = tp
                    outcome = "TP"
                    break
            else:  # SELL
                eff_stop = min(cur_sl, so_price)
                if mh >= eff_stop:
                    exit_price = eff_stop
                    outcome = "SL" if abs(eff_stop - cur_sl) < 1e-9 else "STOP_OUT"
                    break
                if not be_active and ml <= entry - BE_TRIGGER_PIPS * PIP_VALUE:
                    be_active = True
                    cur_sl = be_price
                    if mh >= be_price:
                        exit_price = be_price
                        outcome = "BE"
                        break
                if ml <= tp:
                    exit_price = tp
                    outcome = "TP"
                    break

        if outcome is None:
            outcome = "TIME_STOP"
            exit_price = mc

        # P/L includes spread
        if decision == "BUY":
            pnl = (exit_price - entry) * OZ - SPREAD_PER_OZ * OZ
        else:
            pnl = (entry - exit_price) * OZ - SPREAD_PER_OZ * OZ

        equity += pnl
        taken.append({"outcome": outcome, "pnl": pnl, "equity_after": equity, "be": be_active})
        if equity > peak: peak = equity
        dd = (peak - equity) / peak * 100 if peak > 0 else 0
        if dd > max_dd: max_dd = dd

    return {"final": equity, "return_pct": (equity - cap)/cap*100 if cap>0 else 0, "max_dd": max_dd, "trades": taken}

def main():
    global WORKING_PROVIDER, WORKING_MODEL
    if not GROQ_API_KEY and not GEMINI_API_KEY:
        print("ERROR: missing AI keys"); return
    probe_providers()
    if not WORKING_PROVIDER:
        print("ERROR: no working AI model"); return

    print(f"King Class Exits v3 (Structural SL/TP + BE +10p) | ${STARTING_CAPITAL} | Bitget 2000x | Spread ${SPREAD_PER_OZ}/oz")
    h4 = fetch_tradfi(SYMBOL, "4h", 1500)
    h1 = fetch_tradfi(SYMBOL, "1h", 6000)
    m15 = fetch_tradfi(SYMBOL, "15m", 24000)
    m5 = fetch_tradfi(SYMBOL, "5m", 72000)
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
        supports = detect_zones(h1_closed, "low")
        resistances = detect_zones(h1_closed, "high")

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
        found["m1h_window"] = h1[i-60:i]
        found["m4h_window"] = [c for c in h4 if c["t"] <= found["ts"]][-60:]

        candidates.append(found)
        last_cand_ts = found["ts"]
        print(f"Candidate {len(candidates)}: {datetime.fromtimestamp(found['ts'], tz=timezone.utc).strftime('%Y-%m-%d %H:%M')} {found['trend']} {found['touched'][0]}@{found['zone']:.2f} entry={found['entry']:.2f} dist={found['dist_pips']:.1f}p ATR={atr:.2f}")

    print(f"\nFound {len(candidates)} candidates. Running Vision AI...\n")

    trade_signals = []
    ai_errors = 0

    for idx, cand in enumerate(candidates):
        print(f"[{idx+1}/{len(candidates)}] {datetime.fromtimestamp(cand['ts'], tz=timezone.utc).strftime('%Y-%m-%d %H:%M')} {cand['trend']} {cand['touched'][0]}@{cand['zone']:.2f} entry={cand['entry']:.2f} dist={cand['dist_pips']:.1f}p")
        img_bytes = render_multiframe(cand["m4h_window"], cand["m1h_window"], cand["m15_window"],
                                      cand["supports"], cand["resistances"], cand["entry"], cand["ts"])
        text = ask_vision(build_prompt(cand), img_bytes)
        parsed = parse_ai_json(text)
        if not parsed:
            print(f"  invalid JSON: {(text or '')[:80]}"); ai_errors += 1; time.sleep(SLEEP_BETWEEN_CALLS); continue

        decision = (parsed.get("decision") or "WAIT").upper()
        conf = parsed.get("confidence", 0)
        pattern = parsed.get("pattern", "none")
        trigger = parsed.get("trigger_quality", "none")
        reason = parsed.get("reason", "")
        print(f"  AI: {decision} conf={conf} pattern={pattern} trigger={trigger} | {reason[:80]}")

        valid = decision in ("BUY","SELL") and conf >= MIN_CONFIDENCE
        if valid:
            if decision == "BUY" and cand["trend"] != "up": valid = False
            if decision == "SELL" and cand["trend"] != "down": valid = False
        if valid:
            if not (trigger == "clean" or (trigger == "weak" and pattern in STRONG_PATTERNS)):
                valid = False
                print(f"  skipped: trigger={trigger} pattern={pattern}")
        if not valid:
            time.sleep(SLEEP_BETWEEN_CALLS); continue

        entry = cand["entry"]
        zone = cand["zone"]
        sl, tp, sl_pips, tp_pips, be_price = compute_exits(decision, entry, zone, cand["supports"], cand["resistances"])
        rr = tp_pips / sl_pips if sl_pips > 0 else 0

        trade_signals.append({"idx": idx+1, "ts": cand["ts"], "decision": decision,
                              "entry": entry, "sl": sl, "tp": tp, "be_price": be_price,
                              "pattern": pattern, "conf": conf, "reason": reason,
                              "sl_pips": sl_pips, "tp_pips": tp_pips, "rr": rr})

        chart_path = os.path.join(ARTIFACT_DIR, f"trade_{idx+1:02d}_{decision}.png")
        render_trade_chart(cand["m15_window"],
                           {"decision": decision, "entry": entry, "sl": sl, "tp": tp, "be_price": be_price},
                           chart_path)
        tg_photo(f"📊 *{SYMBOL} {decision}* {pattern} conf={conf}\nEntry {entry:.2f} | SL {sl:.2f} ({sl_pips:.0f}p) | TP {tp:.2f} ({tp_pips:.0f}p)\nBE after +10p @ {be_price:.2f} | RR {rr:.2f}", chart_path)
        time.sleep(SLEEP_BETWEEN_CALLS)

    print(f"\n=== AI DONE: {len(trade_signals)} valid signals, {ai_errors} errors ===")
    if trade_signals:
        avg_sl = sum(t["sl_pips"] for t in trade_signals)/len(trade_signals)
        avg_tp = sum(t["tp_pips"] for t in trade_signals)/len(trade_signals)
        avg_rr = sum(t["rr"] for t in trade_signals)/len(trade_signals)
        print(f"Avg SL: {avg_sl:.0f}p (${avg_sl*PIP_VALUE:.2f}) | Avg TP: {avg_tp:.0f}p (${avg_tp*PIP_VALUE:.2f}) | Avg RR: {avg_rr:.2f}")

    print("=== BITGET 2000x SCALING (STRUCTURAL SL/TP + BE) ===")
    print(f"{'Cap':>7} {'Taken':>6} {'TP':>3} {'SL':>3} {'SO':>3} {'BE':>3} {'TO':>3} {'Skip':>6} {'Final':>9} {'Return%':>9} {'MaxDD%':>7}")
    for cap in [10, 20, 50, 100, 500, 1000]:
        res = simulate_bitget(trade_signals, m5_list, cap)
        tp = sum(1 for t in res["trades"] if t.get("outcome")=="TP")
        sl = sum(1 for t in res["trades"] if t.get("outcome")=="SL")
        so = sum(1 for t in res["trades"] if t.get("outcome")=="STOP_OUT")
        be = sum(1 for t in res["trades"] if t.get("outcome")=="BE")
        to = sum(1 for t in res["trades"] if t.get("outcome")=="TIME_STOP")
        sk = sum(1 for t in res["trades"] if t.get("outcome") in ("SKIP_MARGIN","SKIP_LOW_EQUITY"))
        taken = tp+sl+so+be+to
        print(f"${cap:>6} {taken:>6} {tp:>3} {sl:>3} {so:>3} {be:>3} {to:>3} {sk:>6} ${res['final']:>8.2f} {res['return_pct']:>+8.1f}% {res['max_dd']:>6.1f}%")

    res10 = simulate_bitget(trade_signals, m5_list, 10.0)
    print(f"\n=== $10 BITGET RESULT: ${res10['final']:.2f} ({res10['return_pct']:+.1f}%) ===")
    for i, t in enumerate(res10["trades"], 1):
        print(f"  #{i}: {t.get('outcome')} pnl=${t.get('pnl',0):+.2f} eq=${t.get('equity_after',0):.2f} be={t.get('be')}")

if __name__ == "__main__":
    main()
