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

# Provider keys (both can be used with automatic fallback)
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL_SECRET = os.environ.get("GROQ_MODEL", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
TG_TOKEN = os.environ.get("TG_TOKEN", "")
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "")

STARTING_CAPITAL = float(os.environ.get("STARTING_CAPITAL", "10.0"))

# Gate.io XAUUSD CFD specs (from your screenshots)
CONTRACT_SIZE = 100.0
LOT_SIZE = 0.01
OZ = LOT_SIZE * CONTRACT_SIZE          # 1 oz minimum
SPREAD_PER_OZ = 0.10
LEVERAGE = float(os.environ.get("LEVERAGE", "500.0"))
STOP_OUT_LEVEL = 0.50

# King strategy parameters
SMA_LEN_1H = 20
SNR_LOOKBACK = 100
SNR_SWING_WIN = 3
SNR_CLUSTER_TOL = 0.005
SNR_MIN_TOUCHES = 2
TOUCH_TOL_UP = 0.003
TOUCH_TOL_DOWN = 0.008

ATR_LEN = 14
MIN_SL_ATR = 0.8
MAX_SL_ATR = 2.5
MIN_TP_ATR = 1.5
MAX_TP_ATR = 5.0
MIN_CONFIDENCE = 65

# FIXED: 15 candidates + 20s sleep avoids Groq/Gemini free-tier 429
MAX_CANDIDATES = 15
SAMPLE_DAYS = 30
ENTRY_COOLDOWN_HOURS = 4
MAX_HOLD_HOURS = 48
SLEEP_BETWEEN_CALLS = 20
REQUEST_TIMEOUT = 30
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
                      json={"chat_id": TG_CHAT_ID, "text": msg, "parse_mode": "Markdown"},
                      timeout=10)
    except Exception as e:
        print(f"tg error: {e}")

def tg_photo(caption, photo_path):
    if not TG_TOKEN or not TG_CHAT_ID: return
    try:
        with open(photo_path, "rb") as f:
            requests.post(f"https://api.telegram.org/bot{TG_TOKEN}/sendPhoto",
                          data={"chat_id": TG_CHAT_ID, "caption": caption, "parse_mode": "Markdown"},
                          files={"photo": f}, timeout=30)
    except Exception as e:
        print(f"tg photo error: {e}")

def fetch_tradfi(symbol, kline_type, limit=1000):
    out = []
    end_time = int(time.time())
    while len(out) < limit:
        req_limit = min(500, limit - len(out))
        r = requests.get(f"{REST}/tradfi/symbols/{symbol}/klines",
                         params={"kline_type": kline_type, "limit": req_limit, "end_time": end_time},
                         timeout=20)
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

def compute_atr(h1_window, n=ATR_LEN):
    if len(h1_window) < n: return None
    trs = []
    for k in range(-n, 0):
        c = h1_window[k]
        prev_c = h1_window[k-1]["c"] if k-1 >= -len(h1_window) else c["o"]
        tr = max(c["h"] - c["l"], abs(c["h"] - prev_c), abs(c["l"] - prev_c))
        trs.append(tr)
    return sum(trs) / len(trs)

def render_chart(h1_window, supports, resistances, current_close):
    df = pd.DataFrame(h1_window[-80:]).copy()
    df["t"] = pd.to_datetime(df["t"], unit="s", utc=True)
    df = df.set_index("t").rename(columns={"o":"Open","h":"High","l":"Low","c":"Close"})
    buf = io.BytesIO()
    fig, axes = mpf.plot(df[["Open","High","Low","Close"]], type="candle", style="yahoo",
                         returnfig=True, figsize=(10, 5),
                         title=f"{SYMBOL} 1H at {datetime.fromtimestamp(h1_window[-1]['t'], tz=timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    ax = axes[0]
    for s in supports[-3:]:
        ax.axhline(s, color="green", linestyle=":", linewidth=1.2, alpha=0.8)
    for r in resistances[-3:]:
        ax.axhline(r, color="red", linestyle=":", linewidth=1.2, alpha=0.8)
    ax.axhline(current_close, color="blue", linestyle="-", linewidth=0.8, alpha=0.6)
    fig.savefig(buf, format="png", dpi=80, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()

def render_trade_chart(h1_window, supports, resistances, trade, out_path):
    df = pd.DataFrame(h1_window[-80:]).copy()
    df["t"] = pd.to_datetime(df["t"], unit="s", utc=True)
    df = df.set_index("t").rename(columns={"o":"Open","h":"High","l":"Low","c":"Close"})
    fig, axes = mpf.plot(df[["Open","High","Low","Close"]], type="candle", style="yahoo",
                         returnfig=True, figsize=(10, 5),
                         title=f"{SYMBOL} {trade['decision']} | Entry {trade['entry']:.2f}")
    ax = axes[0]
    for s in supports[-2:]:
        ax.axhline(s, color="green", linestyle=":", linewidth=1.0, alpha=0.7)
    for r in resistances[-2:]:
        ax.axhline(r, color="red", linestyle=":", linewidth=1.0, alpha=0.7)
    ax.axhline(trade["entry"], color="blue", linestyle="-", linewidth=1.5, label=f"Entry {trade['entry']:.2f}")
    ax.axhline(trade["sl"], color="red", linestyle="--", linewidth=1.5, label=f"SL {trade['sl']:.2f}")
    ax.axhline(trade["tp"], color="green", linestyle="--", linewidth=1.5, label=f"TP {trade['tp']:.2f}")
    ax.legend(loc="upper left", fontsize=8)
    fig.savefig(out_path, format="png", dpi=90, bbox_inches="tight")
    plt.close(fig)
    return out_path

# ================= AI PROVIDERS =================
WORKING_PROVIDER = None
WORKING_MODEL = None

def probe_providers():
    global WORKING_PROVIDER, WORKING_MODEL
    # Try Groq first if key exists
    if GROQ_API_KEY:
        groq_models = []
        if GROQ_MODEL_SECRET: groq_models.append(GROQ_MODEL_SECRET)
        groq_models += ["qwen/qwen3.8-27b","qwen/qwen3.6-27b",
                        "meta-llama/llama-4-scout-17b-16e-instruct",
                        "meta-llama/llama-4-maverick-17b-128e-instruct"]
        for m in groq_models:
            try:
                r = requests.post("https://api.groq.com/openai/v1/chat/completions",
                                  headers={"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"},
                                  json={"model": m, "messages": [{"role":"user","content":"Reply OK"}], "max_tokens": 5},
                                  timeout=REQUEST_TIMEOUT)
                if r.status_code == 200:
                    print(f"✅ Groq OK: {m}")
                    WORKING_PROVIDER = "groq"; WORKING_MODEL = m
                    return
                else:
                    print(f"❌ Groq probe {m}: HTTP {r.status_code}")
            except Exception as e:
                print(f"❌ Groq probe {m} err: {e}")
    # Fallback to Gemini
    if GEMINI_API_KEY:
        gem_models = ["gemini-3.5-flash-lite","gemini-3.8-flash","gemini-3.5-flash","gemini-3.6-flash"]
        for m in gem_models:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={GEMINI_API_KEY}"
            try:
                r = requests.post(url, json={"contents":[{"parts":[{"text":"Reply OK"}]}]}, timeout=REQUEST_TIMEOUT)
                if r.status_code == 200:
                    print(f"✅ Gemini OK: {m}")
                    WORKING_PROVIDER = "gemini"; WORKING_MODEL = m
                    return
                else:
                    print(f"❌ Gemini probe {m}: HTTP {r.status_code}")
            except Exception as e:
                print(f"❌ Gemini probe {m} err: {e}")

def call_groq_raw(prompt, img_bytes):
    url = "https://api.groq.com/openai/v1/chat/completions"
    payload = {
        "model": WORKING_MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64.b64encode(img_bytes).decode()}"}}
        ]}],
        "max_tokens": 400, "temperature": 0.2
    }
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    for attempt in range(MAX_RETRIES_PER_PROVIDER):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=REQUEST_TIMEOUT)
            if r.status_code == 200:
                return r.json()["choices"][0]["message"]["content"]
            if r.status_code == 429:
                print(f"  Groq 429, retry {attempt+1}/{MAX_RETRIES_PER_PROVIDER} in {RETRY_SLEEP}s...")
                time.sleep(RETRY_SLEEP); continue
            print(f"  Groq HTTP {r.status_code}: {r.text[:150]}")
            return None
        except Exception as e:
            print(f"  Groq err: {e}")
            time.sleep(RETRY_SLEEP)
    return None

def call_gemini_raw(prompt, img_bytes):
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{WORKING_MODEL}:generateContent?key={GEMINI_API_KEY}"
    payload = {
        "contents": [{"parts": [
            {"text": prompt},
            {"inline_data": {"mime_type": "image/png", "data": base64.b64encode(img_bytes).decode()}}
        ]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 400}
    }
    for attempt in range(MAX_RETRIES_PER_PROVIDER):
        try:
            r = requests.post(url, json=payload, timeout=REQUEST_TIMEOUT)
            if r.status_code == 200:
                return r.json()["candidates"][0]["content"]["parts"][0]["text"]
            if r.status_code == 429:
                print(f"  Gemini 429, retry {attempt+1}/{MAX_RETRIES_PER_PROVIDER} in {RETRY_SLEEP}s...")
                time.sleep(RETRY_SLEEP); continue
            print(f"  Gemini HTTP {r.status_code}: {r.text[:150]}")
            return None
        except Exception as e:
            print(f"  Gemini err: {e}")
            time.sleep(RETRY_SLEEP)
    return None

def ask_vision(prompt, img_bytes):
    global WORKING_PROVIDER, WORKING_MODEL
    if WORKING_PROVIDER == "groq":
        text = call_groq_raw(prompt, img_bytes)
        if text: return text
        # Fallback to Gemini if Groq fails (if key available)
        if GEMINI_API_KEY:
            print("  Falling back to Gemini...")
            for m in ["gemini-3.5-flash-lite","gemini-3.8-flash","gemini-3.5-flash"]:
                WORKING_MODEL = m
                text = call_gemini_raw(prompt, img_bytes)
                if text:
                    WORKING_PROVIDER = "gemini"
                    print(f"  Switched to Gemini model: {m}")
                    return text
        return None
    elif WORKING_PROVIDER == "gemini":
        text = call_gemini_raw(prompt, img_bytes)
        if text: return text
        if GROQ_API_KEY:
            print("  Falling back to Groq...")
            for m in [GROQ_MODEL_SECRET, "qwen/qwen3.8-27b", "meta-llama/llama-4-scout-17b-16e-instruct"]:
                if not m: continue
                WORKING_MODEL = m
                text = call_groq_raw(prompt, img_bytes)
                if text:
                    WORKING_PROVIDER = "groq"
                    print(f"  Switched to Groq model: {m}")
                    return text
        return None
    return None

def parse_ai_json(text):
    if not text: return None
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```\w*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    s = text.find("{"); e = text.rfind("}")
    if s == -1 or e == -1: return None
    try: return json.loads(text[s:e+1])
    except: return None

def build_prompt(cand):
    atr = cand.get("atr")
    atr_str = f"{atr:.2f}" if atr else "unknown"
    return f"""You are an expert King GBM trader analyzing a XAUUSD 1H chart.

Context:
- 1H close: {cand['close']:.2f}
- 1H ATR(14): {atr_str}
- Mechanics trend: {cand['trend']}
- Price touched 1H {cand['touched'][0]} at {cand['touched'][1]:.2f}
- Green dotted = support zones | Red dotted = resistance zones | Blue solid = current close

Follow King's class rules:
1. LOOK LEFT: Was this zone previously support/resistance (RBS/SBR)?
2. STRONG vs WEAK SNR: 2+ rejections = strong.
3. TREND: HH/HL = uptrend, LH/LL = downtrend.
4. PATTERNS: Double Top/Bottom, Head & Shoulders, Inverse H&S, Triangle, Wedge, Flag, Pennant, Trendline.
5. ENTRY: BUY strong Support in uptrend, SELL strong Resistance in downtrend.
6. If setup weak/unclear, return WAIT.
7. Set SL beyond structural invalidation (at least ~1× ATR away), TP at next opposing zone or at least 2R.

Return ONLY JSON, no markdown:
{{"decision":"BUY"|"SELL"|"WAIT","confidence":0-100,"sl":number|null,"tp":number|null,"pattern":"double_bottom"|"double_top"|"h_and_s"|"ih_and_s"|"trendline"|"rbs"|"sbr"|"triangle"|"wedge"|"flag"|"none","reason":"short"}}
"""

def simulate_at_capital(trade_signals, m5_list, cap, leverage=LEVERAGE, oz=OZ):
    equity = cap
    peak = equity
    max_dd = 0.0
    taken = []
    for sig in trade_signals:
        if equity <= 0.50: break
        entry = sig["entry"]; sl = sig["sl"]; tp = sig["tp"]; decision = sig["decision"]
        margin = (entry * oz) / leverage
        if margin * 1.05 > equity:
            taken.append({"outcome": "SKIP_MARGIN"})
            continue
        max_loss_before_so = equity - margin * STOP_OUT_LEVEL
        so_price = entry - max_loss_before_so / oz if decision == "BUY" else entry + max_loss_before_so / oz
        entry_end_ts = sig["ts"] + 3600
        max_ts = entry_end_ts + MAX_HOLD_HOURS * 3600
        outcome = None; exit_price = entry
        for mts, mo, mh, ml, mc in m5_list:
            if mts < entry_end_ts: continue
            if mts > max_ts: break
            if decision == "BUY":
                if ml <= so_price: outcome="STOP_OUT"; exit_price=so_price; break
                if ml <= sl: outcome="SL"; exit_price=sl; break
                if mh >= tp: outcome="TP"; exit_price=tp; break
            else:
                if mh >= so_price: outcome="STOP_OUT"; exit_price=so_price; break
                if mh >= sl: outcome="SL"; exit_price=sl; break
                if ml <= tp: outcome="TP"; exit_price=tp; break
        if outcome is None:
            outcome = "TIMEOUT"; exit_price = m5_list[-1][4]
        pnl = (exit_price - entry) * oz - SPREAD_PER_OZ * oz if decision == "BUY" else (entry - exit_price) * oz - SPREAD_PER_OZ * oz
        equity += pnl
        taken.append({"outcome": outcome, "pnl": pnl, "equity_after": equity})
        if equity > peak: peak = equity
        dd = (peak - equity) / peak * 100 if peak > 0 else 0
        if dd > max_dd: max_dd = dd
    return {"final": equity,
            "return_pct": (equity - cap) / cap * 100 if cap > 0 else 0,
            "max_dd": max_dd, "trades": taken}

def main():
    global WORKING_PROVIDER, WORKING_MODEL
    if not GROQ_API_KEY and not GEMINI_API_KEY:
        print("ERROR: both GROQ_API_KEY and GEMINI_API_KEY missing."); return

    probe_providers()
    if not WORKING_PROVIDER:
        print("ERROR: no working vision model found."); return

    print(f"Active: {WORKING_PROVIDER} / {WORKING_MODEL}")
    print(f"Symbol: {SYMBOL} | Capital: ${STARTING_CAPITAL} | Lot: {LOT_SIZE} ({OZ} oz) | Lev: {LEVERAGE}x")

    tg(f"🤖 Vision Backtest starting\n`{SYMBOL}` | Capital `${STARTING_CAPITAL}` | Candidates `{MAX_CANDIDATES}`\nProvider: `{WORKING_PROVIDER}`")

    h1 = fetch_tradfi(SYMBOL, "1h", 4000)
    m5 = fetch_tradfi(SYMBOL, "5m", 48000)
    print(f"Loaded {len(h1)} 1H | {len(m5)} 5m")
    m5_list = [(c["t"], c["o"], c["h"], c["l"], c["c"]) for c in m5]

    now_ts = h1[-1]["t"]
    start_ts = now_ts - SAMPLE_DAYS * 86400
    start_i = next((i for i, c in enumerate(h1) if c["t"] >= start_ts), 0)
    start_i = max(start_i, SNR_LOOKBACK + SMA_LEN_1H + ATR_LEN)

    candidates = []
    last_cand_ts = 0
    for i in range(start_i, len(h1)):
        if len(candidates) >= MAX_CANDIDATES: break
        if h1[i]["t"] - last_cand_ts < ENTRY_COOLDOWN_HOURS * 3600: continue
        sma20 = sum(c["c"] for c in h1[i - SMA_LEN_1H + 1:i + 1]) / SMA_LEN_1H
        up = h1[i]["c"] > sma20; down = h1[i]["c"] < sma20
        h1_window = h1[i - SNR_LOOKBACK:i]
        supports = detect_zones(h1_window, "low")
        resistances = detect_zones(h1_window, "high")
        touched = None
        if up:
            for sup in supports:
                if h1[i]["l"] <= sup * (1 + TOUCH_TOL_UP) and h1[i]["l"] >= sup * (1 - TOUCH_TOL_DOWN) and h1[i]["c"] >= sup:
                    touched = ("support", sup); break
        if not touched and down:
            for res in resistances:
                if h1[i]["h"] >= res * (1 - TOUCH_TOL_DOWN) and h1[i]["h"] <= res * (1 + TOUCH_TOL_UP) and h1[i]["c"] <= res:
                    touched = ("resistance", res); break
        if not touched: continue
        if is_news_window(h1[i]["t"]): continue
        atr = compute_atr(h1_window, ATR_LEN)
        candidates.append({"i": i, "ts": h1[i]["t"], "close": h1[i]["c"],
                           "trend": "up" if up else "down", "touched": touched,
                           "h1_window": h1[i - 80:i],
                           "supports": supports, "resistances": resistances, "atr": atr})
        last_cand_ts = h1[i]["t"]

    print(f"\nFound {len(candidates)} candidates, running Vision AI...\n")

    trade_signals = []
    ai_errors = 0

    for idx, cand in enumerate(candidates):
        print(f"[{idx+1}/{len(candidates)}] {datetime.fromtimestamp(cand['ts'], tz=timezone.utc).strftime('%Y-%m-%d %H:%M')} {cand['trend']} {cand['touched'][0]}@{cand['touched'][1]:.2f} ATR={cand['atr']:.2f}")
        try:
            img_bytes = render_chart(cand["h1_window"], cand["supports"], cand["resistances"], cand["close"])
        except Exception as e:
            print(f"  chart error: {e}"); ai_errors += 1; continue
        text = ask_vision(build_prompt(cand), img_bytes)
        parsed = parse_ai_json(text)
        if not parsed:
            print(f"  invalid JSON: {(text or '')[:100]}"); ai_errors += 1
            time.sleep(SLEEP_BETWEEN_CALLS); continue
        decision = (parsed.get("decision") or "WAIT").upper()
        conf = parsed.get("confidence", 0)
        pattern = parsed.get("pattern", "none")
        reason = parsed.get("reason", "")
        print(f"  AI: {decision} conf={conf} pattern={pattern} | {reason[:100]}")

        entry = cand["close"]
        atr = cand["atr"] if cand["atr"] and cand["atr"] > 0 else entry * 0.005
        sl = parsed.get("sl"); tp = parsed.get("tp")
        try:
            sl = float(sl) if sl is not None else None
            tp = float(tp) if tp is not None else None
        except: sl = tp = None

        valid = decision in ("BUY", "SELL") and conf >= MIN_CONFIDENCE
        if valid:
            if decision == "BUY" and cand["trend"] != "up": valid = False
            if decision == "SELL" and cand["trend"] != "down": valid = False

        if valid:
            if decision == "BUY":
                if sl is None or sl >= entry: sl = entry - 1.5 * atr
                sl_d = entry - sl
                if sl_d < MIN_SL_ATR * atr: sl = entry - MIN_SL_ATR * atr
                if sl_d > MAX_SL_ATR * atr: sl = entry - MAX_SL_ATR * atr
                if tp is None or tp <= entry: tp = entry + 2.0 * (entry - sl)
                tp_d = tp - entry
                if tp_d < MIN_TP_ATR * atr: tp = entry + MIN_TP_ATR * atr
                if tp_d > MAX_TP_ATR * atr: tp = entry + MAX_TP_ATR * atr
                rr = (tp - entry) / (entry - sl)
            else:
                if sl is None or sl <= entry: sl = entry + 1.5 * atr
                sl_d = sl - entry
                if sl_d < MIN_SL_ATR * atr: sl = entry + MIN_SL_ATR * atr
                if sl_d > MAX_SL_ATR * atr: sl = entry + MAX_SL_ATR * atr
                if tp is None or tp >= entry: tp = entry - 2.0 * (sl - entry)
                tp_d = entry - tp
                if tp_d < MIN_TP_ATR * atr: tp = entry - MIN_TP_ATR * atr
                if tp_d > MAX_TP_ATR * atr: tp = entry - MAX_TP_ATR * atr
                rr = (entry - tp) / (sl - entry)
            if rr < 1.5 or rr > 6.0:
                print(f"  skipped: R:R {rr:.2f} outside [1.5, 6.0]")
                valid = False

        if valid:
            trade_signals.append({"idx": idx+1, "ts": cand["ts"], "decision": decision,
                                  "entry": entry, "sl": sl, "tp": tp, "pattern": pattern,
                                  "conf": conf, "reason": reason, "rr": rr})
            chart_path = os.path.join(ARTIFACT_DIR, f"trade_{idx+1:02d}_{decision}.png")
            try:
                render_trade_chart(cand["h1_window"], cand["supports"], cand["resistances"],
                                   {"decision": decision, "entry": entry, "sl": sl, "tp": tp},
                                   chart_path)
                caption = (f"📊 *{SYMBOL} {decision}* — {pattern} (conf {conf})\n"
                           f"Entry: `{entry:.2f}`\nSL: `{sl:.2f}` | TP: `{tp:.2f}` | R:R `{rr:.2f}`\n"
                           f"Time: {datetime.fromtimestamp(cand['ts'], tz=timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}\n"
                           f"_{reason[:200]}_")
                tg_photo(caption, chart_path)
            except Exception as e:
                print(f"  chart send error: {e}")

        time.sleep(SLEEP_BETWEEN_CALLS)

    print(f"\n=== AI DONE: {len(trade_signals)} valid trade signals, {ai_errors} AI errors ===")
    print(f"Charts saved to `{ARTIFACT_DIR}/` and sent to Telegram.\n")

    print("=== CAPITAL SCALING (real Gate CFD: 1 oz min lot, 500x lev, 50% stop-out) ===")
    print(f"{'Capital':>8} {'Taken':>6} {'TP':>3} {'SL':>3} {'SO':>3} {'TO':>3} {'SkipM':>6} {'Final':>10} {'Return%':>9} {'MaxDD%':>8}")
    for cap in [10, 20, 50, 100, 500, 1000]:
        res = simulate_at_capital(trade_signals, m5_list, cap)
        tp = sum(1 for t in res["trades"] if t.get("outcome") == "TP")
        sl = sum(1 for t in res["trades"] if t.get("outcome") == "SL")
        so = sum(1 for t in res["trades"] if t.get("outcome") == "STOP_OUT")
        to = sum(1 for t in res["trades"] if t.get("outcome") == "TIMEOUT")
        sk = sum(1 for t in res["trades"] if t.get("outcome") == "SKIP_MARGIN")
        taken = tp + sl + so + to
        print(f"${cap:>7} {taken:>6} {tp:>3} {sl:>3} {so:>3} {to:>3} {sk:>6} ${res['final']:>9.2f} {res['return_pct']:>+8.1f}% {res['max_dd']:>7.1f}%")

    print(f"\n=== YOUR $10 RESULT ===")
    res10 = simulate_at_capital(trade_signals, m5_list, 10.0)
    print(f"Final: ${res10['final']:.2f} | Return: {res10['return_pct']:+.1f}% | Max DD: {res10['max_dd']:.1f}%")
    for t in res10["trades"]:
        print(f"  {t.get('outcome')} pnl=${t.get('pnl', 0):+.2f} equity=${t.get('equity_after', 0):.2f}")

    tg(f"✅ Vision Backtest done\nValid signals: `{len(trade_signals)}`\n$10 result: `${res10['final']:.2f}` ({res10['return_pct']:+.1f}%)\nCheck charts in Telegram & Artifacts.")

if __name__ == "__main__":
    main()
