import os, json, time, base64, io, re
import requests
import pandas as pd
import mplfinance as mpf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from datetime import datetime, timezone

SYMBOL = "XAUUSD"
REST = "https://api.gateio.ws/api/v4"

AI_PROVIDER = os.environ.get("AI_PROVIDER", "gemini").lower()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct")

CONTRACT_SIZE = 100.0
LOT_SIZE = 0.01
OZ = LOT_SIZE * CONTRACT_SIZE
SPREAD_PER_OZ = 0.10
STARTING_CAPITAL = 100.0

SMA_LEN_1H = 20
SNR_LOOKBACK = 100
SNR_SWING_WIN = 3
SNR_CLUSTER_TOL = 0.005
SNR_MIN_TOUCHES = 2
TOUCH_TOL_UP = 0.003
TOUCH_TOL_DOWN = 0.008

MAX_SL_PIPS = 50
MAX_TP_PIPS = 100
PIP_VALUE = 0.10

MAX_CANDIDATES = 15          # fast run
SAMPLE_DAYS = 30
ENTRY_COOLDOWN_HOURS = 4
MAX_HOLD_HOURS = 48
SLEEP_BETWEEN_CALLS = 8
REQUEST_TIMEOUT = 30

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

GEMINI_MODEL = None

def probe_gemini_model():
    candidates = ["gemini-3.8-flash", "gemini-3.5-flash", "gemini-3.6-flash", "gemini-2.5-flash"]
    tiny_payload = {"contents": [{"parts": [{"text": "Reply with OK"}]}]}
    for model in candidates:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={GEMINI_API_KEY}"
        try:
            r = requests.post(url, json=tiny_payload, timeout=REQUEST_TIMEOUT)
            if r.status_code == 200:
                print(f"✅ Using Gemini model: {model}")
                return model
            else:
                print(f"❌ Probe {model}: HTTP {r.status_code}")
        except Exception as e:
            print(f"❌ Probe {model} error: {e}")
    return None

def call_gemini(prompt, img_bytes):
    global GEMINI_MODEL
    if not GEMINI_MODEL:
        return None
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    payload = {
        "contents": [{"parts": [
            {"text": prompt},
            {"inline_data": {"mime_type": "image/png", "data": base64.b64encode(img_bytes).decode()}}
        ]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 400}
    }
    for attempt in range(2):
        try:
            r = requests.post(url, json=payload, timeout=REQUEST_TIMEOUT)
        except Exception as e:
            print(f"Gemini network error: {e}")
            return None
        if r.status_code == 200:
            data = r.json()
            try:
                return data["candidates"][0]["content"]["parts"][0]["text"]
            except Exception:
                return None
        if r.status_code == 429:
            print("Gemini 429 rate limit, waiting 20s...")
            time.sleep(20)
            continue
        print(f"Gemini HTTP {r.status_code}: {r.text[:200]}")
        return None
    return None

def call_groq(prompt, img_bytes):
    url = "https://api.groq.com/openai/v1/chat/completions"
    payload = {
        "model": GROQ_MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64.b64encode(img_bytes).decode()}"}}
        ]}],
        "max_tokens": 400,
        "temperature": 0.2
    }
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    r = requests.post(url, headers=headers, json=payload, timeout=REQUEST_TIMEOUT)
    r.raise_for_status()
    data = r.json()
    try:
        return data["choices"][0]["message"]["content"]
    except Exception:
        return None

def ask_vision(prompt, img_bytes):
    if AI_PROVIDER == "gemini" and GEMINI_API_KEY:
        return call_gemini(prompt, img_bytes)
    if AI_PROVIDER == "groq" and GROQ_API_KEY:
        return call_groq(prompt, img_bytes)
    return None

def parse_ai_json(text):
    if not text: return None
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```\w*\n?", "", text)
        text = re.sub(r"\n?```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1: return None
    try:
        return json.loads(text[start:end+1])
    except Exception:
        return None

def simulate_trade(entry_ts, decision, entry, sl, tp, m5_list):
    entry_end_ts = entry_ts + 3600
    max_ts = entry_end_ts + MAX_HOLD_HOURS * 3600
    last_price = entry
    for ts, o, h, l, c in m5_list:
        if ts < entry_end_ts: continue
        if ts > max_ts: break
        last_price = c
        if decision == "BUY":
            if l <= sl:
                return {"out": "SL", "pnl": (sl - entry) * OZ - SPREAD_PER_OZ * OZ, "exit": sl}
            if h >= tp:
                return {"out": "TP", "pnl": (tp - entry) * OZ - SPREAD_PER_OZ * OZ, "exit": tp}
        else:
            if h >= sl:
                return {"out": "SL", "pnl": (entry - sl) * OZ - SPREAD_PER_OZ * OZ, "exit": sl}
            if l <= tp:
                return {"out": "TP", "pnl": (entry - tp) * OZ - SPREAD_PER_OZ * OZ, "exit": tp}
    if decision == "BUY":
        pnl = (last_price - entry) * OZ - SPREAD_PER_OZ * OZ
    else:
        pnl = (entry - last_price) * OZ - SPREAD_PER_OZ * OZ
    return {"out": "TIMEOUT", "pnl": pnl, "exit": last_price}

def build_prompt(cand):
    return f"""You are an expert King GBM trader analyzing a XAUUSD 1H chart.

Context:
- 1H close: {cand['close']:.2f}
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

Return ONLY JSON, no markdown:
{{"decision":"BUY"|"SELL"|"WAIT","confidence":0-100,"sl":number|null,"tp":number|null,"pattern":"double_bottom"|"double_top"|"h_and_s"|"ih_and_s"|"trendline"|"rbs"|"sbr"|"triangle"|"wedge"|"flag"|"none","reason":"short"}}
"""

def main():
    global GEMINI_MODEL
    if AI_PROVIDER == "gemini":
        if not GEMINI_API_KEY:
            print("ERROR: GEMINI_API_KEY missing.")
            return
        GEMINI_MODEL = probe_gemini_model()
        if not GEMINI_MODEL:
            print("ERROR: No working Gemini model found.")
            return
    elif AI_PROVIDER == "groq":
        if not GROQ_API_KEY:
            print("ERROR: GROQ_API_KEY missing.")
            return
    else:
        print("ERROR: Unknown AI_PROVIDER")
        return

    print(f"Provider: {AI_PROVIDER} | Capital: ${STARTING_CAPITAL} | Lot: {LOT_SIZE} ({OZ} oz)")
    print("Fetching Gate TradFi XAUUSD data...")
    h1 = fetch_tradfi(SYMBOL, "1h", 4000)
    m5 = fetch_tradfi(SYMBOL, "5m", 48000)
    print(f"Loaded {len(h1)} 1H | {len(m5)} 5m")

    m5_list = [(c["t"], c["o"], c["h"], c["l"], c["c"]) for c in m5]

    now_ts = h1[-1]["t"]
    start_ts = now_ts - SAMPLE_DAYS * 86400
    start_i = next((i for i, c in enumerate(h1) if c["t"] >= start_ts), 0)
    start_i = max(start_i, SNR_LOOKBACK + SMA_LEN_1H)
    print(f"Scanning from {datetime.fromtimestamp(h1[start_i]['t'], tz=timezone.utc).strftime('%Y-%m-%d')} to now")

    candidates = []
    last_cand_ts = 0
    for i in range(start_i, len(h1)):
        if len(candidates) >= MAX_CANDIDATES:
            break
        if i < SNR_LOOKBACK + SMA_LEN_1H:
            continue
        if h1[i]["t"] - last_cand_ts < ENTRY_COOLDOWN_HOURS * 3600:
            continue
        sma20 = sum(c["c"] for c in h1[i - SMA_LEN_1H + 1:i + 1]) / SMA_LEN_1H
        up = h1[i]["c"] > sma20
        down = h1[i]["c"] < sma20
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
        if not touched:
            continue
        if is_news_window(h1[i]["t"]):
            continue
        candidates.append({
            "i": i, "ts": h1[i]["t"], "close": h1[i]["c"],
            "trend": "up" if up else "down",
            "touched": touched,
            "h1_window": h1[i - 80:i],
            "supports": supports, "resistances": resistances,
        })
        last_cand_ts = h1[i]["t"]

    print(f"\nFound {len(candidates)} candidates to analyze with Vision AI\n")

    trades = []
    ai_calls = 0
    ai_errors = 0
    for idx, cand in enumerate(candidates):
        ai_calls += 1
        print(f"[{idx+1}/{len(candidates)}] {datetime.fromtimestamp(cand['ts'], tz=timezone.utc).strftime('%Y-%m-%d %H:%M')} trend={cand['trend']} touched={cand['touched'][0]}@{cand['touched'][1]:.2f}")
        try:
            img_bytes = render_chart(cand["h1_window"], cand["supports"], cand["resistances"], cand["close"])
        except Exception as e:
            print(f"  chart render error: {e}")
            ai_errors += 1
            continue
        prompt = build_prompt(cand)
        try:
            text = ask_vision(prompt, img_bytes)
        except Exception as e:
            print(f"  AI error: {e}")
            ai_errors += 1
            time.sleep(SLEEP_BETWEEN_CALLS)
            continue
        parsed = parse_ai_json(text)
        if not parsed:
            print(f"  invalid JSON from AI: {(text or '')[:120]}")
            ai_errors += 1
            time.sleep(SLEEP_BETWEEN_CALLS)
            continue
        decision = (parsed.get("decision") or "WAIT").upper()
        conf = parsed.get("confidence", 0)
        pattern = parsed.get("pattern", "none")
        reason = parsed.get("reason", "")
        print(f"  AI: {decision} (conf {conf}) pattern={pattern} | {reason}")

        if decision not in ("BUY", "SELL"):
            time.sleep(SLEEP_BETWEEN_CALLS)
            continue
        if decision == "BUY" and cand["trend"] != "up":
            print("  skipped: BUY in downtrend")
            time.sleep(SLEEP_BETWEEN_CALLS)
            continue
        if decision == "SELL" and cand["trend"] != "down":
            print("  skipped: SELL in uptrend")
            time.sleep(SLEEP_BETWEEN_CALLS)
            continue

        entry = cand["close"]
        sl = parsed.get("sl")
        tp = parsed.get("tp")
        try:
            sl = float(sl) if sl is not None else None
            tp = float(tp) if tp is not None else None
        except Exception:
            sl = tp = None

        # Clamp AI SL/TP to safe max pips so AI can't send -$27 stops
        if decision == "BUY":
            max_sl = entry - MAX_SL_PIPS * PIP_VALUE
            max_tp = entry + MAX_TP_PIPS * PIP_VALUE
            if sl is None or sl >= entry or sl < max_sl:
                sl = max_sl
            if tp is None or tp <= entry or tp > max_tp:
                tp = max_tp
            rr = (tp - entry) / (entry - sl)
        else:
            max_sl = entry + MAX_SL_PIPS * PIP_VALUE
            max_tp = entry - MAX_TP_PIPS * PIP_VALUE
            if sl is None or sl <= entry or sl > max_sl:
                sl = max_sl
            if tp is None or tp >= entry or tp < max_tp:
                tp = max_tp
            rr = (entry - tp) / (sl - entry)

        if rr < 1.0 or rr > 5.0:
            print(f"  skipped: unreasonable R:R {rr:.2f}")
            time.sleep(SLEEP_BETWEEN_CALLS)
            continue

        out = simulate_trade(cand["ts"], decision, entry, sl, tp, m5_list)
        print(f"  -> {out['out']} | exit={out['exit']:.2f} | pnl=${out['pnl']:+.2f}")
        trades.append({"ts": cand["ts"], "decision": decision, "pattern": pattern,
                       "conf": conf, "entry": entry, "sl": sl, "tp": tp,
                       "outcome": out["out"], "pnl": out["pnl"]})
        time.sleep(SLEEP_BETWEEN_CALLS)

    print("\n" + "=" * 60)
    print("VISION AI BACKTEST RESULTS")
    print("=" * 60)
    print(f"AI calls: {ai_calls} | errors: {ai_errors}")
    print(f"Valid trades: {len(trades)}")
    wins = [t for t in trades if t["outcome"] == "TP"]
    losses = [t for t in trades if t["outcome"] == "SL"]
    timeouts = [t for t in trades if t["outcome"] == "TIMEOUT"]
    print(f"TP: {len(wins)} | SL: {len(losses)} | Timeout: {len(timeouts)}")
    if trades:
        print(f"Win rate (positive PnL): {sum(1 for t in trades if t['pnl'] > 0)/len(trades)*100:.1f}%")

    equity = STARTING_CAPITAL
    peak = equity
    max_dd = 0.0
    for t in trades:
        equity += t["pnl"]
        if equity > peak: peak = equity
        dd = (peak - equity) / peak * 100 if peak > 0 else 0
        if dd > max_dd: max_dd = dd

    print(f"\nFinal equity: ${equity:.2f} (start ${STARTING_CAPITAL:.2f})")
    print(f"Net return: {((equity - STARTING_CAPITAL) / STARTING_CAPITAL * 100):+.2f}%")
    print(f"Max drawdown: {max_dd:.1f}%")

    print("\nBy pattern:")
    patterns = {}
    for t in trades:
        p = t["pattern"] or "none"
        patterns.setdefault(p, {"n": 0, "wins": 0, "pnl": 0.0})
        patterns[p]["n"] += 1
        if t["outcome"] == "TP": patterns[p]["wins"] += 1
        patterns[p]["pnl"] += t["pnl"]
    for p, s in patterns.items():
        print(f"  {p}: n={s['n']} wins={s['wins']} wr={s['wins']/s['n']*100:.0f}% pnl=${s['pnl']:+.2f}")

    print("\nLast 10 trades:")
    for t in trades[-10:]:
        ts_str = datetime.fromtimestamp(t["ts"], tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
        print(f"  {ts_str} {t['decision']:4s} {t['pattern']:12s} {t['outcome']:7s} ${t['pnl']:+.2f}")

if __name__ == "__main__":
    main()
