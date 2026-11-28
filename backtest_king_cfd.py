"""
King's Strategy — XAUUSD CFD Backtest on Gate.io TradFi
Stack: D1 SMA50 filter -> 1H support/resistance touch -> 5m/15m confirmation close
SL = below 1H support | TP = next 1H resistance
"""

import json, os, time, requests
from datetime import datetime, timezone

# ================= CONFIG =================
SYMBOL = "XAUUSD"
REST = "https://api.gateio.ws/api/v4"
CACHE_DIR = "cache_cfd"

START_EQUITY = 10.0
FEE_PCT = 0.0005          # CFD spread approximated as 0.05% per side

# D1 filter
DAILY_SMA_LEN = 50

# 1H zone detection
SNR_LOOKBACK = 100
SNR_SWING_WIN = 3
SNR_CLUSTER_TOL = 0.005
SNR_MIN_TOUCHES = 2
TOUCH_TOL_UP = 0.003      # tighter than before — CFD spreads are narrower
TOUCH_TOL_DOWN = 0.008

# SL buffer below/above 1H zone
SL_BUFFER_PCT = 0.001     # 0.1% below support (long) / above resistance (short)

# Fallback if no structural TP exists
FALLBACK_RR = 2.0

# Data counts
H1_COUNT = 4000           # ~166 days of 1H
D1_COUNT = 300
LTF_COUNT = {              # enough lower TF to cover all 1H candles
    "15m": H1_COUNT * 4 + 200,
    "5m":  H1_COUNT * 12 + 200,
}

# ================= DATA FETCH =================
os.makedirs(CACHE_DIR, exist_ok=True)

def fetch_tradfi_klines(symbol, kline_type, total, cache_name):
    path = os.path.join(CACHE_DIR, cache_name)
    if os.path.exists(path):
        age = time.time() - os.path.getmtime(path)
        if age < 3600:
            with open(path) as f:
                data = json.load(f)
            if len(data) >= total * 0.9:
                print(f"  cache hit: {cache_name} ({len(data)} candles)")
                return data

    out = []
    end_time = int(time.time())
    while len(out) < total:
        params = {"kline_type": kline_type, "limit": 500, "end_time": end_time}
        r = requests.get(f"{REST}/tradfi/symbols/{symbol}/klines",
                         params=params, timeout=30)
        r.raise_for_status()
        payload = r.json()
        rows = payload.get("data", {}).get("list", [])
        if not rows:
            break
        batch = []
        for row in rows:
            batch.append({
                "t": int(row["t"]),
                "o": float(row["o"]),
                "h": float(row["h"]),
                "l": float(row["l"]),
                "c": float(row["c"]),
            })
        batch.sort(key=lambda x: x["t"])
        out = batch + out
        oldest = batch[0]["t"]
        if oldest >= end_time:
            break
        end_time = oldest - 1
        print(f"  fetched {len(out)}/{total} {kline_type}...")
        time.sleep(0.15)

    dedup = {c["t"]: c for c in out}
    out = [dedup[k] for k in sorted(dedup)]
    with open(path, "w") as f:
        json.dump(out, f)
    return out

# ================= ZONE DETECTION =================
def detect_zones(candles, side):
    key = "l" if side == "low" else "h"
    vals = [c[key] for c in candles]
    w = SNR_SWING_WIN
    swings = []
    for i in range(w, len(vals) - w):
        win = vals[i-w:i+w+1]
        if side == "low" and vals[i] == min(win):
            swings.append(vals[i])
        elif side == "high" and vals[i] == max(win):
            swings.append(vals[i])
    if not swings:
        return []
    swings.sort()
    clusters = []
    for s in swings:
        if clusters and abs(s - clusters[-1][-1]) / clusters[-1][-1] <= SNR_CLUSTER_TOL:
            clusters[-1].append(s)
        else:
            clusters.append([s])
    return [sum(c)/len(c) for c in clusters if len(c) >= SNR_MIN_TOUCHES]

# ================= D1 TREND =================
def get_d1_trend(d1, ts):
    """Return 'up'/'down'/None using last fully closed D1 candle."""
    ptr = None
    for i, c in enumerate(d1):
        if c["t"] + 86400 <= ts:
            ptr = i
        else:
            break
    if ptr is None or ptr < DAILY_SMA_LEN:
        return None
    closes = [d1[j]["c"] for j in range(ptr - DAILY_SMA_LEN + 1, ptr + 1)]
    sma = sum(closes) / DAILY_SMA_LEN
    return "up" if closes[-1] > sma else "down"

# ================= LOWER TF CONFIRMATION =================
def is_bullish_confirm(c, prev, zone):
    touched = (c["l"] <= zone * (1 + TOUCH_TOL_UP)
               and c["l"] >= zone * (1 - TOUCH_TOL_DOWN))
    if not touched:
        return False
    bullish = c["c"] > c["o"]
    if not bullish:
        return False
    body = abs(c["c"] - c["o"])
    lower_wick = min(c["o"], c["c"]) - c["l"]
    rejection = lower_wick >= body * 0.5
    engulfing = (prev is not None and c["c"] > prev["h"]
                 and c["o"] <= prev["c"])
    return rejection or engulfing

def is_bearish_confirm(c, prev, zone):
    touched = (c["h"] >= zone * (1 - TOUCH_TOL_UP)
               and c["h"] <= zone * (1 + TOUCH_TOL_DOWN))
    if not touched:
        return False
    bearish = c["c"] < c["o"]
    if not bearish:
        return False
    body = abs(c["c"] - c["o"])
    upper_wick = c["h"] - max(c["o"], c["c"])
    rejection = upper_wick >= body * 0.5
    engulfing = (prev is not None and c["c"] < prev["l"]
                 and c["o"] >= prev["c"])
    return rejection or engulfing

def scan_ltf(ltf_by_hour, start_ts, zone, direction, max_hours=2):
    """Scan lower TF candles from start_ts for a confirmation close."""
    for h in range(max_hours):
        hour_ts = start_ts + h * 3600
        candles = ltf_by_hour.get(hour_ts, [])
        prev = None
        for c in candles:
            if direction == "long" and is_bullish_confirm(c, prev, zone):
                return c["c"]
            if direction == "short" and is_bearish_confirm(c, prev, zone):
                return c["c"]
            prev = c
    return None

# ================= BACKTEST =================
def run_backtest(h1, d1, ltf, ltf_label, use_daily=True):
    equity = START_EQUITY
    pos = None
    trades = []

    ltf_by_hour = {}
    for c in ltf:
        hour_ts = (c["t"] // 3600) * 3600
        ltf_by_hour.setdefault(hour_ts, []).append(c)
    for v in ltf_by_hour.values():
        v.sort(key=lambda x: x["t"])

    warmup = SNR_LOOKBACK + 5

    for i in range(warmup, len(h1)):
        c = h1[i]
        ts = c["t"]

        # ---------- MANAGE OPEN ----------
        if pos is not None:
            if pos["dir"] == "long":
                if c["l"] <= pos["sl"]:
                    pnl = (pos["sl"] - pos["entry"]) / pos["entry"] * 100
                    equity *= (1 + (pnl / 100) - 2 * FEE_PCT)
                    trades.append({"out": "SL", "pnl": pnl - 2 * FEE_PCT * 100})
                    pos = None
                elif c["h"] >= pos["tp"]:
                    pnl = (pos["tp"] - pos["entry"]) / pos["entry"] * 100
                    equity *= (1 + (pnl / 100) - 2 * FEE_PCT)
                    trades.append({"out": "TP", "pnl": pnl - 2 * FEE_PCT * 100})
                    pos = None
            else:
                if c["h"] >= pos["sl"]:
                    pnl = (pos["entry"] - pos["sl"]) / pos["entry"] * 100
                    equity *= (1 + (pnl / 100) - 2 * FEE_PCT)
                    trades.append({"out": "SL", "pnl": pnl - 2 * FEE_PCT * 100})
                    pos = None
                elif c["l"] <= pos["tp"]:
                    pnl = (pos["entry"] - pos["tp"]) / pos["entry"] * 100
                    equity *= (1 + (pnl / 100) - 2 * FEE_PCT)
                    trades.append({"out": "TP", "pnl": pnl - 2 * FEE_PCT * 100})
                    pos = None
            continue

        # ---------- FLAT: LOOK FOR SETUP ----------
        trend = get_d1_trend(d1, ts)
        if use_daily and trend is None:
            continue

        supports = detect_zones(h1[i - SNR_LOOKBACK:i], "low")
        resistances = detect_zones(h1[i - SNR_LOOKBACK:i], "high")

        # LONG
        if not use_daily or trend == "up":
            for sup in supports:
                if (c["l"] <= sup * (1 + TOUCH_TOL_UP)
                        and c["l"] >= sup * (1 - TOUCH_TOL_DOWN)):
                    entry = scan_ltf(ltf_by_hour, ts, sup, "long")
                    if entry is None:
                        continue
                    sl = sup * (1 - SL_BUFFER_PCT)
                    if sl >= entry:
                        continue
                    above = [r for r in resistances if r > entry]
                    tp = min(above) if above else entry + (entry - sl) * FALLBACK_RR
                    if tp <= entry:
                        continue
                    pos = {"dir": "long", "entry": entry, "sl": sl, "tp": tp}
                    break

        # SHORT
        if pos is None and (not use_daily or trend == "down"):
            for res in resistances:
                if (c["h"] >= res * (1 - TOUCH_TOL_UP)
                        and c["h"] <= res * (1 + TOUCH_TOL_DOWN)):
                    entry = scan_ltf(ltf_by_hour, ts, res, "short")
                    if entry is None:
                        continue
                    sl = res * (1 + SL_BUFFER_PCT)
                    if sl <= entry:
                        continue
                    below = [s for s in supports if s < entry]
                    tp = max(below) if below else entry - (sl - entry) * FALLBACK_RR
                    if tp >= entry:
                        continue
                    pos = {"dir": "short", "entry": entry, "sl": sl, "tp": tp}
                    break

    # close leftover
    if pos is not None:
        last = h1[-1]["c"]
        pnl = ((last - pos["entry"]) / pos["entry"] * 100) if pos["dir"] == "long" \
              else ((pos["entry"] - last) / pos["entry"] * 100)
        equity *= (1 + (pnl / 100) - 2 * FEE_PCT)
        trades.append({"out": "END", "pnl": pnl - 2 * FEE_PCT * 100})

    wins = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] <= 0]
    return {
        "equity": equity,
        "net_pct": (equity / START_EQUITY - 1) * 100,
        "trades": trades,
        "n": len(trades),
        "tp": sum(1 for t in trades if t["out"] == "TP"),
        "sl": sum(1 for t in trades if t["out"] == "SL"),
        "wr": len(wins) / len(trades) * 100 if trades else 0,
        "avg_win": sum(t["pnl"] for t in wins) / len(wins) if wins else 0,
        "avg_loss": sum(t["pnl"] for t in losses) / len(losses) if losses else 0,
    }

# ================= MAIN =================
def main():
    print(f"Fetching {SYMBOL} CFD data from Gate.io TradFi...")
    h1 = fetch_tradfi_klines(SYMBOL, "1h", H1_COUNT, "h1.json")
    d1 = fetch_tradfi_klines(SYMBOL, "1d", D1_COUNT, "d1.json")
    ltf = {
        "15m": fetch_tradfi_klines(SYMBOL, "15m", LTF_COUNT["15m"], "m15.json"),
        "5m":  fetch_tradfi_klines(SYMBOL, "5m",  LTF_COUNT["5m"],  "m5.json"),
    }

    def fmt(ts):
        return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")

    print(f"\nData: {len(h1)} x 1H | {len(d1)} x D1 | "
          f"{len(ltf['15m'])} x 15m | {len(ltf['5m'])} x 5m")
    print(f"Period: {fmt(h1[0]['t'])} -> {fmt(h1[-1]['t'])}")
    print(f"SL buffer: {SL_BUFFER_PCT*100:.1f}% below zone | "
          f"Fee: {FEE_PCT*100:.2f}%/side | Fallback R:R: {FALLBACK_RR}\n")

    runs = [
        ("15m confirm + D1 filter", ltf["15m"], "15m", True),
        ("5m confirm + D1 filter",  ltf["5m"],  "5m",  True),
        ("15m confirm, NO D1",      ltf["15m"], "15m", False),
        ("5m confirm, NO D1",       ltf["5m"],  "5m",  False),
    ]

    header = f"{'Run':<28} {'Net%':>8} {'Final':>8} {'Trades':>7} {'TP':>3} {'SL':>3} {'WR':>6}"
    print(header)
    print("-" * len(header))

    results = []
    for label, ltf_data, tag, use_daily in runs:
        r = run_backtest(h1, d1, ltf_data, tag, use_daily)
        results.append((label, r))
        print(f"{label:<28} {r['net_pct']:>+8.2f} ${r['equity']:>7.2f} "
              f"{r['n']:>7} {r['tp']:>3} {r['sl']:>3} {r['wr']:>5.1f}%")

    print("\n--- Trade log (15m confirm + D1) ---")
    for n, t in enumerate(results[0][1]["trades"], 1):
        print(f"  #{n:<3} {t['out']:<4} {t['pnl']:+.2f}%")

    print("\n--- Trade log (5m confirm + D1) ---")
    for n, t in enumerate(results[1][1]["trades"], 1):
        print(f"  #{n:<3} {t['out']:<4} {t['pnl']:+.2f}%")

if __name__ == "__main__":
    main()
