"""
King's Strategy — Fractal MTF Backtest (XAUUSD CFD, Gate.io TradFi)
Logic:
  - 4H SMA20 = macro context (logged, NOT a hard filter)
  - 1H SMA20 = execution trend (long if close > SMA20, short if close < SMA20)
  - 1H support/resistance zones = SL/TP structure
  - 5m/15m rejection/engulfing close = entry trigger
"""

import json, os, time, requests
from datetime import datetime, timezone

# ================= CONFIG =================
SYMBOL = "XAUUSD"
REST = "https://api.gateio.ws/api/v4"
CACHE_DIR = "cache_cfd_fractal"

START_EQUITY = 10.0
FEE_PCT = 0.0005          # 0.05% per side (CFD spread approximation)

# Trend definition
SMA_LEN_4H = 20
SMA_LEN_1H = 20

# 1H zone detection
SNR_LOOKBACK = 100
SNR_SWING_WIN = 3
SNR_CLUSTER_TOL = 0.005
SNR_MIN_TOUCHES = 2
TOUCH_TOL_UP = 0.003
TOUCH_TOL_DOWN = 0.008

# SL buffer beyond 1H zone
SL_BUFFER_PCT = 0.001

# Fallback R:R if no structural TP exists
FALLBACK_RR = 2.0

# Data counts
H1_COUNT = 4000           # ~166 days
H4_COUNT = 1000           # ~166 days of 4H
LTF_COUNT = {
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
        rows = r.json().get("data", {}).get("list", [])
        if not rows:
            break
        batch = [{"t": int(row["t"]), "o": float(row["o"]),
                  "h": float(row["h"]), "l": float(row["l"]),
                  "c": float(row["c"])} for row in rows]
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

# ================= TREND HELPERS =================
def sma(closes, n):
    if len(closes) < n:
        return None
    return sum(closes[-n:]) / n

def get_1h_trend(h1, idx, n=20):
    """Return 'up', 'down', or None based on 1H SMA."""
    if idx + 1 < n:
        return None
    closes = [h1[j]["c"] for j in range(idx - n + 1, idx + 1)]
    s = sum(closes) / n
    return "up" if closes[-1] > s else "down"

def get_4h_trend(h4, ts, n=20):
    """Return 'up', 'down', or None based on last closed 4H candle."""
    ptr = None
    for i, c in enumerate(h4):
        if c["t"] + 4*3600 <= ts:
            ptr = i
        else:
            break
    if ptr is None or ptr < n:
        return None
    closes = [h4[j]["c"] for j in range(ptr - n + 1, ptr + 1)]
    s = sum(closes) / n
    return "up" if closes[-1] > s else "down"

# ================= LTF CONFIRMATION =================
def is_bullish_confirm(c, prev, zone):
    touched = (c["l"] <= zone * (1 + TOUCH_TOL_UP)
               and c["l"] >= zone * (1 - TOUCH_TOL_DOWN))
    if not touched:
        return False
    if c["c"] <= c["o"]:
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
    if c["c"] >= c["o"]:
        return False
    body = abs(c["c"] - c["o"])
    upper_wick = c["h"] - max(c["o"], c["c"])
    rejection = upper_wick >= body * 0.5
    engulfing = (prev is not None and c["c"] < prev["l"]
                 and c["o"] >= prev["c"])
    return rejection or engulfing

def scan_ltf(ltf_by_hour, start_ts, zone, direction, max_hours=2):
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
def run_backtest(h1, h4, ltf, ltf_label):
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
    trend_log = []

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
        trend_1h = get_1h_trend(h1, i, SMA_LEN_1H)
        trend_4h = get_4h_trend(h4, ts, SMA_LEN_4H)
        if trend_1h is None:
            continue

        trend_log.append((ts, trend_1h, trend_4h))

        supports = detect_zones(h1[i - SNR_LOOKBACK:i], "low")
        resistances = detect_zones(h1[i - SNR_LOOKBACK:i], "high")

        # LONG: 1H trend must be up (no Daily filter)
        if trend_1h == "up":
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

        # SHORT: 1H trend must be down (no Daily filter)
        if pos is None and trend_1h == "down":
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
        "trend_log": trend_log,
    }

# ================= MAIN =================
def main():
    print(f"Fetching {SYMBOL} CFD data from Gate.io TradFi...")
    h1 = fetch_tradfi_klines(SYMBOL, "1h", H1_COUNT, "h1.json")
    h4 = fetch_tradfi_klines(SYMBOL, "4h", H4_COUNT, "h4.json")
    ltf = {
        "15m": fetch_tradfi_klines(SYMBOL, "15m", LTF_COUNT["15m"], "m15.json"),
        "5m":  fetch_tradfi_klines(SYMBOL, "5m",  LTF_COUNT["5m"],  "m5.json"),
    }

    def fmt(ts):
        return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")

    print(f"\nData: {len(h1)} x 1H | {len(h4)} x 4H | "
          f"{len(ltf['15m'])} x 15m | {len(ltf['5m'])} x 5m")
    print(f"Period: {fmt(h1[0]['t'])} -> {fmt(h1[-1]['t'])}")
    print(f"Trend: 1H SMA{SMA_LEN_1H} | 4H SMA{SMA_LEN_4H} (context only)")
    print(f"SL buffer: {SL_BUFFER_PCT*100:.1f}% | Fee: {FEE_PCT*100:.2f}%/side\n")

    runs = [
        ("15m confirm (1H trend)", ltf["15m"], "15m"),
        ("5m confirm (1H trend)",  ltf["5m"],  "5m"),
    ]

    header = f"{'Run':<26} {'Net%':>8} {'Final':>8} {'Trades':>7} {'TP':>3} {'SL':>3} {'WR':>6} {'AvgWin':>8} {'AvgLoss':>8}"
    print(header)
    print("-" * len(header))

    results = []
    for label, ltf_data, tag in runs:
        r = run_backtest(h1, h4, ltf_data, tag)
        results.append((label, r))
        print(f"{label:<26} {r['net_pct']:>+8.2f} ${r['equity']:>7.2f} "
              f"{r['n']:>7} {r['tp']:>3} {r['sl']:>3} {r['wr']:>5.1f}% "
              f"{r['avg_win']:>+7.2f}% {r['avg_loss']:>+7.2f}%")

    # Fractal alignment stats
    print("\n--- Fractal alignment (1H vs 4H) ---")
    for label, r in results:
        tl = r["trend_log"]
        if not tl:
            continue
        same = sum(1 for _, t1, t4 in tl if t1 == t4)
        print(f"  {label}: 1H & 4H agree {same}/{len(tl)} "
              f"({same/len(tl)*100:.0f}% of candles)")

    print("\n--- Trade log (15m confirm) ---")
    for n, t in enumerate(results[0][1]["trades"], 1):
        print(f"  #{n:<3} {t['out']:<4} {t['pnl']:+.2f}%")

    print("\n--- Trade log (5m confirm) ---")
    for n, t in enumerate(results[1][1]["trades"], 1):
        print(f"  #{n:<3} {t['out']:<4} {t['pnl']:+.2f}%")

if __name__ == "__main__":
    main().
