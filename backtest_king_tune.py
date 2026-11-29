"""
King's Strategy — Tuning Matrix (XAUUSD CFD, Gate.io TradFi)
Tests:
  1. Loosen zones (SNR_MIN_TOUCHES 2 -> 1)
  2. 5m RSI momentum filter (off / above_50 / recovery)
  3. Slower 1H trend (SMA20 vs SMA50)
"""

import json, os, time, requests
from datetime import datetime, timezone

# ================= CONFIG =================
SYMBOL = "XAUUSD"
REST = "https://api.gateio.ws/api/v4"
CACHE_DIR = "cache_cfd_fractal"

START_EQUITY = 10.0
FEE_PCT = 0.0005

SMA_LEN_4H = 20  # macro context only

# Zone detection
SNR_LOOKBACK = 100
SNR_SWING_WIN = 3
SNR_CLUSTER_TOL = 0.005
TOUCH_TOL_UP = 0.003
TOUCH_TOL_DOWN = 0.008

SL_BUFFER_PCT = 0.001
FALLBACK_RR = 2.0

# RSI
RSI_LEN = 14

H1_COUNT = 4000
H4_COUNT = 1000
LTF_COUNT = {"5m": H1_COUNT * 12 + 200}

# ================= DATA =================
os.makedirs(CACHE_DIR, exist_ok=True)

def fetch_tradfi_klines(symbol, kline_type, total, cache_name):
    path = os.path.join(CACHE_DIR, cache_name)
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < 3600:
        with open(path) as f:
            data = json.load(f)
        if len(data) >= total * 0.9:
            print(f"  cache hit: {cache_name} ({len(data)})")
            return data
    out, end_time = [], int(time.time())
    while len(out) < total:
        r = requests.get(f"{REST}/tradfi/symbols/{symbol}/klines",
                         params={"kline_type": kline_type, "limit": 500,
                                 "end_time": end_time}, timeout=30)
        r.raise_for_status()
        rows = r.json().get("data", {}).get("list", [])
        if not rows:
            break
        batch = sorted(
            [{"t": int(x["t"]), "o": float(x["o"]), "h": float(x["h"]),
              "l": float(x["l"]), "c": float(x["c"])} for x in rows],
            key=lambda x: x["t"])
        out = batch + out
        if batch[0]["t"] >= end_time:
            break
        end_time = batch[0]["t"] - 1
        print(f"  fetched {len(out)}/{total} {kline_type}")
        time.sleep(0.15)
    dedup = {c["t"]: c for c in out}
    out = [dedup[k] for k in sorted(dedup)]
    with open(path, "w") as f:
        json.dump(out, f)
    return out

# ================= ZONES / TREND =================
def detect_zones(candles, side, min_touches):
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
    return [sum(c)/len(c) for c in clusters if len(c) >= min_touches]

def get_1h_trend(h1, idx, n):
    if idx + 1 < n:
        return None
    closes = [h1[j]["c"] for j in range(idx - n + 1, idx + 1)]
    s = sum(closes) / n
    return "up" if closes[-1] > s else "down"

def get_4h_trend(h4, ts, n=20):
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

# ================= RSI =================
def compute_rsi_series(candles, period=14):
    if len(candles) < period + 1:
        return {}
    closes = [c["c"] for c in candles]
    gains = [max(closes[i] - closes[i-1], 0) for i in range(1, len(closes))]
    losses = [max(closes[i-1] - closes[i], 0) for i in range(1, len(closes))]
    avg_g = sum(gains[:period]) / period
    avg_l = sum(losses[:period]) / period
    def rsi(ag, al):
        if al == 0:
            return 100.0
        return 100 - 100 / (1 + ag / al)
    out = {candles[period]["t"]: rsi(avg_g, avg_l)}
    for i in range(period, len(gains)):
        avg_g = (avg_g * (period - 1) + gains[i]) / period
        avg_l = (avg_l * (period - 1) + losses[i]) / period
        out[candles[i+1]["t"]] = rsi(avg_g, avg_l)
    return out

def rsi_passes(rsi, prev_rsi, direction, mode):
    if mode == "off":
        return True
    if rsi is None:
        return False
    if direction == "long":
        if mode == "above_50":
            return rsi > 50
        if mode == "recovery":
            if rsi > 50:
                return True
            if prev_rsi is not None and prev_rsi < 30 and rsi > 30:
                return True
            return False
    else:
        if mode == "above_50":
            return rsi < 50
        if mode == "recovery":
            if rsi < 50:
                return True
            if prev_rsi is not None and prev_rsi > 70 and rsi < 70:
                return True
            return False
    return True

# ================= LTF CONFIRM =================
def is_bullish_confirm(c, prev, zone):
    if not (c["l"] <= zone * (1 + TOUCH_TOL_UP)
            and c["l"] >= zone * (1 - TOUCH_TOL_DOWN)):
        return False
    if c["c"] <= c["o"]:
        return False
    body = abs(c["c"] - c["o"])
    lower_wick = min(c["o"], c["c"]) - c["l"]
    rejection = lower_wick >= body * 0.5
    engulfing = prev is not None and c["c"] > prev["h"] and c["o"] <= prev["c"]
    return rejection or engulfing

def is_bearish_confirm(c, prev, zone):
    if not (c["h"] >= zone * (1 - TOUCH_TOL_UP)
            and c["h"] <= zone * (1 + TOUCH_TOL_DOWN)):
        return False
    if c["c"] >= c["o"]:
        return False
    body = abs(c["c"] - c["o"])
    upper_wick = c["h"] - max(c["o"], c["c"])
    rejection = upper_wick >= body * 0.5
    engulfing = prev is not None and c["c"] < prev["l"] and c["o"] >= prev["c"]
    return rejection or engulfing

def scan_ltf(ltf_by_hour, rsi_map, start_ts, zone, direction, rsi_mode, max_hours=2):
    for h in range(max_hours):
        hour_ts = start_ts + h * 3600
        prev, prev_rsi = None, None
        for c in ltf_by_hour.get(hour_ts, []):
            rsi = rsi_map.get(c["t"])
            hit = is_bullish_confirm(c, prev, zone) if direction == "long" \
                  else is_bearish_confirm(c, prev, zone)
            if hit and rsi_passes(rsi, prev_rsi, direction, rsi_mode):
                return c["c"]
            prev = c
            if rsi is not None:
                prev_rsi = rsi
    return None

# ================= BACKTEST =================
def run_backtest(h1, h4, ltf, ltf_label, sma_1h, min_touches, rsi_mode):
    equity = START_EQUITY
    pos = None
    trades = []
    diag = {"zone_touches": 0, "ltf_confirms": 0, "entries": 0}

    ltf_by_hour = {}
    for c in ltf:
        ltf_by_hour.setdefault((c["t"] // 3600) * 3600, []).append(c)
    for v in ltf_by_hour.values():
        v.sort(key=lambda x: x["t"])
    rsi_map = compute_rsi_series(ltf, RSI_LEN)

    warmup = max(SNR_LOOKBACK + 5, sma_1h + 5)

    for i in range(warmup, len(h1)):
        c = h1[i]
        ts = c["t"]

        if pos is not None:
            if pos["dir"] == "long":
                if c["l"] <= pos["sl"]:
                    pnl = (pos["sl"] - pos["entry"]) / pos["entry"] * 100
                    equity *= 1 + pnl/100 - 2*FEE_PCT
                    trades.append({"out": "SL", "pnl": pnl - 2*FEE_PCT*100})
                    pos = None
                elif c["h"] >= pos["tp"]:
                    pnl = (pos["tp"] - pos["entry"]) / pos["entry"] * 100
                    equity *= 1 + pnl/100 - 2*FEE_PCT
                    trades.append({"out": "TP", "pnl": pnl - 2*FEE_PCT*100})
                    pos = None
            else:
                if c["h"] >= pos["sl"]:
                    pnl = (pos["entry"] - pos["sl"]) / pos["entry"] * 100
                    equity *= 1 + pnl/100 - 2*FEE_PCT
                    trades.append({"out": "SL", "pnl": pnl - 2*FEE_PCT*100})
                    pos = None
                elif c["l"] <= pos["tp"]:
                    pnl = (pos["entry"] - pos["tp"]) / pos["entry"] * 100
                    equity *= 1 + pnl/100 - 2*FEE_PCT
                    trades.append({"out": "TP", "pnl": pnl - 2*FEE_PCT*100})
                    pos = None
            continue

        trend_1h = get_1h_trend(h1, i, sma_1h)
        if trend_1h is None:
            continue

        supports = detect_zones(h1[i - SNR_LOOKBACK:i], "low", min_touches)
        resistances = detect_zones(h1[i - SNR_LOOKBACK:i], "high", min_touches)

        if trend_1h == "up":
            for sup in supports:
                if (c["l"] <= sup * (1 + TOUCH_TOL_UP)
                        and c["l"] >= sup * (1 - TOUCH_TOL_DOWN)):
                    diag["zone_touches"] += 1
                    entry = scan_ltf(ltf_by_hour, rsi_map, ts, sup, "long", rsi_mode)
                    if entry is None:
                        continue
                    diag["ltf_confirms"] += 1
                    sl = sup * (1 - SL_BUFFER_PCT)
                    if sl >= entry:
                        continue
                    above = [r for r in resistances if r > entry]
                    tp = min(above) if above else entry + (entry - sl) * FALLBACK_RR
                    if tp <= entry:
                        continue
                    pos = {"dir": "long", "entry": entry, "sl": sl, "tp": tp}
                    diag["entries"] += 1
                    break

        if pos is None and trend_1h == "down":
            for res in resistances:
                if (c["h"] >= res * (1 - TOUCH_TOL_UP)
                        and c["h"] <= res * (1 + TOUCH_TOL_DOWN)):
                    diag["zone_touches"] += 1
                    entry = scan_ltf(ltf_by_hour, rsi_map, ts, res, "short", rsi_mode)
                    if entry is None:
                        continue
                    diag["ltf_confirms"] += 1
                    sl = res * (1 + SL_BUFFER_PCT)
                    if sl <= entry:
                        continue
                    below = [s for s in supports if s < entry]
                    tp = max(below) if below else entry - (sl - entry) * FALLBACK_RR
                    if tp >= entry:
                        continue
                    pos = {"dir": "short", "entry": entry, "sl": sl, "tp": tp}
                    diag["entries"] += 1
                    break

    if pos is not None:
        last = h1[-1]["c"]
        pnl = ((last - pos["entry"]) / pos["entry"] * 100) if pos["dir"] == "long" \
              else ((pos["entry"] - last) / pos["entry"] * 100)
        equity *= 1 + pnl/100 - 2*FEE_PCT
        trades.append({"out": "END", "pnl": pnl - 2*FEE_PCT*100})

    wins = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] <= 0]
    period_days = (h1[-1]["t"] - h1[0]["t"]) / 86400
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
        "per_day": len(trades) / period_days if period_days else 0,
        "diag": diag,
    }

# ================= MAIN =================
def main():
    print(f"Fetching {SYMBOL} CFD...")
    h1 = fetch_tradfi_klines(SYMBOL, "1h", H1_COUNT, "h1.json")
    h4 = fetch_tradfi_klines(SYMBOL, "4h", H4_COUNT, "h4.json")
    m5 = fetch_tradfi_klines(SYMBOL, "5m", LTF_COUNT["5m"], "m5.json")

    period_days = (h1[-1]["t"] - h1[0]["t"]) / 86400
    print(f"\n{len(h1)} x 1H | {len(h4)} x 4H | {len(m5)} x 5m | "
          f"{period_days:.0f} days\n")

    runs = [
        ("baseline (SMA20,t2,no RSI)",  20, 2, "off"),
        ("+RSI>50",                     20, 2, "above_50"),
        ("+loosen zones (t1)",          20, 1, "above_50"),
        ("FULL (SMA50,t1,RSI>50)",      50, 1, "above_50"),
        ("FULL + recovery RSI",         50, 1, "recovery"),
    ]

    hdr = (f"{'Run':<32} {'Net%':>7} {'Trades':>6} {'/day':>5} {'WR':>6} "
           f"{'AvgW':>6} {'AvgL':>6} {'Ztch':>5} {'Conf':>5} {'Ent':>4}")
    print(hdr)
    print("-" * len(hdr))

    results = []
    for label, sma, t, rsi in runs:
        r = run_backtest(h1, h4, m5, "5m", sma, t, rsi)
        results.append((label, r))
        d = r["diag"]
        print(f"{label:<32} {r['net_pct']:>+6.2f}% {r['n']:>6} "
              f"{r['per_day']:>5.2f} {r['wr']:>5.1f}% "
              f"{r['avg_win']:>+5.2f}% {r['avg_loss']:>+5.2f}% "
              f"{d['zone_touches']:>5} {d['ltf_confirms']:>5} {d['entries']:>4}")

    best = max(results, key=lambda x: x[1]["net_pct"])
    print(f"\nBest run: {best[0]} ({best[1]['net_pct']:+.2f}%)")
    print("\n--- Trade log: FULL (SMA50,t1,RSI>50) ---")
    for n, t in enumerate(results[3][1]["trades"], 1):
        print(f"  #{n:<3} {t['out']:<4} {t['pnl']:+.2f}%")

if __name__ == "__main__":
    main()
