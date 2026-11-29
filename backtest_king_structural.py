"""
King's Strategy — Structural Filter Test (XAUUSD CFD, Gate.io TradFi)
Runs: baseline | R:R only | Age only | FULL | STRICT
"""

import json, os, time, requests
from datetime import datetime, timezone

# ================= CONFIG =================
SYMBOL = "XAUUSD"
REST = "https://api.gateio.ws/api/v4"
CACHE_DIR = "cache_cfd_fractal"

START_EQUITY = 10.0
FEE_PCT = 0.0005

SMA_LEN_4H = 20
SMA_LEN_1H = 20   # baseline winner — unchanged

SNR_LOOKBACK = 100
SNR_SWING_WIN = 3
SNR_CLUSTER_TOL = 0.005
SNR_MIN_TOUCHES = 2   # baseline winner — unchanged
TOUCH_TOL_UP = 0.003
TOUCH_TOL_DOWN = 0.008

SL_BUFFER_PCT = 0.001
FALLBACK_RR = 3.0      # only used if no resistance above entry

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

# ================= ZONES (with global idx for age) =================
def detect_zones(candles, start_idx, side, min_touches):
    """Return [{"price": X, "first_idx": global, "last_idx": global}]."""
    key = "l" if side == "low" else "h"
    n = len(candles) - start_idx
    vals = [candles[start_idx + k][key] for k in range(n)]
    w = SNR_SWING_WIN
    swings = []
    for local_i in range(w, n - w):
        win = vals[local_i - w: local_i + w + 1]
        if side == "low" and vals[local_i] == min(win):
            swings.append((local_i, vals[local_i]))
        elif side == "high" and vals[local_i] == max(win):
            swings.append((local_i, vals[local_i]))
    if not swings:
        return []
    swings.sort(key=lambda x: x[1])
    clusters = []
    for li, v in swings:
        if clusters and abs(v - clusters[-1][-1][1]) / clusters[-1][-1][1] <= SNR_CLUSTER_TOL:
            clusters[-1].append((li, v))
        else:
            clusters.append([(li, v)])
    out = []
    for cl in clusters:
        if len(cl) < min_touches:
            continue
        out.append({
            "price": sum(v for _, v in cl) / len(cl),
            "first_idx": start_idx + min(li for li, _ in cl),
            "last_idx":  start_idx + max(li for li, _ in cl),
        })
    return out

# ================= TREND / CONFIRM =================
def get_1h_trend(h1, idx, n):
    if idx + 1 < n:
        return None
    closes = [h1[j]["c"] for j in range(idx - n + 1, idx + 1)]
    return "up" if closes[-1] > sum(closes) / n else "down"

def is_bullish_confirm(c, prev, zone):
    if not (c["l"] <= zone * (1 + TOUCH_TOL_UP)
            and c["l"] >= zone * (1 - TOUCH_TOL_DOWN)):
        return False
    if c["c"] <= c["o"]:
        return False
    body = abs(c["c"] - c["o"])
    lower_wick = min(c["o"], c["c"]) - c["l"]
    return (lower_wick >= body * 0.5
            or (prev is not None and c["c"] > prev["h"] and c["o"] <= prev["c"]))

def is_bearish_confirm(c, prev, zone):
    if not (c["h"] >= zone * (1 + TOUCH_TOL_UP)
            and c["h"] <= zone * (1 + TOUCH_TOL_DOWN)):
        return False
    if c["c"] >= c["o"]:
        return False
    body = abs(c["c"] - c["o"])
    upper_wick = c["h"] - max(c["o"], c["c"])
    return (upper_wick >= body * 0.5
            or (prev is not None and c["c"] < prev["l"] and c["o"] >= prev["c"]))

def scan_ltf(ltf_by_hour, start_ts, zone, direction, max_hours=2):
    for h in range(max_hours):
        prev = None
        for c in ltf_by_hour.get(start_ts + h * 3600, []):
            hit = is_bullish_confirm(c, prev, zone) if direction == "long" \
                  else is_bearish_confirm(c, prev, zone)
            if hit:
                return c["c"]
            prev = c
    return None

# ================= BACKTEST =================
def run_backtest(h1, h4, ltf, sma_1h, min_rr, min_zone_age):
    equity = START_EQUITY
    pos = None
    trades = []
    d = {"ztch": 0, "age_rej": 0, "conf": 0, "rr_rej": 0, "ent": 0}

    ltf_by_hour = {}
    for c in ltf:
        ltf_by_hour.setdefault((c["t"] // 3600) * 3600, []).append(c)
    for v in ltf_by_hour.values():
        v.sort(key=lambda x: x["t"])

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

        trend = get_1h_trend(h1, i, sma_1h)
        if trend is None:
            continue

        supports = detect_zones(h1, i - SNR_LOOKBACK, "low", SNR_MIN_TOUCHES)
        resistances = detect_zones(h1, i - SNR_LOOKBACK, "high", SNR_MIN_TOUCHES)

        # LONG
        if trend == "up":
            for sup in supports:
                if not (c["l"] <= sup["price"] * (1 + TOUCH_TOL_UP)
                        and c["l"] >= sup["price"] * (1 - TOUCH_TOL_DOWN)):
                    continue
                if min_zone_age > 0 and (i - sup["first_idx"]) < min_zone_age:
                    d["age_rej"] += 1
                    continue
                d["ztch"] += 1
                entry = scan_ltf(ltf_by_hour, ts, sup["price"], "long")
                if entry is None:
                    continue
                d["conf"] += 1
                sl = sup["price"] * (1 - SL_BUFFER_PCT)
                if sl >= entry:
                    continue
                above = [r["price"] for r in resistances if r["price"] > entry]
                if above:
                    tp = min(above)
                else:
                    tp = entry + (entry - sl) * max(FALLBACK_RR, min_rr + 0.5)
                if tp <= entry:
                    continue
                if min_rr > 0 and (tp - entry) / (entry - sl) < min_rr:
                    d["rr_rej"] += 1
                    continue
                pos = {"dir": "long", "entry": entry, "sl": sl, "tp": tp}
                d["ent"] += 1
                break

        # SHORT
        if pos is None and trend == "down":
            for res in resistances:
                if not (c["h"] >= res["price"] * (1 + TOUCH_TOL_UP)
                        and c["h"] <= res["price"] * (1 + TOUCH_TOL_DOWN)):
                    continue
                if min_zone_age > 0 and (i - res["first_idx"]) < min_zone_age:
                    d["age_rej"] += 1
                    continue
                d["ztch"] += 1
                entry = scan_ltf(ltf_by_hour, ts, res["price"], "short")
                if entry is None:
                    continue
                d["conf"] += 1
                sl = res["price"] * (1 + SL_BUFFER_PCT)
                if sl <= entry:
                    continue
                below = [s["price"] for s in supports if s["price"] < entry]
                if below:
                    tp = max(below)
                else:
                    tp = entry - (sl - entry) * max(FALLBACK_RR, min_rr + 0.5)
                if tp >= entry:
                    continue
                if min_rr > 0 and (entry - tp) / (sl - entry) < min_rr:
                    d["rr_rej"] += 1
                    continue
                pos = {"dir": "short", "entry": entry, "sl": sl, "tp": tp}
                d["ent"] += 1
                break

    if pos is not None:
        last = h1[-1]["c"]
        pnl = ((last - pos["entry"]) / pos["entry"] * 100) if pos["dir"] == "long" \
              else ((pos["entry"] - last) / pos["entry"] * 100)
        equity *= 1 + pnl/100 - 2*FEE_PCT
        trades.append({"out": "END", "pnl": pnl - 2*FEE_PCT*100})

    wins = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] <= 0]
    days = (h1[-1]["t"] - h1[0]["t"]) / 86400
    return {
        "equity": equity,
        "net_pct": (equity / START_EQUITY - 1) * 100,
        "trades": trades,
        "n": len(trades),
        "wr": len(wins) / len(trades) * 100 if trades else 0,
        "avg_win": sum(t["pnl"] for t in wins) / len(wins) if wins else 0,
        "avg_loss": sum(t["pnl"] for t in losses) / len(losses) if losses else 0,
        "per_day": len(trades) / days if days else 0,
        "diag": d,
    }

# ================= MAIN =================
def main():
    print(f"Fetching {SYMBOL} CFD...")
    h1 = fetch_tradfi_klines(SYMBOL, "1h", H1_COUNT, "h1.json")
    h4 = fetch_tradfi_klines(SYMBOL, "4h", H4_COUNT, "h4.json")
    m5 = fetch_tradfi_klines(SYMBOL, "5m", LTF_COUNT["5m"], "m5.json")
    days = (h1[-1]["t"] - h1[0]["t"]) / 86400
    print(f"\n{len(h1)} x 1H | {len(h4)} x 4H | {len(m5)} x 5m | {days:.0f} days\n")

    runs = [
        ("baseline (no structural filters)", 0.0,  0),
        ("+R:R 2.5",                          2.5,  0),
        ("+Zone Age 10",                      0.0, 10),
        ("FULL (R:R 2.5 + Age 10)",           2.5, 10),
        ("STRICT (R:R 3.0 + Age 20)",         3.0, 20),
    ]

    hdr = (f"{'Run':<32} {'Net%':>7} {'Trades':>6} {'/day':>5} {'WR':>6} "
           f"{'AvgW':>6} {'AvgL':>6} {'Ztch':>5} {'Conf':>5} {'RRrej':>6} {'AgeRej':>6} {'Ent':>4}")
    print(hdr); print("-" * len(hdr))

    results = []
    for label, rr, age in runs:
        r = run_backtest(h1, h4, m5, SMA_LEN_1H, rr, age)
        results.append((label, r))
        d = r["diag"]
        print(f"{label:<32} {r['net_pct']:>+6.2f}% {r['n']:>6} "
              f"{r['per_day']:>5.2f} {r['wr']:>5.1f}% "
              f"{r['avg_win']:>+5.2f}% {r['avg_loss']:>+5.2f}% "
              f"{d['ztch']:>5} {d['conf']:>5} {d['rr_rej']:>6} {d['age_rej']:>6} {d['ent']:>4}")

    print("\n--- Trade log: FULL (R:R 2.5 + Age 10) ---")
    for n, t in enumerate(results[3][1]["trades"], 1):
        print(f"  #{n:<3} {t['out']:<4} {t['pnl']:+.2f}%")

    # R:R distribution on baseline winners (diagnostic)
    print("\n--- Baseline R:R distribution (winners) ---")
    bw = [t["pnl"] for t in results[0][1]["trades"] if t["pnl"] > 0]
    for lo, hi in [(0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 10)]:
        cnt = sum(1 for p in bw if lo <= p < hi)
        print(f"  {lo:.1f}% - {hi:.1f}%: {cnt} winners")

if __name__ == "__main__":
    main()
