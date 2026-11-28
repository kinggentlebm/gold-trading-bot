"""
Sniper MTF Backtest — Gate.io spot (PAXG_USDT)
Stack: D1 SMA50 trend filter -> 1H zone touch -> 15m rejection confirmation
Runs 2x2 matrix: filter on/off x 15m confirm on/off
"""

import json, os, time, requests
from datetime import datetime, timezone

# ================= CONFIG =================
CURRENCY_PAIR = "PAXG_USDT"
REST = "https://api.gateio.ws/api/v4"
CACHE_DIR = "cache"

START_EQUITY      = 10.0
POSITION_FRACTION = 0.99      # of equity deployed across all 3 layers
FEE_PCT           = 0.001     # 0.10% per side (adjust to your VIP tier)

LAYER_SIZES = [0.10, 0.30, 0.60]
L2_DROP, L3_DROP = 0.010, 0.020
TP_PCT,  SL_PCT  = 0.030, 0.020

DAILY_SMA_LEN = 50

# Zone detection
SNR_LOOKBACK    = 100
SNR_SWING_WIN   = 3
SNR_CLUSTER_TOL = 0.005
SNR_MIN_TOUCHES = 2
TOUCH_TOL_UP    = 0.005
TOUCH_TOL_DOWN  = 0.015

H1_COUNT = 2000     # ~166 days of 1H
D1_COUNT = 300
M15_COUNT = H1_COUNT * 4 + 200

# ================= DATA =================
os.makedirs(CACHE_DIR, exist_ok=True)

def fetch_candles(pair, interval, total, cache_name):
    path = os.path.join(CACHE_DIR, cache_name)
    if os.path.exists(path):
        age = time.time() - os.path.getmtime(path)
        if age < 3600:
            with open(path) as f:
                data = json.load(f)
            if len(data) >= total:
                print(f"  cache hit: {cache_name} ({len(data)} candles)")
                return data

    out, to = [], int(time.time())
    while len(out) < total:
        params = {"currency_pair": pair, "interval": interval,
                  "limit": 1000, "to": to}
        r = requests.get(f"{REST}/spot/candlesticks", params=params, timeout=30)
        r.raise_for_status()
        rows = r.json()
        if not rows:
            break
        batch = []
        for row in rows:
            if len(row) < 8:
                continue
            closed = row[7]
            if isinstance(closed, str):
                closed = closed.lower() == "true"
            if not closed:
                continue
            batch.append({"t": int(row[0]), "c": float(row[2]), "h": float(row[3]),
                          "l": float(row[4]), "o": float(row[5]), "v": float(row[6])})
        if not batch:
            break
        batch.sort(key=lambda x: x["t"])
        out = batch + out
        oldest = batch[0]["t"]
        if oldest >= to:
            break
        to = oldest - 1
        print(f"  fetched {len(out)}/{total} {interval}...")
        time.sleep(0.2)

    dedup = {c["t"]: c for c in out}
    out = [dedup[k] for k in sorted(dedup)]
    with open(path, "w") as f:
        json.dump(out, f)
    return out

# ================= ZONES =================
def detect_zones(candles, side):
    key = "l" if side == "low" else "h"
    vals = [c[key] for c in candles]
    w = SNR_SWING_WIN
    swings = []
    for i in range(w, len(vals) - w):
        win = vals[i-w:i+w+1]
        if (side == "low" and vals[i] == min(win)) or (side == "high" and vals[i] == max(win)):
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

# ================= 15m CONFIRM =================
def confirm_15m(m15_idx, ts, zone, direction):
    """Look for a 15m rejection candle at the zone, within this 1H window."""
    for k in range(4):
        c = m15_idx.get(ts + 900 * k)
        if c is None:
            continue
        if direction == "long":
            if (c["l"] <= zone * (1 + TOUCH_TOL_UP)
                    and c["c"] > zone and c["c"] > c["o"]):
                return True
        else:
            if (c["h"] >= zone * (1 - TOUCH_TOL_UP)
                    and c["c"] < zone and c["c"] < c["o"]):
                return True
    return False

# ================= POSITION MATH =================
def avg_entry(pos):
    num = sum(e["size_frac"] for e in pos["entries"])
    den = sum(e["size_frac"] / e["price"] for e in pos["entries"])
    return num / den

def close_pos(pos, exit_price, equity):
    net = 0.0
    for e in pos["entries"]:
        size = pos["notional"] * e["size_frac"]
        qty = size / e["price"]
        proceeds = qty * exit_price
        net += proceeds - size - (size * FEE_PCT + proceeds * FEE_PCT)
    return equity + net, net

# ================= BACKTEST =================
def run(h1, d1, m15_idx, use_daily, use_15m):
    equity, peak, max_dd = START_EQUITY, START_EQUITY, 0.0
    pos = None
    cycles = []
    st = dict(raw=0, blk_daily=0, blk_15m=0, entries=0,
              tp=0, sl=0, open_end=0, l2=0, l3=0)

    d1_closes = [c["c"] for c in d1]
    d1_ptr = 0
    warmup = SNR_LOOKBACK + 5

    for i in range(warmup, len(h1)):
        c = h1[i]
        ts = c["t"]

        # ---------- MANAGE OPEN ----------
        if pos is not None:
            pos["bars"] += 1
            exited = None

            if pos["dir"] == "long":
                if len(pos["entries"]) == 1:
                    trig = pos["l1_price"] * (1 - L2_DROP)
                    if c["l"] <= trig:
                        pos["entries"].append({"price": trig, "size_frac": LAYER_SIZES[1]})
                        st["l2"] += 1
                if len(pos["entries"]) == 2:
                    trig = pos["l1_price"] * (1 - L3_DROP)
                    if c["l"] <= trig:
                        pos["entries"].append({"price": trig, "size_frac": LAYER_SIZES[2]})
                        st["l3"] += 1
                if len(pos["entries"]) == 3:
                    sl = pos["entries"][2]["price"] * (1 - SL_PCT)
                    if c["l"] <= sl:
                        exited = ("SL", sl)
                if exited is None:
                    tp = avg_entry(pos) * (1 + TP_PCT)
                    if c["h"] >= tp:
                        exited = ("TP", tp)
            else:  # short
                if len(pos["entries"]) == 1:
                    trig = pos["l1_price"] * (1 + L2_DROP)
                    if c["h"] >= trig:
                        pos["entries"].append({"price": trig, "size_frac": LAYER_SIZES[1]})
                        st["l2"] += 1
                if len(pos["entries"]) == 2:
                    trig = pos["l1_price"] * (1 + L3_DROP)
                    if c["h"] >= trig:
                        pos["entries"].append({"price": trig, "size_frac": LAYER_SIZES[2]})
                        st["l3"] += 1
                if len(pos["entries"]) == 3:
                    sl = pos["entries"][2]["price"] * (1 + SL_PCT)
                    if c["h"] >= sl:
                        exited = ("SL", sl)
                if exited is None:
                    tp = avg_entry(pos) * (1 - TP_PCT)
                    if c["l"] <= tp:
                        exited = ("TP", tp)

            if exited:
                tag, px = exited
                equity, net = close_pos(pos, px, equity)
                cycles.append({"out": tag, "net": net, "bars": pos["bars"],
                               "layers": len(pos["entries"])})
                st["tp" if tag == "TP" else "sl"] += 1
                pos = None
                peak = max(peak, equity)
                if peak > 0:
                    max_dd = max(max_dd, (peak - equity) / peak)
            continue

        # ---------- FLAT: LOOK FOR SETUP ----------
        while d1_ptr + 1 < len(d1) and d1[d1_ptr + 1]["t"] + 86400 <= ts:
            d1_ptr += 1

        trend = None
        if d1_ptr + 1 >= DAILY_SMA_LEN:
            closes = d1_closes[d1_ptr + 1 - DAILY_SMA_LEN: d1_ptr + 1]
            sma = sum(closes) / DAILY_SMA_LEN
            trend = "up" if d1_closes[d1_ptr] > sma else "down"

        zl = detect_zones(h1[i - SNR_LOOKBACK:i], "low")
        zs = detect_zones(h1[i - SNR_LOOKBACK:i], "high")

        sig = None
        for z in zl:
            if (z < c["c"]
                    and c["l"] <= z * (1 + TOUCH_TOL_UP)
                    and c["l"] >= z * (1 - TOUCH_TOL_DOWN)
                    and c["c"] > z):
                sig = ("long", z)
                break
        if sig is None:
            for z in zs:
                if (z > c["c"]
                        and c["h"] >= z * (1 - TOUCH_TOL_UP)
                        and c["h"] <= z * (1 + TOUCH_TOL_DOWN)
                        and c["c"] < z):
                    sig = ("short", z)
                    break

        if sig is None:
            continue

        st["raw"] += 1
        direction, zone = sig

        if use_daily:
            if trend is None:
                continue
            if direction == "long" and trend != "up":
                st["blk_daily"] += 1
                continue
            if direction == "short" and trend != "down":
                st["blk_daily"] += 1
                continue

        if use_15m and not confirm_15m(m15_idx, ts, zone, direction):
            st["blk_15m"] += 1
            continue

        pos = {
            "dir": direction,
            "l1_price": c["c"],
            "zone": zone,
            "entries": [{"price": c["c"], "size_frac": LAYER_SIZES[0]}],
            "notional": equity * POSITION_FRACTION,
            "bars": 0,
        }
        st["entries"] += 1

    # close leftover at last price
    if pos is not None:
        equity, net = close_pos(pos, h1[-1]["c"], equity)
        cycles.append({"out": "END", "net": net, "bars": pos["bars"],
                       "layers": len(pos["entries"])})
        st["open_end"] += 1
        peak = max(peak, equity)
        max_dd = max(max_dd, (peak - equity) / peak)

    return {
        "equity": equity,
        "net_pct": (equity / START_EQUITY - 1) * 100,
        "max_dd": max_dd * 100,
        "cycles": cycles,
        "stats": st,
    }

# ================= MAIN =================
def main():
    print(f"Fetching {CURRENCY_PAIR} data from Gate.io...")
    h1 = fetch_candles(CURRENCY_PAIR, "1h", H1_COUNT, "h1.json")
    d1 = fetch_candles(CURRENCY_PAIR, "1d", D1_COUNT, "d1.json")
    m15 = fetch_candles(CURRENCY_PAIR, "15m", M15_COUNT, "m15.json")

    m15_idx = {c["t"]: c for c in m15}

    def fmt(ts):
        return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")

    print(f"\nData: {len(h1)} x 1H | {len(d1)} x D1 | {len(m15)} x 15m")
    print(f"Period: {fmt(h1[0]['t'])} -> {fmt(h1[-1]['t'])}")
    print(f"Params: L2 {L2_DROP*100:.1f}% | L3 {L3_DROP*100:.1f}% | "
          f"TP {TP_PCT*100:.1f}% | SL {SL_PCT*100:.1f}% | fee {FEE_PCT*100:.2f}%\n")

    combos = [
        ("baseline  (no D1, no 15m)", False, False),
        ("D1 filter only",            True,  False),
        ("15m confirm only",          False, True),
        ("SNIPER    (D1 + 15m)",      True,  True),
    ]

    header = f"{'Run':<28} {'Net%':>8} {'Final':>8} {'MaxDD':>7} {'Trades':>7} {'TP':>3} {'SL':>3} {'BlkD1':>6} {'Blk15m':>7}"
    print(header)
    print("-" * len(header))

    results = []
    for label, use_daily, use_15m in combos:
        r = run(h1, d1, m15_idx, use_daily, use_15m)
        results.append((label, r))
        s = r["stats"]
        print(f"{label:<28} {r['net_pct']:>+8.2f} ${r['equity']:>7.2f} "
              f"{r['max_dd']:>6.1f}% {s['entries']:>7} {s['tp']:>3} {s['sl']:>3} "
              f"{s['blk_daily']:>6} {s['blk_15m']:>7}")

    print("\n--- SNIPER trade log ---")
    sniper = results[-1][1]
    for n, cy in enumerate(sniper["cycles"], 1):
        print(f"  #{n:<3} {cy['out']:<4} layers={cy['layers']} "
              f"bars={cy['bars']:<3} net=${cy['net']:+.4f}")

    if sniper["cycles"]:
        wins = [c for c in sniper["cycles"] if c["net"] > 0]
        losses = [c for c in sniper["cycles"] if c["net"] <= 0]
        print(f"\n  Win rate: {len(wins)}/{len(sniper['cycles'])} "
              f"({len(wins)/len(sniper['cycles'])*100:.0f}%)")
        if wins:
            print(f"  Avg win : ${sum(c['net'] for c in wins)/len(wins):+.4f}")
        if losses:
            print(f"  Avg loss: ${sum(c['net'] for c in losses)/len(losses):+.4f}")

if __name__ == "__main__":
    main()
