import requests
import time
from datetime import datetime, timezone

SYMBOL = "XAUUSD"
REST = "https://api.gateio.ws/api/v4"
STARTING_CAPITAL = 10.0
FEE_RATE = 0.0002  # 0.02% per side

SMA_LEN_1H = 20
SNR_LOOKBACK = 100
SNR_SWING_WIN = 3
SNR_CLUSTER_TOL = 0.005
SNR_MIN_TOUCHES = 2
TOUCH_TOL_UP = 0.003
TOUCH_TOL_DOWN = 0.008

# Fixed Pip Scalp (The winning fix)
TP_PIPS = 100
SL_PIPS = 50
PIP_VALUE = 0.10

# News Blackout
NFP_DATES = [
    "2024-09-06", "2024-10-04", "2024-11-01", "2024-12-06",
    "2025-01-03", "2025-02-07", "2025-03-07", "2025-04-04",
    "2025-05-02", "2025-06-06", "2025-07-04", "2025-08-01",
    "2025-09-05", "2025-10-03", "2025-11-07", "2025-12-05",
]
FOMC_DATES = [
    "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12",
    "2024-07-31", "2024-09-18", "2024-11-07", "2024-12-18",
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18",
    "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10",
]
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

def compute_sma(candles, n):
    if len(candles) < n: return None
    return sum(c["c"] for c in candles[-n:]) / n

def get_swings(candles, side, w=SNR_SWING_WIN):
    key = "l" if side == "low" else "h"
    vals = [c[key] for c in candles]
    swings = []
    for i in range(w, len(vals) - w):
        win = vals[i-w:i+w+1]
        if side == "low" and vals[i] == min(win):
            swings.append((i, vals[i]))
        elif side == "high" and vals[i] == max(win):
            swings.append((i, vals[i]))
    return swings

# 1. SNR Zones (Double/Triple Tops & Bottoms)
def detect_zones(candles, side):
    swings = [v for _, v in get_swings(candles, side)]
    if not swings: return []
    swings.sort()
    clusters = []
    for s in swings:
        if clusters and abs(s - clusters[-1][-1]) / clusters[-1][-1] <= SNR_CLUSTER_TOL:
            clusters[-1].append(s)
        else:
            clusters.append([s])
    return [sum(c)/len(c) for c in clusters if len(c) >= SNR_MIN_TOUCHES]

# 2. Head & Shoulders (Bearish) / Inverse H&S (Bullish)
def detect_hs(candles):
    peaks = get_swings(candles, "high")
    if len(peaks) < 3: return None
    p1, p2, p3 = peaks[-3], peaks[-2], peaks[-1]
    # Head higher than shoulders, shoulders roughly equal
    if p2[1] > p1[1] and p2[1] > p3[1]:
        if abs(p1[1] - p3[1]) / p1[1] <= 0.012:
            return p1[1]  # neckline approx
    return None

def detect_ihs(candles):
    troughs = get_swings(candles, "low")
    if len(troughs) < 3: return None
    t1, t2, t3 = troughs[-3], troughs[-2], troughs[-1]
    if t2[1] < t1[1] and t2[1] < t3[1]:
        if abs(t1[1] - t3[1]) / t1[1] <= 0.012:
            return t1[1]
    return None

# 3. Trendlines (3 higher lows / 3 lower highs)
def detect_trendline(candles, side):
    swings = get_swings(candles, side)
    if len(swings) < 3: return None
    s1, s2, s3 = swings[-3], swings[-2], swings[-1]
    if side == "low":
        if s2[1] > s1[1] and s3[1] > s2[1]:
            slope = (s3[1] - s2[1]) / max(1, (s3[0] - s2[0]))
            proj = s3[1] + slope * (len(candles) - 1 - s3[0])
            return proj
    else:
        if s2[1] < s1[1] and s3[1] < s2[1]:
            slope = (s3[1] - s2[1]) / max(1, (s3[0] - s2[0]))
            proj = s3[1] + slope * (len(candles) - 1 - s3[0])
            return proj
    return None

# 4. Wedge / Triangle / Channel compression
def detect_channel_or_wedge(candles):
    peaks = get_swings(candles, "high")
    troughs = get_swings(candles, "low")
    if len(peaks) < 2 or len(troughs) < 2: return None
    h1, h2 = peaks[-2][1], peaks[-1][1]
    l1, l2 = troughs[-2][1], troughs[-1][1]
    # Ascending / Descending / Symmetrical compression or channel
    high_slope = h2 - h1
    low_slope = l2 - l1
    # Symmetrical triangle / wedge: highs falling, lows rising
    if high_slope < 0 and low_slope > 0:
        mid = (h2 + l2) / 2
        return ("triangle", mid)
    # Rising wedge: both rising but lows steeper
    if high_slope > 0 and low_slope > 0:
        mid = (h2 + l2) / 2
        return ("rising_wedge", mid)
    # Falling wedge
    if high_slope < 0 and low_slope < 0:
        mid = (h2 + l2) / 2
        return ("falling_wedge", mid)
    return None

def is_bullish_confirm(c, prev, level):
    if not (c["l"] <= level * (1 + TOUCH_TOL_UP) and c["l"] >= level * (1 - TOUCH_TOL_DOWN)): return False
    if c["c"] <= c["o"]: return False
    body = abs(c["c"] - c["o"])
    lower_wick = min(c["o"], c["c"]) - c["l"]
    return (lower_wick >= body * 0.5 or (prev is not None and c["c"] > prev["h"] and c["o"] <= prev["c"]))

def is_bearish_confirm(c, prev, level):
    if not (c["h"] >= level * (1 - TOUCH_TOL_DOWN) and c["h"] <= level * (1 + TOUCH_TOL_UP)): return False
    if c["c"] >= c["o"]: return False
    body = abs(c["c"] - c["o"])
    upper_wick = c["h"] - max(c["o"], c["c"])
    return (upper_wick >= body * 0.5 or (prev is not None and c["c"] < prev["l"] and c["o"] >= prev["c"]))

def run_backtest():
    print("Fetching data...")
    h1 = fetch_tradfi(SYMBOL, "1h", 4000)
    m5 = fetch_tradfi(SYMBOL, "5m", 48000)

    capital = STARTING_CAPITAL
    in_trade = False
    direction = None
    entry = 0
    sl = 0
    tp = 0
    trades = []
    last_trade_ts = 0

    for i in range(SNR_LOOKBACK, len(h1)):
        current_h1 = h1[i]
        ts = current_h1["t"]

        if is_news_window(ts): continue

        sma20 = compute_sma(h1[:i], SMA_LEN_1H)
        if sma20 is None: continue

        h1_window = h1[i - SNR_LOOKBACK:i]
        supports = detect_zones(h1_window, "low")
        resistances = detect_zones(h1_window, "high")
        hs_neck = detect_hs(h1_window)
        ihs_neck = detect_ihs(h1_window)
        tl_low = detect_trendline(h1_window, "low")
        tl_high = detect_trendline(h1_window, "high")
        ch = detect_channel_or_wedge(h1_window)

        block_5m = [c for c in m5 if c["t"] >= ts and c["t"] < ts + 3600]

        # Manage trade
        if in_trade:
            for c5 in block_5m:
                if direction == "long":
                    if c5["l"] <= sl:
                        loss_pct = ((sl - entry) / entry) * 100
                        capital *= (1 + (loss_pct/100) - (2*FEE_RATE))
                        trades.append("SL")
                        in_trade = False; break
                    elif c5["h"] >= tp:
                        gain_pct = ((tp - entry) / entry) * 100
                        capital *= (1 + (gain_pct/100) - (2*FEE_RATE))
                        trades.append("TP")
                        in_trade = False; break
                elif direction == "short":
                    if c5["h"] >= sl:
                        loss_pct = ((entry - sl) / entry) * 100
                        capital *= (1 + (loss_pct/100) - (2*FEE_RATE))
                        trades.append("SL")
                        in_trade = False; break
                    elif c5["l"] <= tp:
                        gain_pct = ((entry - tp) / entry) * 100
                        capital *= (1 + (gain_pct/100) - (2*FEE_RATE))
                        trades.append("TP")
                        in_trade = False; break
            if in_trade: continue
            last_trade_ts = ts
            continue

        if ts - last_trade_ts < 4 * 3600:
            continue

        # Build Bullish levels
        bull_levels = []
        if current_h1["c"] > sma20:
            bull_levels.extend(supports)
            if ihs_neck: bull_levels.append(ihs_neck)
            if tl_low: bull_levels.append(tl_low)
            if ch and ch[0] in ("falling_wedge", "triangle"):
                bull_levels.append(ch[1])

        bear_levels = []
        if current_h1["c"] < sma20:
            bear_levels.extend(resistances)
            if hs_neck: bear_levels.append(hs_neck)
            if tl_high: bear_levels.append(tl_high)
            if ch and ch[0] in ("rising_wedge", "triangle"):
                bear_levels.append(ch[1])

        # Trigger Long
        for lvl in bull_levels:
            if any(c["l"] <= lvl * (1 + TOUCH_TOL_UP) and c["l"] >= lvl * (1 - TOUCH_TOL_DOWN) for c in block_5m):
                for j, c5 in enumerate(block_5m):
                    if is_bullish_confirm(c5, block_5m[j-1] if j>0 else None, lvl):
                        entry = c5["c"]
                        sl = entry - (SL_PIPS * PIP_VALUE)
                        tp = entry + (TP_PIPS * PIP_VALUE)
                        in_trade = True; direction = "long"
                        break
                if in_trade: break

        # Trigger Short
        if not in_trade:
            for lvl in bear_levels:
                if any(c["h"] >= lvl * (1 - TOUCH_TOL_DOWN) and c["h"] <= lvl * (1 + TOUCH_TOL_UP) for c in block_5m):
                    for j, c5 in enumerate(block_5m):
                        if is_bearish_confirm(c5, block_5m[j-1] if j>0 else None, lvl):
                            entry = c5["c"]
                            sl = entry + (SL_PIPS * PIP_VALUE)
                            tp = entry - (TP_PIPS * PIP_VALUE)
                            in_trade = True; direction = "short"
                            break
                    if in_trade: break

    wins = len([t for t in trades if t == "TP"])
    losses = len([t for t in trades if t == "SL"])
    print("\n=== RESULTS (ALL PATTERNS + TRENDLINES + 100/50 PIPS) ===")
    print(f"Total Trades: {len(trades)}")
    print(f"Wins: {wins} | Losses: {losses}")
    if len(trades) > 0: print(f"Win Rate: {(wins/len(trades))*100:.2f}%")
    print(f"Final Balance: ${capital:.2f}")
    print(f"Net Profit: {((capital - STARTING_CAPITAL) / STARTING_CAPITAL) * 100:.2f}%")

if __name__ == "__main__":
    run_backtest()
