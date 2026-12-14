import requests
import time
from datetime import datetime, timezone

SYMBOL = "XAUUSD"
REST = "https://api.gateio.ws/api/v4"
STARTING_CAPITAL = 10.0
FEE_RATE = 0.0002  # FIXED: 0.02% per side (realistic CFD fee)

SMA_LEN_1H = 20      
SNR_LOOKBACK = 100   
SNR_SWING_WIN = 3
SNR_CLUSTER_TOL = 0.005
SNR_MIN_TOUCHES = 2  
TOUCH_TOL_UP = 0.003
TOUCH_TOL_DOWN = 0.008

TP_PIPS = 30
SL_PIPS = 15
PIP_VALUE = 0.10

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
        r = requests.get(f"{REST}/tradfi/symbols/{symbol}/klines", params={"kline_type": kline_type, "limit": req_limit, "end_time": end_time}, timeout=20)
        if r.status_code != 200: break
        rows = r.json().get("data", {}).get("list", [])
        if not rows: break
        batch = [{"t": int(x["t"]), "o": float(x["o"]), "h": float(x["h"]), "l": float(x["l"]), "c": float(x["c"])} for x in rows]
        batch.sort(key=lambda x: x["t"])
        out = batch + out
        end_time = batch[0]["t"] - 1
        time.sleep(0.1)
    return out

def compute_sma(candles, n):
    if len(candles) < n: return None
    return sum(c["c"] for c in candles[-n:]) / n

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
        if clusters and abs(s - clusters[-1][-1]) / clusters[-1][-1] <= SNR_CLUSTER_TOL: clusters[-1].append(s)
        else: clusters.append([s])
    return [sum(c)/len(c) for c in clusters if len(c) >= 2]

def is_bullish_confirm(c, prev, zone):
    if not (c["l"] <= zone * (1 + TOUCH_TOL_UP) and c["l"] >= zone * (1 - TOUCH_TOL_DOWN)): return False
    if c["c"] <= c["o"]: return False
    body = abs(c["c"] - c["o"])
    lower_wick = min(c["o"], c["c"]) - c["l"]
    return (lower_wick >= body * 0.5 or (prev is not None and c["c"] > prev["h"] and c["o"] <= prev["c"]))

def is_bearish_confirm(c, prev, zone):
    if not (c["h"] >= zone * (1 - TOUCH_TOL_DOWN) and c["h"] <= zone * (1 + TOUCH_TOL_UP)): return False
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
        
        block_5m = [c for c in m5 if c["t"] >= ts and c["t"] < ts + 3600]

        # Check trade management on 5m candles sequentially
        if in_trade:
            for c5 in block_5m:
                if direction == "long":
                    if c5["l"] <= sl:
                        loss_pct = ((sl - entry) / entry) * 100
                        capital *= (1 + (loss_pct/100) - (2*FEE_RATE))
                        trades.append({"out": "SL"})
                        in_trade = False
                        break
                    elif c5["h"] >= tp:
                        gain_pct = ((tp - entry) / entry) * 100
                        capital *= (1 + (gain_pct/100) - (2*FEE_RATE))
                        trades.append({"out": "TP"})
                        in_trade = False
                        break
                elif direction == "short":
                    if c5["h"] >= sl:
                        loss_pct = ((entry - sl) / entry) * 100
                        capital *= (1 + (loss_pct/100) - (2*FEE_RATE))
                        trades.append({"out": "SL"})
                        in_trade = False
                        break
                    elif c5["l"] <= tp:
                        gain_pct = ((entry - tp) / entry) * 100
                        capital *= (1 + (gain_pct/100) - (2*FEE_RATE))
                        trades.append({"out": "TP"})
                        in_trade = False
                        break
            if in_trade: continue
            # If just closed, don't open another in same hour
            last_trade_ts = ts
            continue

        # Cooldown: only 1 trade per 4H block
        if ts - last_trade_ts < 4 * 3600:
            continue

        # --- LONGS ---
        if current_h1["c"] > sma20:
            for sup in supports:
                if any(c["l"] <= sup * (1 + TOUCH_TOL_UP) and c["l"] >= sup * (1 - TOUCH_TOL_DOWN) for c in block_5m):
                    for j, c5 in enumerate(block_5m):
                        if is_bullish_confirm(c5, block_5m[j-1] if j>0 else None, sup):
                            entry = c5["c"]
                            sl = entry - (SL_PIPS * PIP_VALUE)
                            tp = entry + (TP_PIPS * PIP_VALUE)
                            in_trade = True
                            direction = "long"
                            break
                    if in_trade: break

        # --- SHORTS ---
        if not in_trade and current_h1["c"] < sma20:
            for res in resistances:
                if any(c["h"] >= res * (1 - TOUCH_TOL_DOWN) and c["h"] <= res * (1 + TOUCH_TOL_UP) for c in block_5m):
                    for j, c5 in enumerate(block_5m):
                        if is_bearish_confirm(c5, block_5m[j-1] if j>0 else None, res):
                            entry = c5["c"]
                            sl = entry + (SL_PIPS * PIP_VALUE)
                            tp = entry - (TP_PIPS * PIP_VALUE)
                            in_trade = True
                            direction = "short"
                            break
                    if in_trade: break

    wins = len([t for t in trades if t["out"] == "TP"])
    losses = len([t for t in trades if t["out"] == "SL"])
    
    print("\n=== BACKTEST RESULTS (FIXED FEES + 5M SL/TP CHECK) ===")
    print(f"Total Trades: {len(trades)}")
    print(f"Wins: {wins} | Losses: {losses}")
    if len(trades) > 0: print(f"Win Rate: {(wins/len(trades))*100:.2f}%")
    print(f"Final Balance: ${capital:.2f}")
    print(f"Net Profit: {((capital - STARTING_CAPITAL) / STARTING_CAPITAL) * 100:.2f}%")

if __name__ == "__main__":
    run_backtest()
