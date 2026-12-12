import requests
import time
from datetime import datetime, timezone

SYMBOL = "XAUUSD"
REST = "https://api.gateio.ws/api/v4"
STARTING_CAPITAL = 10.0
FEE_RATE = 0.001

# KING'S RULES: Patterns on 1H, Trigger on 5m
SMA_LEN_1H = 20      # 1H Trend Filter (Macro)
SNR_LOOKBACK = 100   # 1H Lookback for patterns
SNR_SWING_WIN = 3
SNR_CLUSTER_TOL = 0.005
SNR_MIN_TOUCHES = 2  # Double Top / Double Bottom
TOUCH_TOL_UP = 0.003
TOUCH_TOL_DOWN = 0.008
SL_BUFFER_PCT = 0.001
FIXED_TP_PIPS = 30    
MIN_RR = 2.0 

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
    print(f"Fetching {limit} {kline_type} candles...")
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
    # KING'S RULE: Double Top / Double Bottom (2 touches)
    return [sum(c)/len(c) for c in clusters if len(c) == SNR_MIN_TOUCHES]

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
    h1 = fetch_tradfi(SYMBOL, "1h", 4000)
    m5 = fetch_tradfi(SYMBOL, "5m", 48000)

    if not h1 or not m5:
        print("Data fetch failed.")
        return

    print(f"Period: {datetime.fromtimestamp(h1[0]['t'], tz=timezone.utc).strftime('%Y-%m-%d')} to {datetime.fromtimestamp(h1[-1]['t'], tz=timezone.utc).strftime('%Y-%m-%d')}")

    capital = STARTING_CAPITAL
    in_trade = False
    direction = None
    entry = 0
    sl = 0
    tp = 0
    trades = []

    for i in range(SNR_LOOKBACK, len(h1)):
        current_h1 = h1[i]
        ts = current_h1["t"]

        if in_trade:
            if direction == "long":
                if current_h1["l"] <= sl:
                    loss_pct = ((sl - entry) / entry) * 100
                    capital *= (1 + (loss_pct/100) - (2*FEE_RATE))
                    trades.append({"out": "SL", "pnl": loss_pct - (2*FEE_RATE*100)})
                    in_trade = False
                elif current_h1["h"] >= tp:
                    gain_pct = ((tp - entry) / entry) * 100
                    capital *= (1 + (gain_pct/100) - (2*FEE_RATE))
                    trades.append({"out": "TP", "pnl": gain_pct - (2*FEE_RATE*100)})
                    in_trade = False
            elif direction == "short":
                if current_h1["h"] >= sl:
                    loss_pct = ((entry - sl) / entry) * 100
                    capital *= (1 + (loss_pct/100) - (2*FEE_RATE))
                    trades.append({"out": "SL", "pnl": loss_pct - (2*FEE_RATE*100)})
                    in_trade = False
                elif current_h1["l"] <= tp:
                    gain_pct = ((entry - tp) / entry) * 100
                    capital *= (1 + (gain_pct/100) - (2*FEE_RATE))
                    trades.append({"out": "TP", "pnl": gain_pct - (2*FEE_RATE*100)})
                    in_trade = False
            if in_trade: continue

        if is_news_window(ts):
            continue

        # 1. Get 1H Trend (Macro)
        sma20 = compute_sma(h1[:i], SMA_LEN_1H)
        if sma20 is None: continue

        # 2. Map 1H Patterns (Double Tops/Bottoms)
        h1_window = h1[i - SNR_LOOKBACK:i]
        supports = detect_zones(h1_window, "low")
        resistances = detect_zones(h1_window, "high")

        block_5m = [c for c in m5 if c["t"] >= ts and c["t"] < ts + 3600]

        # Longs (Double Bottom + 1H Uptrend)
        if current_h1["c"] > sma20:
            for sup in supports:
                if any(c["l"] <= sup * (1 + TOUCH_TOL_UP) and c["l"] >= sup * (1 - TOUCH_TOL_DOWN) for c in block_5m):
                    for j, c5 in enumerate(block_5m):
                        prev5 = block_5m[j-1] if j > 0 else None
                        if is_bullish_confirm(c5, prev5, sup):
                            entry = c5["c"]
                            sl = sup * (1 - SL_BUFFER_PCT)
                            if sl >= entry: continue
                            
                            above = [r for r in resistances if r > entry]
                            tp = min(above) if above else entry + (FIXED_TP_PIPS * 0.10)
                            
                            rr = (tp - entry) / (entry - sl)
                            if rr < MIN_RR: continue
                                
                            in_trade = True; direction = "long"
                            break
                    if in_trade: break

        # Shorts (Double Top + 1H Downtrend)
        if not in_trade and current_h1["c"] < sma20:
            for res in resistances:
                if any(c["h"] >= res * (1 - TOUCH_TOL_DOWN) and c["h"] <= res * (1 + TOUCH_TOL_UP) for c in block_5m):
                    for j, c5 in enumerate(block_5m):
                        prev5 = block_5m[j-1] if j > 0 else None
                        if is_bearish_confirm(c5, prev5, res):
                            entry = c5["c"]
                            sl = res * (1 + SL_BUFFER_PCT)
                            if sl <= entry: continue
                            
                            below = [s for s in supports if s < entry]
                            tp = max(below) if below else entry - (FIXED_TP_PIPS * 0.10)
                            
                            rr = (entry - tp) / (sl - entry)
                            if rr < MIN_RR: continue
                                
                            in_trade = True; direction = "short"
                            break
                    if in_trade: break

    if in_trade:
        last_price = h1[-1]["c"]
        pnl = ((last_price - entry) / entry * 100) if direction == "long" else ((entry - last_price) / entry * 100)
        capital *= (1 + (pnl/100) - (2*FEE_RATE))
        trades.append({"out": "END", "pnl": pnl - (2*FEE_RATE*100)})

    wins = len([t for t in trades if t["out"] == "TP"])
    losses = len([t for t in trades if t["out"] == "SL"])
    total = len(trades)

    print("\n=== BACKTEST RESULTS (1H PATTERNS + 5M ENTRY) ===")
    print(f"Total Trades: {total}")
    print(f"Wins: {wins} | Losses: {losses}")
    if total > 0:
        print(f"Win Rate: {(wins/total)*100:.2f}%")
    print(f"Final Balance: ${capital:.2f}")
    print(f"Net Profit: {((capital - STARTING_CAPITAL) / STARTING_CAPITAL) * 100:.2f}%")

if __name__ == "__main__":
    run_backtest()
