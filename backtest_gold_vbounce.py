import requests
import time
from datetime import datetime, timezone

SYMBOL = "XAUUSD"
REST = "https://api.gateio.ws/api/v4"

CONTRACT_SIZE = 100.0
MIN_LOT = 0.01
SPREAD_PER_OZ = 0.10
STOP_OUT_LEVEL = 0.50

SMA_LEN_1H = 20
SNR_LOOKBACK = 100
SNR_SWING_WIN = 3
SNR_CLUSTER_TOL = 0.005
SNR_MIN_TOUCHES = 2
TOUCH_TOL_UP = 0.003
TOUCH_TOL_DOWN = 0.008

TP_PIPS = 100
SL_PIPS = 50
PIP_VALUE = 0.10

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
        if clusters and abs(s - clusters[-1][-1]) / clusters[-1][-1] <= SNR_CLUSTER_TOL:
            clusters[-1].append(s)
        else:
            clusters.append([s])
    return [sum(c)/len(c) for c in clusters if len(c) >= SNR_MIN_TOUCHES]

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

def run_scenario(h1, m5, starting_capital, leverage, lot_size):
    oz = lot_size * CONTRACT_SIZE
    spread_cost = SPREAD_PER_OZ * oz

    equity = starting_capital
    peak_equity = equity
    max_dd = 0.0
    trades = []
    last_close_ts = 0
    blown_up = False
    stop_outs = 0
    margin_skips = 0
    in_trade = False
    direction = None
    entry = sl = tp = 0.0
    margin_used = 0.0
    stop_out_price = None

    for i in range(SNR_LOOKBACK, len(h1)):
        if equity <= 0.50:
            blown_up = True
            break

        current_h1 = h1[i]
        ts = current_h1["t"]

        if is_news_window(ts): continue

        # FIX: use previous CLOSED 1H candle for trend, no look-ahead
        prev_h1 = h1[i-1]
        sma20 = compute_sma(h1[:i], SMA_LEN_1H)
        if sma20 is None: continue

        h1_window = h1[i - SNR_LOOKBACK:i]
        supports = detect_zones(h1_window, "low")
        resistances = detect_zones(h1_window, "high")
        block_5m = [c for c in m5 if c["t"] >= ts and c["t"] < ts + 3600]

        # --- Manage open trade on 5m candles ---
        if in_trade:
            for c5 in block_5m:
                if direction == "long":
                    if stop_out_price is not None and c5["l"] <= stop_out_price:
                        loss = equity - (margin_used * STOP_OUT_LEVEL)
                        equity -= max(loss, 0)
                        trades.append({"out": "STOP_OUT", "pnl": -loss})
                        stop_outs += 1
                        in_trade = False
                        last_close_ts = c5["t"]
                        break
                    if c5["l"] <= sl:
                        pnl = (sl - entry) * oz - spread_cost
                        equity += pnl
                        trades.append({"out": "SL", "pnl": pnl})
                        in_trade = False
                        last_close_ts = c5["t"]
                        break
                    elif c5["h"] >= tp:
                        pnl = (tp - entry) * oz - spread_cost
                        equity += pnl
                        trades.append({"out": "TP", "pnl": pnl})
                        in_trade = False
                        last_close_ts = c5["t"]
                        break
                else:
                    if stop_out_price is not None and c5["h"] >= stop_out_price:
                        loss = equity - (margin_used * STOP_OUT_LEVEL)
                        equity -= max(loss, 0)
                        trades.append({"out": "STOP_OUT", "pnl": -loss})
                        stop_outs += 1
                        in_trade = False
                        last_close_ts = c5["t"]
                        break
                    if c5["h"] >= sl:
                        pnl = (entry - sl) * oz - spread_cost
                        equity += pnl
                        trades.append({"out": "SL", "pnl": pnl})
                        in_trade = False
                        last_close_ts = c5["t"]
                        break
                    elif c5["l"] <= tp:
                        pnl = (entry - tp) * oz - spread_cost
                        equity += pnl
                        trades.append({"out": "TP", "pnl": pnl})
                        in_trade = False
                        last_close_ts = c5["t"]
                        break

            if equity > peak_equity: peak_equity = equity
            dd = (peak_equity - equity) / peak_equity * 100 if peak_equity > 0 else 0
            if dd > max_dd: max_dd = dd
            if in_trade: continue
            continue

        if ts - last_close_ts < 4 * 3600:
            continue

        # Margin check using current open price
        price_now = current_h1["o"]
        margin_needed = (price_now * oz) / leverage
        if margin_needed + spread_cost > equity * 0.95:
            margin_skips += 1
            continue

        signal_dir = None
        signal_entry = None
        signal_j = None

        if prev_h1["c"] > sma20:
            for sup in supports:
                if any(c["l"] <= sup * (1 + TOUCH_TOL_UP) and c["l"] >= sup * (1 - TOUCH_TOL_DOWN) for c in block_5m):
                    for j, c5 in enumerate(block_5m):
                        if is_bullish_confirm(c5, block_5m[j-1] if j>0 else None, sup):
                            signal_dir = "long"
                            signal_entry = c5["c"]
                            signal_j = j
                            break
                    if signal_dir: break

        if not signal_dir and prev_h1["c"] < sma20:
            for res in resistances:
                if any(c["h"] >= res * (1 - TOUCH_TOL_DOWN) and c["h"] <= res * (1 + TOUCH_TOL_UP) for c in block_5m):
                    for j, c5 in enumerate(block_5m):
                        if is_bearish_confirm(c5, block_5m[j-1] if j>0 else None, res):
                            signal_dir = "short"
                            signal_entry = c5["c"]
                            signal_j = j
                            break
                    if signal_dir: break

        if signal_dir:
            entry = signal_entry
            margin_used = (entry * oz) / leverage
            if signal_dir == "long":
                sl = entry - (SL_PIPS * PIP_VALUE)
                tp = entry + (TP_PIPS * PIP_VALUE)
                max_loss_before_so = equity - margin_used * STOP_OUT_LEVEL
                stop_out_price = entry - (max_loss_before_so / oz)
            else:
                sl = entry + (SL_PIPS * PIP_VALUE)
                tp = entry - (TP_PIPS * PIP_VALUE)
                max_loss_before_so = equity - margin_used * STOP_OUT_LEVEL
                stop_out_price = entry + (max_loss_before_so / oz)

            # FIX: check remaining same-hour 5m candles immediately
            for k in range(signal_j + 1, len(block_5m)):
                ck = block_5m[k]
                if signal_dir == "long":
                    if ck["l"] <= stop_out_price:
                        loss = equity - (margin_used * STOP_OUT_LEVEL)
                        equity -= max(loss, 0)
                        trades.append({"out": "STOP_OUT", "pnl": -loss})
                        stop_outs += 1
                        in_trade = False
                        last_close_ts = ck["t"]
                        break
                    if ck["l"] <= sl:
                        pnl = (sl - entry) * oz - spread_cost
                        equity += pnl
                        trades.append({"out": "SL", "pnl": pnl})
                        in_trade = False
                        last_close_ts = ck["t"]
                        break
                    elif ck["h"] >= tp:
                        pnl = (tp - entry) * oz - spread_cost
                        equity += pnl
                        trades.append({"out": "TP", "pnl": pnl})
                        in_trade = False
                        last_close_ts = ck["t"]
                        break
                else:
                    if ck["h"] >= stop_out_price:
                        loss = equity - (margin_used * STOP_OUT_LEVEL)
                        equity -= max(loss, 0)
                        trades.append({"out": "STOP_OUT", "pnl": -loss})
                        stop_outs += 1
                        in_trade = False
                        last_close_ts = ck["t"]
                        break
                    if ck["h"] >= sl:
                        pnl = (entry - sl) * oz - spread_cost
                        equity += pnl
                        trades.append({"out": "SL", "pnl": pnl})
                        in_trade = False
                        last_close_ts = ck["t"]
                        break
                    elif ck["l"] <= tp:
                        pnl = (entry - tp) * oz - spread_cost
                        equity += pnl
                        trades.append({"out": "TP", "pnl": pnl})
                        in_trade = False
                        last_close_ts = ck["t"]
                        break

            if in_trade:
                # still open after this hour; will be managed next hours
                pass
            else:
                if equity > peak_equity: peak_equity = equity
                dd = (peak_equity - equity) / peak_equity * 100 if peak_equity > 0 else 0
                if dd > max_dd: max_dd = dd

    wins = sum(1 for t in trades if t["out"] == "TP")
    losses = sum(1 for t in trades if t["out"] == "SL")
    return {
        "capital": starting_capital, "leverage": leverage, "lot": lot_size, "oz": oz,
        "trades": len(trades), "wins": wins, "losses": losses,
        "wr": (wins / len(trades) * 100) if trades else 0,
        "final": equity,
        "return_pct": ((equity - starting_capital) / starting_capital) * 100,
        "max_dd": max_dd, "stop_outs": stop_outs,
        "margin_skips": margin_skips, "blown": blown_up,
    }

def main():
    print("Fetching Gate.io TradFi XAUUSD data...")
    h1 = fetch_tradfi(SYMBOL, "1h", 4000)
    m5 = fetch_tradfi(SYMBOL, "5m", 48000)
    period_days = (h1[-1]["t"] - h1[0]["t"]) / 86400
    print(f"Period: {datetime.fromtimestamp(h1[0]['t'], tz=timezone.utc).strftime('%Y-%m-%d')} -> {datetime.fromtimestamp(h1[-1]['t'], tz=timezone.utc).strftime('%Y-%m-%d')} (~{period_days:.0f} days)")
    print(f"FIXED VERSION: same-hour SL/TP check + no look-ahead")
    print()

    scenarios = [
        (10.0, 500.0, 0.01),
        (10.0, 1000.0, 0.01),
        (20.0, 500.0, 0.01),
        (50.0, 200.0, 0.01),
        (50.0, 500.0, 0.01),
        (100.0, 100.0, 0.01),
        (100.0, 200.0, 0.02),
        (100.0, 100.0, 0.05),
    ]

    print(f"{'Cap$':>6} {'Lev':>5} {'Lot':>5} {'Oz':>4} {'Trades':>6} {'WR%':>5} {'Final$':>8} {'Ret%':>8} {'MaxDD%':>7} {'SO':>3} {'SkipM':>5} {'Status':>8}")
    print("-" * 95)
    for cap, lev, lot in scenarios:
        r = run_scenario(h1, m5, cap, lev, lot)
        status = "BLOWN" if r["blown"] else "OK"
        print(f"{cap:>6.0f} {lev:>5.0f} {lot:>5.2f} {r['oz']:>4.1f} "
              f"{r['trades']:>6} {r['wr']:>4.1f}% ${r['final']:>7.2f} "
              f"{r['return_pct']:>7.1f}% {r['max_dd']:>6.1f}% {r['stop_outs']:>3} {r['margin_skips']:>5} {status:>8}")

if __name__ == "__main__":
    main()
