import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplfinance as mpf
import pandas as pd
from datetime import datetime, timezone
import os
import traceback

# ================= CONFIG =================
SYMBOL = "XAUUSD"  # Change to XAGUSD for Silver
TF = "1h"
SMA_LEN = 20
SNR_LOOKBACK = 100
SNR_SWING_WIN = 3
SNR_CLUSTER_TOL = 0.005
SNR_MIN_TOUCHES = 2
REST = "https://api.gateio.ws/api/v4"

TG_TOKEN = os.environ["TG_TOKEN"]
TG_CHAT_ID = os.environ["TG_CHAT_ID"]

def tg_photo(caption, photo_path):
    try:
        with open(photo_path, "rb") as f:
            requests.post(
                f"https://api.telegram.org/bot{TG_TOKEN}/sendPhoto",
                data={"chat_id": TG_CHAT_ID, "caption": caption, "parse_mode": "Markdown"},
                files={"photo": f}, timeout=30,
            )
    except Exception as e:
        print(f"telegram photo error: {e}")

def fetch_klines(symbol, limit=250):
    print(f"Fetching live {TF} data for {symbol}...")
    r = requests.get(f"{REST}/tradfi/symbols/{symbol}/klines",
                     params={"kline_type": TF, "limit": limit},
                     timeout=20)
    r.raise_for_status()
    rows = r.json().get("data", {}).get("list", [])
    out = [{"t": int(x["t"]), "c": float(x["c"]), "h": float(x["h"]),
            "l": float(x["l"]), "o": float(x["o"])} for x in rows]
    out.sort(key=lambda x: x["t"])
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

# ================= RUN SCANNER =================
try:
    candles = fetch_klines(SYMBOL)
    if not candles:
        print("No data found.")
        exit()

    sma = compute_sma(candles, SMA_LEN)
    supports = detect_zones(candles[-SNR_LOOKBACK:], "low")
    resistances = detect_zones(candles[-SNR_LOOKBACK:], "high")
    latest_price = candles[-1]["c"]

    trend_str = "UPTREND 📈" if latest_price > sma else "DOWNTREND 📉"

    # Build the chart
    df = pd.DataFrame(candles[-80:])
    df["t"] = pd.to_datetime(df["t"], unit="s", utc=True)
    df = df.set_index("t")
    df = df.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close"})

    all_closes = [c["c"] for c in candles]
    sma_series = pd.Series(all_closes).rolling(window=SMA_LEN).mean()
    df["SMA20"] = sma_series[-80:].values

    fig, axes = mpf.plot(df, type="candle", style="yahoo",
                         title=f"{SYMBOL} — 1H Visual Setup",
                         mav=(20,), returnfig=True, figsize=(12, 6))
    ax = axes[0]

    for i, sup in enumerate(supports):
        ax.axhline(sup, color="green", linestyle=":", linewidth=1.5, label=f"Support {sup:.2f}" if i == 0 else "")
    for i, res in enumerate(resistances):
        ax.axhline(res, color="red", linestyle=":", linewidth=1.5, label=f"Resistance {res:.2f}" if i == 0 else "")

    ax.legend(loc="upper left", fontsize=9)

    save_path = "/tmp/gold_visual_chart.png"
    fig.savefig(save_path, dpi=100, bbox_inches="tight")
    plt.close(fig)

    caption = (f"📊 *Visual Scan: {SYMBOL} ({TF})*\n"
               f"Latest Price: `{latest_price:.2f}`\n"
               f"SMA20: `{sma:.2f}`\n"
               f"Trend: *{trend_str}*\n"
               f"Supports: `{len(supports)}` | Resistances: `{len(resistances)}`\n"
               f"Time: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
    
    tg_photo(caption, save_path)
    print("Chart generated and sent to Telegram successfully!")

except Exception as e:
    print("\n❌ CRASHED! Here is the error:")
    traceback.print_exc()
