"""
King's Strategy — XAUUSD CFD Live Alert Bot (Gate.io TradFi)
1H trend (SMA20) -> 1H zone -> 5m rejection/engulfing confirm
SL below 1H zone + 0.1% buffer | TP at next 1H zone | Min R:R 2.5
News blackout safety net: NFP (13:30 UTC) & FOMC (19:00 UTC) ± 30 min
Includes Daily Heartbeat
"""

import json, os, time, requests
from datetime import datetime, timezone

# ================= CONFIG =================
SYMBOL = "XAUUSD"
REST = "https://api.gateio.ws/api/v4"
STATE_FILE = "state_gold_cfd.json"

TG_TOKEN = os.environ["TG_TOKEN"]
TG_CHAT_ID = os.environ["TG_CHAT_ID"]

SMA_LEN_1H = 20

SNR_LOOKBACK = 100
SNR_SWING_WIN = 3
SNR_CLUSTER_TOL = 0.005
SNR_MIN_TOUCHES = 2
TOUCH_TOL_UP = 0.003
TOUCH_TOL_DOWN = 0.008

SL_BUFFER_PCT = 0.001
FALLBACK_RR = 3.0
MIN_RR = 2.5

MAX_CONFIRM_HOURS = 2

# ================= NEWS BLACKOUT =================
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

def _build_blackout_set():
    s = set()
    for d in NFP_DATES:
        dt = datetime.strptime(d, "%Y-%m-%d").replace(
            hour=13, minute=30, tzinfo=timezone.utc)
        s.add(int(dt.timestamp()))
    for d in FOMC_DATES:
        dt = datetime.strptime(d, "%Y-%m-%d").replace(
            hour=19, minute=0, tzinfo=timezone.utc)
        s.add(int(dt.timestamp()))
    return s

_BLACKOUT_TIMES = _build_blackout_set()

def is_news_window(ts):
    return any(abs(ts - e) <= BLACKOUT_SECONDS for e in _BLACKOUT_TIMES)

# ================= HELPERS =================
def tg(msg):
    try:
        requests.post(
            f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage",
            json={"chat_id": TG_CHAT_ID, "text": msg, "parse_mode": "Markdown"},
            timeout=10,
        )
    except Exception as e:
        print(f"telegram error: {e}")

def ts_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as f:
            return json.load(f)
    # ADDED last_heartbeat HERE
    return {"position": None, "last_processed_5m_ts": 0, "last_heartbeat": 0}

def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)

# ================= DATA =================
def fetch_klines(kline_type, limit):
    r = requests.get(f"{REST}/tradfi/symbols/{SYMBOL}/klines",
                     params={"kline_type": kline_type, "limit": limit},
                     timeout=20)
    r.raise_for_status()
    rows = r.json().get("data", {}).get("list", [])
    out = []
    for x in rows:
        out.append({"t": int(x["t"]), "o": float(x["o"]), "h": float(x["h"]),
                    "l": float(x["l"]), "c": float(x["c"])})
    out.sort(key=lambda x: x["t"])
    return out

# ================= ZONES / TREND / CONFIRM =================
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

def get_1h_trend(h1, n=20):
    if len(h1) < n:
        return None
    closes = [c["c"] for c in h1[-n:]]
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

def find_entry_in_5m(m5, zone, direction, start_ts):
    end_ts = start_ts + MAX_CONFIRM_HOURS * 3600
    prev = None
    for c in m5:
        if c["t"] < start_ts:
            prev = c
            continue
        if c["t"] > end_ts:
            break
        hit = (is_bullish_confirm(c, prev, zone) if direction == "long"
               else is_bearish_confirm(c, prev, zone))
        if hit:
            return c["c"]
        prev = c
    return None

# ================= MANAGE OPEN POSITION =================
def manage_position(state, h1, m5):
    pos = state["position"]
    h1_last = h1[-1]

    if pos["dir"] == "long":
        if h1_last["l"] <= pos["sl"]:
            tg(f"🛑 *SL HIT* — `{SYMBOL}` LONG\n"
               f"Entry: `{pos['entry']:.2f}` | SL: `{pos['sl']:.2f}`\n"
               f"Time: {ts_now()}")
            state["position"] = None
            save_state(state)
            return True
        if h1_last["h"] >= pos["tp"]:
            tg(f"✅ *TP HIT* — `{SYMBOL}` LONG\n"
               f"Entry: `{pos['entry']:.2f}` | TP: `{pos['tp']:.2f}`\n"
               f"Time: {ts_now()}")
            state["position"] = None
            save_state(state)
            return True
    else:
        if h1_last["h"] >= pos["sl"]:
            tg(f"🛑 *SL HIT* — `{SYMBOL}` SHORT\n"
               f"Entry: `{pos['entry']:.2f}` | SL: `{pos['sl']:.2f}`\n"
               f"Time: {ts_now()}")
            state["position"] = None
            save_state(state)
            return True
        if h1_last["l"] <= pos["tp"]:
            tg(f"✅ *TP HIT* — `{SYMBOL}` SHORT\n"
               f"Entry: `{pos['entry']:.2f}` | TP: `{pos['tp']:.2f}`\n"
               f"Time: {ts_now()}")
            state["position"] = None
            save_state(state)
            return True
    return False

# ================= LOOK FOR NEW ENTRY =================
def look_for_entry(state, h1, m5):
    trend = get_1h_trend(h1, SMA_LEN_1H)
    if trend is None:
        print("Not enough 1H candles for SMA20")
        return

    h1_window = h1[-SNR_LOOKBACK - 1:-1]
    supports = detect_zones(h1_window, "low", SNR_MIN_TOUCHES)
    resistances = detect_zones(h1_window, "high", SNR_MIN_TOUCHES)

    last_5m = m5[-1]
    ts = last_5m["t"]

    if is_news_window(ts):
        print(f"News window — skipping {ts_now()}")
        return

    signal = None
    if trend == "up":
        for sup in supports:
            if (last_5m["l"] <= sup * (1 + TOUCH_TOL_UP)
                    and last_5m["l"] >= sup * (1 - TOUCH_TOL_DOWN)):
                signal = ("long", sup)
                break
    elif trend == "down":
        for res in resistances:
            if (last_5m["h"] >= res * (1 + TOUCH_TOL_UP)
                    and last_5m["h"] <= res * (1 + TOUCH_TOL_DOWN)):
                signal = ("short", res)
                break

    if signal is None:
        return

    direction, zone = signal
    entry = find_entry_in_5m(m5, zone, direction, ts)
    if entry is None:
        print(f"Zone touch but no 5m confirmation")
        return

    if direction == "long":
        sl = zone * (1 - SL_BUFFER_PCT)
        if sl >= entry:
            return
        above = [r for r in resistances if r > entry]
        tp = min(above) if above else entry + (entry - sl) * FALLBACK_RR
        if (tp - entry) / (entry - sl) < MIN_RR:
            print(f"R:R rejected ({(tp-entry)/(entry-sl):.2f} < {MIN_RR})")
            return
    else:
        sl = zone * (1 + SL_BUFFER_PCT)
        if sl <= entry:
            return
        below = [s for s in supports if s < entry]
        tp = max(below) if below else entry - (sl - entry) * FALLBACK_RR
        if (entry - tp) / (sl - entry) < MIN_RR:
            print(f"R:R rejected ({(entry-tp)/(sl-entry):.2f} < {MIN_RR})")
            return

    rr = abs(tp - entry) / abs(entry - sl)
    state["position"] = {"dir": direction, "entry": entry,
                         "sl": sl, "tp": tp, "zone": zone}
    save_state(state)

    emoji = "🟢" if direction == "long" else "🔴"
    tg(f"{emoji} *{direction.upper()} ENTRY* — `{SYMBOL}`\n"
       f"Zone: `{zone:.2f}` | Entry: `{entry:.2f}`\n"
       f"SL: `{sl:.2f}` | TP: `{tp:.2f}`\n"
       f"R:R: `{rr:.2f}`\n"
       f"Time: {ts_now()}")

# ================= MAIN =================
def main():
    print(f"[{ts_now()}] Fetching XAUUSD data...")
    h1 = fetch_klines("1h", 150)
    m5 = fetch_klines("5m", 300)

    if len(h1) < SMA_LEN_1H + 5:
        print("Not enough data")
        return

    state = load_state()
    print(f"State: position={'YES' if state['position'] else 'NONE'}")

    # --- DAILY HEARTBEAT ---
    last_hb = state.get("last_heartbeat", 0)
    now = time.time()
    if now - last_hb > 86400: # 86400 seconds = 24 hours
        trend_str = get_1h_trend(h1)
        tg(f"💓 *Gold Bot Heartbeat*\n"
           f"Status: Bot is alive and scanning.\n"
           f"Trend: {trend_str}\n"
           f"Time: {ts_now()}")
        state["last_heartbeat"] = now
        save_state(state)
    # -----------------------

    if state["position"] is not None:
        manage_position(state, h1, m5)
    else:
        look_for_entry(state, h1, m5)

    print("Done.")

if __name__ == "__main__":
    main()
