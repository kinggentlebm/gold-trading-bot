"""
King's Strategy — XAUUSD + XAGUSD CFD Sniper Bot (Gate.io TradFi)
One position. Partial TP + Trailing SL + Heartbeat with chart + Chart on entry
"""

import json, os, time, requests
from datetime import datetime, timezone

# ================= CONFIG =================
PAIRS = ["XAUUSD", "XAGUSD"]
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

def tg_photo(caption, photo_path):
    try:
        with open(photo_path, "rb") as f:
            requests.post(
                f"https://api.telegram.org/bot{TG_TOKEN}/sendPhoto",
                data={"chat_id": TG_CHAT_ID, "caption": caption, "parse_mode": "Markdown"},
                files={"photo": f}, timeout=30,
            )
    except Exception as e:
        print(f"telegram photo error: {e} — text fallback")
        tg(caption)

def build_chart(candles, title, lines, out_path="/tmp/chart.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mplfinance as mpf
    import pandas as pd

    df = pd.DataFrame(candles[-80:])
    df["t"] = pd.to_datetime(df["t"], unit="s", utc=True)
    df = df.set_index("t")
    df = df.rename(columns={"o": "Open", "h": "High", "l": "Low", "c": "Close"})

    fig, axes = mpf.plot(df, type="candle", style="yahoo",
                         title=title, returnfig=True, figsize=(12, 6))
    ax = axes[0]
    for price, color, label, ls in lines:
        if price is None:
            continue
        ax.axhline(price, color=color, linestyle=ls, linewidth=1.2, label=label)
    ax.legend(loc="upper left", fontsize=9)
    fig.savefig(out_path, dpi=100, bbox_inches="tight")
    plt.close(fig)
    return out_path

def ts_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

def load_state():
    if not os.path.exists(STATE_FILE):
        return {"position": None, "last_heartbeat": 0}
    with open(STATE_FILE) as f:
        state = json.load(f)
    state.setdefault("last_heartbeat", 0)
    if "position" not in state:
        old = state.pop("positions", [])
        state["position"] = old[0] if old else None
    return state

def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)

# ================= DATA =================
def fetch_klines(symbol, kline_type, limit):
    r = requests.get(f"{REST}/tradfi/symbols/{symbol}/klines",
                     params={"kline_type": kline_type, "limit": limit},
                     timeout=20)
    r.raise_for_status()
    rows = r.json().get("data", {}).get("list", [])
    out = [{"t": int(x["t"]), "o": float(x["o"]), "h": float(x["h"]),
            "l": float(x["l"]), "c": float(x["c"])} for x in rows]
    out.sort(key=lambda x: x["t"])
    return out

# ================= ZONES / TREND / CONFIRM =================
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

def get_1h_trend(h1):
    if len(h1) < SMA_LEN_1H:
        return None
    closes = [c["c"] for c in h1[-SMA_LEN_1H:]]
    return "up" if closes[-1] > sum(closes) / SMA_LEN_1H else "down"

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

# ================= MANAGE POSITION =================
def check_position(pos, h1_last):
    d = pos["dir"]
    phase = pos.get("phase", "initial")

    if d == "long":
        if h1_last["l"] <= pos["sl"]:
            return "closed_trail" if phase == "runner" else "closed_sl"
    else:
        if h1_last["h"] >= pos["sl"]:
            return "closed_trail" if phase == "runner" else "closed_sl"

    if phase == "initial":
        if d == "long" and h1_last["h"] >= pos["tp"]:
            return "partial_tp"
        if d == "short" and h1_last["l"] <= pos["tp"]:
            return "partial_tp"

    if phase == "runner":
        if d == "long":
            pos["trail_high"] = max(pos.get("trail_high", pos["entry"]), h1_last["h"])
        else:
            pos["trail_low"] = min(pos.get("trail_low", pos["entry"]), h1_last["l"])

    return "open"

def handle_partial_tp(pos):
    pos["phase"] = "runner"
    pos["sl"] = pos["entry"]
    pos["tp"] = None
    if pos["dir"] == "long":
        pos["trail_high"] = pos["entry"]
    else:
        pos["trail_low"] = pos["entry"]

    tg(f"🎯 *PARTIAL TP* — `{pos['pair']}` {pos['dir'].upper()}\n"
       f"Price hit 1H target: `{pos['zone_tp']:.2f}`\n"
       f"➡️ *Close 50% now* | Move SL to breakeven: `{pos['entry']:.2f}`\n"
       f"Position is now a runner. Trailing SL will follow price.\n"
       f"Time: {ts_now()}")

def update_trailing_sl(pos, h1_last):
    if pos.get("phase") != "runner":
        return
    d = pos["dir"]
    trail_distance = pos.get("trail_distance")
    if trail_distance is None:
        return
    if d == "long":
        new_sl = pos["trail_high"] - trail_distance
        if new_sl > pos["sl"]:
            pos["sl"] = new_sl
    else:
        new_sl = pos["trail_low"] + trail_distance
        if new_sl < pos["sl"]:
            pos["sl"] = new_sl

# ================= NEW ENTRY SCAN =================
def scan_for_entry(symbol, h1, m5):
    trend = get_1h_trend(h1)
    if trend is None:
        print(f"  {symbol}: not enough 1H candles")
        return None

    h1_window = h1[-SNR_LOOKBACK - 1:-1]
    supports = detect_zones(h1_window, "low")
    resistances = detect_zones(h1_window, "high")

    last_5m = m5[-1]
    ts = last_5m["t"]

    if is_news_window(ts):
        print(f"  {symbol}: news window — skip")
        return None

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
        print(f"  {symbol}: no zone touch")
        return None

    direction, zone = signal
    entry = find_entry_in_5m(m5, zone, direction, ts)
    if entry is None:
        print(f"  {symbol}: zone touched, no 5m confirm")
        return None

    if direction == "long":
        sl = zone * (1 - SL_BUFFER_PCT)
        if sl >= entry:
            print(f"  {symbol}: invalid SL (sl >= entry)")
            return None
        above = [r for r in resistances if r > entry]
        tp = min(above) if above else entry + (entry - sl) * FALLBACK_RR
        rr = (tp - entry) / (entry - sl)
        if rr < MIN_RR:
            print(f"  {symbol}: R:R rejected ({rr:.2f} < {MIN_RR})")
            return None
        trail_distance = entry - sl
    else:
        sl = zone * (1 + SL_BUFFER_PCT)
        if sl <= entry:
            print(f"  {symbol}: invalid SL (sl <= entry)")
            return None
        below = [s for s in supports if s < entry]
        tp = max(below) if below else entry - (sl - entry) * FALLBACK_RR
        rr = (entry - tp) / (sl - entry)
        if rr < MIN_RR:
            print(f"  {symbol}: R:R rejected ({rr:.2f} < {MIN_RR})")
            return None
        trail_distance = sl - entry

    return {"pair": symbol, "dir": direction, "entry": entry,
            "sl": sl, "tp": tp, "zone": zone, "zone_tp": tp,
            "phase": "initial", "trail_distance": trail_distance}

# ================= MAIN =================
def main():
    print(f"[{ts_now()}] Sniper scan: {PAIRS}")
    state = load_state()
    pos = state["position"]
    print(f"Open: {pos['pair'] if pos else 'NONE'}")

    # --- DETAILED DAILY HEARTBEAT (with chart if position open) ---
    last_hb = state.get("last_heartbeat", 0)
    now = time.time()
    if now - last_hb > 86400:
        pos_status = "No open trades."
        chart_candles = None
        chart_pos = None

        if state["position"] is not None:
            p = state["position"]
            pair = p["pair"]
            direction = p["dir"].upper()
            entry = p["entry"]
            phase = p.get("phase", "initial")
            sl = p["sl"]
            tp = p.get("tp", "Trailing")
            try:
                current_candles = fetch_klines(pair, "5m", 3)
                current_price = current_candles[-1]["c"] if current_candles else entry
                pnl = ((current_price - entry) / entry) * 100 if direction == "LONG" \
                      else ((entry - current_price) / entry) * 100
                pos_status = (f"*Open Trade:* {pair} {direction}\nPhase: {phase.upper()}\n"
                              f"Entry: {entry:.2f} | Now: {current_price:.2f}\n"
                              f"PnL: {pnl:+.2f}%\nSL: {sl:.2f} | TP: {tp}\n")
            except:
                pos_status = f"*Open Trade:* {pair} {direction} (Fetch failed)\n"

        # Fetch 1H candles for trend + chart
        try:
            ref_pair = pos["pair"] if pos else PAIRS[0]
            h1_ref = fetch_klines(ref_pair, "1h", 150)
            trend_str = get_1h_trend(h1_ref)
            if state["position"] is not None:
                chart_candles = h1_ref
                chart_pos = state["position"]
        except:
            trend_str = "N/A"

        heartbeat_text = (f"💓 *Gold Bot Heartbeat*\n"
                          f"Status: Scanning XAUUSD & XAGUSD.\n"
                          f"1H Trend: {trend_str}\n{pos_status}Time: {ts_now()}")

        if chart_candles is not None and chart_pos is not None:
            p = chart_pos
            tp_line = p["tp"] if p.get("tp") else None
            try:
                chart_path = build_chart(
                    chart_candles,
                    title=f"{p['pair']} — {p['dir'].upper()} Heartbeat (1H)",
                    lines=[
                        (p["entry"], "blue", f"Entry {p['entry']:.2f}", "--"),
                        (p["sl"], "red", f"SL {p['sl']:.2f}", "--"),
                        (tp_line, "green",
                         f"TP {tp_line:.2f}" if tp_line else "TP: Trailing", "--"),
                    ],
                )
                tg_photo(heartbeat_text, chart_path)
            except Exception as e:
                print(f"heartbeat chart failed: {e}")
                tg(heartbeat_text)
        else:
            tg(heartbeat_text)

        state["last_heartbeat"] = now
        save_state(state)
    # -----------------------

    # 1. Manage existing position
    if pos is not None:
        sym = pos["pair"]
        try:
            h1 = fetch_klines(sym, "1h", 150)
            if len(h1) < SMA_LEN_1H + 5:
                print(f"  {sym}: not enough 1H data")
                return
            h1_last = h1[-1]
            status = check_position(pos, h1_last)

            if status == "closed_sl":
                tg(f"🛑 *SL HIT* — `{sym}` {pos['dir'].upper()}\n"
                   f"Entry: `{pos['entry']:.2f}` | SL: `{pos['sl']:.2f}`\nTime: {ts_now()}")
                state["position"] = None
                save_state(state)
                return
            if status == "closed_trail":
                tg(f"🔒 *TRAILING STOP* — `{sym}` {pos['dir'].upper()}\n"
                   f"Entry: `{pos['entry']:.2f}` | Exit: `{pos['sl']:.2f}`\nTime: {ts_now()}")
                state["position"] = None
                save_state(state)
                return
            if status == "partial_tp":
                handle_partial_tp(pos)
                save_state(state)
                return

            update_trailing_sl(pos, h1_last)
            save_state(state)
            print(f"  {sym}: {pos['phase']} | SL={pos['sl']:.4f}")
            return
        except Exception as e:
            print(f"  {sym}: manage error ({e}) — keep position")
            return

    # 2. No position: scan all pairs, first-come-first-served
    for sym in PAIRS:
        print(f"  Scanning {sym}...")
        try:
            h1 = fetch_klines(sym, "1h", 150)
            m5 = fetch_klines(sym, "5m", 300)
            if len(h1) < SMA_LEN_1H + 5:
                print(f"  {sym}: not enough data")
                continue
        except Exception as e:
            print(f"  {sym}: fetch failed ({e})")
            continue

        new_pos = scan_for_entry(sym, h1, m5)
        if new_pos is None:
            continue

        state["position"] = new_pos
        save_state(state)

        emoji = "🟢" if new_pos["dir"] == "long" else "🔴"
        rr = abs(new_pos["tp"] - new_pos["entry"]) / abs(new_pos["entry"] - new_pos["sl"])
        caption = (f"{emoji} *{new_pos['dir'].upper()} ENTRY* — `{sym}`\n"
                   f"Zone: `{new_pos['zone']:.2f}` | Entry: `{new_pos['entry']:.2f}`\n"
                   f"SL: `{new_pos['sl']:.2f}` | TP: `{new_pos['tp']:.2f}`\n"
                   f"R:R: `{rr:.2f}`\nTime: {ts_now()}")

        try:
            chart_path = build_chart(
                h1,
                title=f"{sym} — {new_pos['dir'].upper()} Entry (1H)",
                lines=[
                    (new_pos["zone"], "orange", f"Zone {new_pos['zone']:.2f}", ":"),
                    (new_pos["entry"], "blue", f"Entry {new_pos['entry']:.2f}", "--"),
                    (new_pos["sl"], "red", f"SL {new_pos['sl']:.2f}", "--"),
                    (new_pos["tp"], "green", f"TP {new_pos['tp']:.2f}", "--"),
                ],
            )
            tg_photo(caption, chart_path)
        except Exception as e:
            print(f"chart failed for {sym}: {e}")
            tg(caption)

        print(f"  {sym}: entry fired")
        return

    print("  no setup on any pair")

if __name__ == "__main__":
    main()
