#!/usr/bin/env python3
"""
King GBM Gold Scalper Bot — v10.4
- Paginated 4H/1H/15M for 90-day coverage (fixes insufficient context)
- Candidates = 2nd/3rd SNR touches (pattern formation moments)
- Pass 1 prompt allows developing patterns with pattern_confidence
- Sends Pass 1 raw chart to Telegram for every candidate
- Gemini first, Groq fallback
"""
import os, sys, json, time, io, re, base64, traceback
from datetime import datetime, timezone, timedelta

import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# ---------------- CONFIG ----------------
GATE_BASE = "https://api.gateio.ws/api/v4"
SYMBOL = "XAUUSD"

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
TG_TOKEN = os.getenv("TG_TOKEN", "")
TG_CHAT_ID = os.getenv("TG_CHAT_ID", "")

GROQ_MODELS = [
    os.getenv("GROQ_MODEL") or "",
    "qwen/qwen3.8-27b",
    "qwen/qwen3.6-27b",
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
]
GROQ_MODELS = [m for m in GROQ_MODELS if m]
GEMINI_MODELS = ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-3.5-flash"]

START_EQUITY      = 10.0
SPREAD            = 0.27
MAX_CANDIDATES    = 8
SAMPLE_DAYS       = 90
PIP               = 0.10
MIN_SL_PIPS       = 15.0
NEWS_HALF_S       = 1800
MAX_HOLD_BARS     = 300
TOUCH_TOL_USD     = 1.5   # 15 pips
TOUCH_SPACING_H   = 4     # dedup touches within 4h
MIN_PAT_CONF_P1   = 50    # Pass 1 accept threshold

NFP_DATES = ["2024-09-06","2024-10-04","2024-11-01","2024-12-06",
             "2025-01-03","2025-02-07","2025-03-07","2025-04-04",
             "2025-05-02","2025-06-06","2025-07-04","2025-08-01",
             "2025-09-05","2025-10-03","2025-11-07","2025-12-05"]
FOMC_DATES = ["2024-01-31","2024-03-20","2024-05-01","2024-06-12",
              "2024-07-31","2024-09-18","2024-11-07","2024-12-18",
              "2025-01-29","2025-03-19","2025-05-07","2025-06-18",
              "2025-07-30","2025-09-17","2025-10-29","2025-12-10"]

def log(*a):
    print(*a, flush=True)

# ---------------- HTTP ----------------
def _parse_gate_rows(rows):
    out = []
    for row in rows:
        try:
            if isinstance(row, list):
                t, o, h, l, c = row[0], row[1], row[2], row[3], row[4]
            else:
                t  = row.get("t") or row.get("time")
                o  = row.get("o") or row.get("open")
                h  = row.get("h") or row.get("high")
                l  = row.get("l") or row.get("low")
                c  = row.get("c") or row.get("close")
            t_int = int(float(t))
            if t_int > 1e10: t_int = t_int // 1000
            dt = datetime.fromtimestamp(t_int, tz=timezone.utc)
            out.append({"time": dt, "open": float(o), "high": float(h),
                        "low": float(l), "close": float(c)})
        except Exception:
            continue
    out.sort(key=lambda b: b["time"])
    return out

def fetch_klines(interval, limit=500, end_time=None):
    params = {"kline_type": interval, "limit": min(500, limit)}
    if end_time is not None:
        params["end_time"] = int(end_time)
    r = requests.get(f"{GATE_BASE}/tradfi/symbols/{SYMBOL}/klines",
                     params=params, timeout=30)
    r.raise_for_status()
    rows = r.json().get("data", {}).get("list", [])
    return _parse_gate_rows(rows)

def fetch_klines_paginated(interval, start_ts, end_ts, max_bars=4000):
    all_bars = []
    end_time = int(end_ts)
    while len(all_bars) < max_bars and end_time > start_ts:
        batch = []
        try:
            batch = fetch_klines(interval, limit=500, end_time=end_time)
        except Exception as e:
            log(f"  paginate err: {e}"); break
        if not batch: break
        all_bars = batch + all_bars
        oldest = int(batch[0]["time"].timestamp())
        if oldest <= start_ts: break
        end_time = oldest - 1
        time.sleep(0.1)
    seen = {}
    for b in all_bars: seen[b["time"]] = b
    return sorted(seen.values(), key=lambda b: b["time"])[-max_bars:]

# ---------------- CHART ----------------
def _draw_ohlc(ax, bars, label):
    if not bars:
        ax.set_title(f"{label} — no data"); return
    for i, b in enumerate(bars):
        color = "#26a69a" if b["close"] >= b["open"] else "#ef5350"
        ax.plot([i, i], [b["low"], b["high"]], color=color, linewidth=0.6)
        body_lo, body_hi = min(b["open"], b["close"]), max(b["open"], b["close"])
        ax.add_patch(Rectangle((i - 0.35, body_lo), 0.7, max(body_hi - body_lo, 0.0001),
                               facecolor=color, edgecolor=color, linewidth=0.5))
    n = len(bars)
    ax.set_xlim(-1, n)
    step = max(1, n // 8)
    ticks = list(range(0, n, step))
    ax.set_xticks(ticks)
    ax.set_xticklabels([bars[i]["time"].strftime("%m-%d %H:%M") for i in ticks],
                       rotation=30, fontsize=7)
    ymin = min(b["low"] for b in bars); ymax = max(b["high"] for b in bars)
    pad = (ymax - ymin) * 0.03 or 0.5
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.set_ylabel("USD/oz", fontsize=8)
    ax.set_title(label, fontsize=9, loc="left")
    ax.grid(True, alpha=0.25, linestyle="--", linewidth=0.4)

def _parse_ts(s):
    if s is None: return None
    if isinstance(s, (int, float)):
        t = float(s); t = t / 1000.0 if t > 1e10 else t
        return datetime.fromtimestamp(t, tz=timezone.utc)
    s = str(s).strip()
    for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S",
                "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            dt = datetime.strptime(s, fmt)
            if dt.tzinfo is None: dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except Exception:
            continue
    return None

def _find_idx(bars, ts):
    if ts is None or not bars: return None
    best_i, best_d = None, None
    for i, b in enumerate(bars):
        d = abs((b["time"] - ts).total_seconds())
        if best_d is None or d < best_d:
            best_d, best_i = d, i
    return best_i

def _draw_markup(ax, bars, markup, panel):
    if not bars: return
    for tl in (markup.get("trendlines") or []):
        if tl.get("panel") and tl["panel"].lower() != panel: continue
        p1, p2 = tl.get("p1"), tl.get("p2")
        if not p1 or not p2: continue
        i1 = _find_idx(bars, _parse_ts(p1.get("t")))
        i2 = _find_idx(bars, _parse_ts(p2.get("t")))
        if i1 is None or i2 is None: continue
        y1, y2 = p1.get("p"), p2.get("p")
        if y1 is None or y2 is None: continue
        ax.plot([i1, i2], [y1, y2], color="#1e88e5", linewidth=1.6, alpha=0.9)
        if tl.get("label"):
            ax.text((i1 + i2) / 2, (y1 + y2) / 2, tl["label"], color="#1e88e5",
                    fontsize=7, bbox=dict(boxstyle="round,pad=0.2", fc="white",
                                          ec="#1e88e5", alpha=0.75))
    for z in (markup.get("snr") or []):
        if z.get("panel") and z["panel"].lower() != panel: continue
        lo, hi = z.get("price_lo"), z.get("price_hi")
        if lo is None or hi is None: continue
        if lo > hi: lo, hi = hi, lo
        x0 = _find_idx(bars, _parse_ts(z.get("t_from"))) if z.get("t_from") else 0
        x1 = _find_idx(bars, _parse_ts(z.get("t_to")))   if z.get("t_to")   else len(bars) - 1
        if x0 is None or x1 is None: continue
        if x0 > x1: x0, x1 = x1, x0
        color = "#66bb6a" if "support" in str(z.get("type", "")).lower() else "#ef5350"
        ax.add_patch(Rectangle((x0, lo), max(1, x1 - x0), hi - lo, facecolor=color,
                               edgecolor=color, alpha=0.18, linewidth=0.8))

def _draw_trade_lines(ax, trade):
    if not trade: return
    for key, color, lbl in [("entry", "#2196f3", "E"), ("sl", "#ef5350", "SL"), ("tp", "#66bb6a", "TP")]:
        v = trade.get(key)
        if v is None: continue
        ax.axhline(v, color=color, linewidth=1.2, linestyle="--", alpha=0.85)
        xlim = ax.get_xlim()
        x_pos = xlim[0] + (xlim[1] - xlim[0]) * 0.02
        ax.text(x_pos, v, f"{lbl} {v:.2f}", color=color, fontsize=8,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, alpha=0.85))

def render_chart(bars_4h, bars_1h, markup=None, trade=None, title="XAUUSD", out_path="/tmp/chart.png"):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 10),
                                   gridspec_kw={"height_ratios": [1, 1]})
    _draw_ohlc(ax1, bars_4h, "4H")
    _draw_ohlc(ax2, bars_1h, "1H")
    if markup:
        _draw_markup(ax1, bars_4h, markup, "4h")
        _draw_markup(ax2, bars_1h, markup, "1h")
    if trade:
        _draw_trade_lines(ax1, trade)
        _draw_trade_lines(ax2, trade)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    with open(out_path, "wb") as f:
        f.write(buf.getvalue())
    return out_path

def img_to_b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()

# ---------------- AI CLIENTS ----------------
WORKING_GROQ = None
WORKING_GEMINI = None

def _probe_groq():
    global WORKING_GROQ
    if not GROQ_API_KEY: return
    for m in GROQ_MODELS:
        try:
            r = requests.post("https://api.groq.com/openai/v1/chat/completions",
                              headers={"Authorization": f"Bearer {GROQ_API_KEY}",
                                       "Content-Type": "application/json"},
                              json={"model": m, "messages": [{"role": "user", "content": "Reply OK"}],
                                    "max_tokens": 5}, timeout=30)
            if r.status_code == 200:
                WORKING_GROQ = m; log(f"✅ Groq model: {m}"); return
            log(f"❌ Groq probe {m}: HTTP {r.status_code}")
        except Exception as e:
            log(f"❌ Groq probe {m}: {e}")

def _probe_gemini():
    global WORKING_GEMINI
    if not GEMINI_API_KEY: return
    for m in GEMINI_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent?key={GEMINI_API_KEY}"
        try:
            r = requests.post(url, json={"contents": [{"parts": [{"text": "Reply OK"}]}]}, timeout=30)
            if r.status_code == 200:
                WORKING_GEMINI = m; log(f"✅ Gemini model: {m}"); return
            log(f"❌ Gemini probe {m}: HTTP {r.status_code}")
        except Exception as e:
            log(f"❌ Gemini probe {m}: {e}")

def call_gemini(image_b64, text, max_retries=3):
    if not GEMINI_API_KEY or not WORKING_GEMINI: raise RuntimeError("no Gemini")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{WORKING_GEMINI}:generateContent?key={GEMINI_API_KEY}"
    payload = {"contents": [{"parts": [{"text": text},
              {"inline_data": {"mime_type": "image/png", "data": image_b64}}]}],
              "generationConfig": {"responseMimeType": "application/json", "temperature": 0.05}}
    last = None
    for a in range(max_retries):
        try:
            r = requests.post(url, json=payload, timeout=90)
            if r.status_code == 429:
                time.sleep(5 * (2 ** a)); continue
            r.raise_for_status()
            return r.json()["candidates"][0]["content"]["parts"][0]["text"]
        except Exception as e:
            last = e; time.sleep(2)
    raise RuntimeError(f"Gemini failed: {last}")

def call_groq(image_b64, text, max_retries=3):
    if not GROQ_API_KEY or not WORKING_GROQ: raise RuntimeError("no Groq")
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    payload = {"model": WORKING_GROQ,
               "messages": [{"role": "user", "content": [
                   {"type": "text", "text": text},
                   {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}}]}],
               "temperature": 0.05, "max_tokens": 2000,
               "response_format": {"type": "json_object"}}
    last = None
    for a in range(max_retries):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=90)
            if r.status_code == 429:
                time.sleep(4 * (2 ** a)); continue
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        except Exception as e:
            last = e; time.sleep(2)
    raise RuntimeError(f"Groq failed: {last}")

def ai_call(image_b64, text):
    if WORKING_GEMINI:
        try:
            out = call_gemini(image_b64, text)
            if out: return out, f"gemini:{WORKING_GEMINI}"
        except Exception as e:
            log(f"  Gemini err: {e}")
    if WORKING_GROQ:
        try:
            out = call_groq(image_b64, text)
            if out: return out, f"groq:{WORKING_GROQ}"
        except Exception as e:
            log(f"  Groq err: {e}")
    return None, None

def extract_json(text):
    if not text: return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    try: return json.loads(t)
    except Exception: pass
    i, j = t.find("{"), t.rfind("}")
    if i >= 0 and j > i:
        try: return json.loads(t[i:j+1])
        except Exception: pass
    return None

# ---------------- PROMPTS ----------------
PASS1_PROMPT = """You are King, a professional XAUUSD scalper teacher.

Chart: TOP panel = 4H, BOTTOM panel = 1H. X axis = time (UTC). Y axis = price (USD/oz).

Read RAW price action only. Identify structure, any recognizable class pattern,
key SNR zones, and trendlines with EXACT endpoints.

Rules:
- Patterns to consider: Double Top/Bottom, Triple Top/Bottom, Head & Shoulders,
  Inverse Head & Shoulders, Ascending/Descending/Symmetrical Triangle,
  Channel Up/Down, Rising/Falling Wedge, Rectangle, Flag, Pennant.
- Name the BEST pattern you see even if developing (not fully perfect).
- Give pattern_confidence 0-100:
    80+ = textbook (clean swing points, clear geometry)
    50-79 = developing (structure resembles pattern)
    <50 = unclear
- Only return "none" if the chart truly has no recognizable pattern structure.
- Trendline endpoints MUST be at real swing points visible in the data.
- SNR zones: at least 2 rejection touches. Give lo/hi around the zone.

Return STRICT JSON only:
{
  "pattern": "name or none",
  "pattern_confidence": 0,
  "pattern_bias": "BUY or SELL or NONE",
  "trend_4h": "UP or DOWN or RANGE",
  "trend_1h": "UP or DOWN or RANGE",
  "trendlines": [
    {"label": "descending resistance", "panel": "4h",
     "p1": {"t": "2026-11-25T00:00:00Z", "p": 3680.0},
     "p2": {"t": "2026-12-01T00:00:00Z", "p": 3660.0}}
  ],
  "snr": [
    {"type": "resistance", "price_lo": 3675.0, "price_hi": 3685.0,
     "t_from": "2026-11-25T00:00:00Z", "t_to": "2026-12-10T00:00:00Z",
     "panel": "4h"}
  ],
  "notes": "short"
}
"""

PASS2_PROMPT = """You are auditing a markup on this XAUUSD chart pair (TOP 4H, BOTTOM 1H).
Blue lines = trendlines. Green box = support. Red box = resistance.

Be RUTHLESS. Approve only if truly textbook.

1. Does every drawn trendline sit on REAL swing points? Did any candle BODY break it?
2. Is the pattern textbook, or forced?
3. Do SNR zones sit on 2+ rejection touches?
4. Does proposed direction align with 1H and 4H trend?
5. Any red flags?

Pattern → direction (ENFORCED):
- Double/Triple Top and Head & Shoulders = SELL only
- Double/Triple Bottom and Inverse H&S = BUY only

If confident < 70, decision MUST be "WAIT".
If pattern contradicts direction, decision MUST be "WAIT".

Return STRICT JSON only:
{
  "drawing_correct": true,
  "pattern_textbook": true,
  "bias_aligned": true,
  "decision": "BUY or SELL or WAIT",
  "confidence": 0,
  "pattern": "name or none",
  "entry": 0.0,
  "sl": 0.0,
  "tp": 0.0,
  "trigger_quality": "A or B or C",
  "reasons": "short"
}
"""

# ---------------- VALIDATION ----------------
PATTERN_BIAS = {
    "double top": "SELL", "triple top": "SELL",
    "head & shoulders": "SELL", "head and shoulders": "SELL", "h&s": "SELL",
    "double bottom": "BUY", "triple bottom": "BUY",
    "inverse h&s": "BUY", "inverse head": "BUY",
}

def pattern_bias(pattern):
    if not pattern: return None
    p = pattern.lower()
    for k, v in PATTERN_BIAS.items():
        if k in p: return v
    return None

def check_pattern_direction(pattern, decision):
    b = pattern_bias(pattern)
    return True if b is None else (b == decision)

def _build_news_set():
    s = set()
    for d in NFP_DATES:
        dt = datetime.strptime(d, "%Y-%m-%d").replace(hour=13, minute=30, tzinfo=timezone.utc)
        s.add(int(dt.timestamp()))
    for d in FOMC_DATES:
        dt = datetime.strptime(d, "%Y-%m-%d").replace(hour=19, minute=0, tzinfo=timezone.utc)
        s.add(int(dt.timestamp()))
    return s

_NEWS = _build_news_set()

def check_news_blackout(dt):
    if dt is None: return False, None
    ts = int(dt.timestamp())
    for e in _NEWS:
        if abs(ts - e) <= NEWS_HALF_S:
            return True, datetime.fromtimestamp(e, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
    return False, None

def check_15m_rejection(bars_15m, direction, entry, sl):
    if not bars_15m or len(bars_15m) < 3:
        return False, "insufficient_15m"
    trs = []
    for i in range(1, len(bars_15m)):
        b, pc = bars_15m[i], bars_15m[i - 1]["close"]
        trs.append(max(b["high"] - b["low"], abs(b["high"] - pc), abs(b["low"] - pc)))
    atr = sum(trs[-14:]) / min(14, len(trs)) if trs else 0.0
    if atr <= 0: return False, "atr_zero"
    near_zone = lambda p: (abs(p - sl) <= 2.2 * atr) or (abs(p - entry) <= 2.2 * atr)
    for b in bars_15m[-10:]:
        rng = b["high"] - b["low"]
        if rng <= 0: continue
        if direction == "BUY":
            lw = min(b["open"], b["close"]) - b["low"]
            if lw >= 0.45 * rng and lw >= 1.0 * atr and near_zone(b["low"]):
                return True, f"bull_reject@{b['time'].strftime('%H:%M')}"
        else:
            uw = b["high"] - max(b["open"], b["close"])
            if uw >= 0.45 * rng and uw >= 1.0 * atr and near_zone(b["high"]):
                return True, f"bear_reject@{b['time'].strftime('%H:%M')}"
    return False, "no_wick_near_zone"

def compute_sizing(equity, sl_dist_usd):
    low_mode = equity < 50.0
    max_risk_frac = 0.40 if low_mode else 0.20
    max_risk_usd = equity * max_risk_frac
    loss_per_oz = sl_dist_usd + SPREAD
    def _low_fallback():
        for oz in (2.0, 1.0):
            if oz * loss_per_oz <= max_risk_usd:
                return {"mode": "low", "layers": [{"oz": oz}],
                        "sl_dist": sl_dist_usd, "risk_usd": oz * loss_per_oz,
                        "max_risk_frac": max_risk_frac}
        return None
    if low_mode:
        return _low_fallback()
    for combo in ([3, 3, 5], [3, 3, 3]):
        if sum(combo) * loss_per_oz <= max_risk_usd:
            return {"mode": "high",
                    "layers": [{"oz": float(oz), "level": f"L{i+1}"} for i, oz in enumerate(combo)],
                    "sl_dist": sl_dist_usd, "risk_usd": sum(combo) * loss_per_oz,
                    "max_risk_frac": max_risk_frac}
    return _low_fallback()

def validate_decision(decision, pattern, entry, sl, tp, trend_1h, trend_4h, equity):
    reasons = []
    if decision not in ("BUY", "SELL"):
        return False, ["decision_not_trade"], None
    if not check_pattern_direction(pattern, decision):
        return False, [f"pattern_direction_contradiction:{pattern}->{decision}"], None
    if trend_1h == "UP"   and decision == "SELL": return False, ["1h_trend_up_vs_sell"], None
    if trend_1h == "DOWN" and decision == "BUY":  return False, ["1h_trend_down_vs_buy"], None
    if entry is None or sl is None or tp is None:
        return False, ["missing_prices"], None
    sl_dist, tp_dist = abs(entry - sl), abs(tp - entry)
    if sl_dist < MIN_SL_PIPS * PIP:
        return False, [f"sl_too_tight:{sl_dist:.2f}<{MIN_SL_PIPS*PIP:.2f}"], None
    rr = tp_dist / sl_dist if sl_dist > 0 else 0
    if rr < 1.5:
        return False, [f"rr_too_low:{rr:.2f}"], None
    if rr > 3.0:
        tp = entry + 3.0 * sl_dist if decision == "BUY" else entry - 3.0 * sl_dist
        rr = 3.0; reasons.append("rr_trimmed_to_3R")
    sizing = compute_sizing(equity, sl_dist)
    if sizing is None:
        return False, ["lockout_even_1oz_over_cap"], None
    return True, reasons, {"sizing": sizing, "entry": entry, "sl": sl, "tp": tp, "rr": rr}

# ---------------- SIM ----------------
def build_layers_for_sim(direction, entry, sl, tp, sizing):
    if sizing["mode"] == "low":
        return [{"oz": l["oz"], "entry": entry, "tp": tp} for l in sizing["layers"]]
    sl_dist = abs(entry - sl)
    if direction == "BUY":
        l2_entry = entry - 0.35 * sl_dist; l3_entry = entry - 0.70 * sl_dist
    else:
        l2_entry = entry + 0.35 * sl_dist; l3_entry = entry + 0.70 * sl_dist
    ls = sizing["layers"]
    return [
        {"oz": ls[0]["oz"], "entry": entry,   "tp": tp},
        {"oz": ls[1]["oz"], "entry": l2_entry, "tp": entry},
        {"oz": ls[2]["oz"], "entry": l3_entry, "tp": l2_entry},
    ]

def simulate_trade(future_bars, direction, layers, sl):
    states = [{"oz": l["oz"], "entry": l["entry"], "tp": l["tp"],
               "active": (i == 0), "closed": False,
               "exit_price": None, "exit_type": None, "activated": (i == 0)}
              for i, l in enumerate(layers)]
    any_tp_hit = False
    for bar in future_bars:
        sl_hit = (bar["low"] <= sl) if direction == "BUY" else (bar["high"] >= sl)
        if sl_hit:
            for s in states:
                if s["active"] and not s["closed"]:
                    s["closed"] = True; s["exit_price"] = sl; s["exit_type"] = "SL"
            break
        for s in states:
            if s["active"] and not s["closed"]:
                hit = (bar["high"] >= s["tp"]) if direction == "BUY" else (bar["low"] <= s["tp"])
                if hit:
                    s["closed"] = True; s["exit_price"] = s["tp"]; s["exit_type"] = "TP"
                    any_tp_hit = True
        if not any_tp_hit:
            for s in states:
                if not s["active"] and not s["closed"]:
                    if bar["low"] <= s["entry"] <= bar["high"]:
                        s["active"] = True; s["activated"] = True
        if all(s["closed"] for s in states): break
    last_close = future_bars[-1]["close"] if future_bars else None
    for s in states:
        if not s["closed"] and s["activated"] and last_close is not None:
            s["closed"] = True; s["exit_price"] = last_close; s["exit_type"] = "TIMEOUT"
    return states

def compute_pnl(direction, states):
    pnl = 0.0
    for s in states:
        if not s.get("activated") or s["exit_price"] is None: continue
        gross = (s["exit_price"] - s["entry"]) * s["oz"] if direction == "BUY" \
                else (s["entry"] - s["exit_price"]) * s["oz"]
        pnl += gross - s["oz"] * SPREAD
    return pnl

# ---------------- TELEGRAM ----------------
def tg_send_photo(path, caption=""):
    if not TG_TOKEN or not TG_CHAT_ID:
        log("  TG secrets missing"); return
    try:
        with open(path, "rb") as f:
            r = requests.post(f"https://api.telegram.org/bot{TG_TOKEN}/sendPhoto",
                              data={"chat_id": TG_CHAT_ID, "caption": caption[:1024]},
                              files={"photo": f}, timeout=60)
        if r.status_code != 200:
            log(f"  TG photo fail: {r.status_code}")
    except Exception as e:
        log(f"  TG photo err: {e}")

def tg_send_msg(text):
    if not TG_TOKEN or not TG_CHAT_ID: return
    try:
        requests.post(f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage",
                      data={"chat_id": TG_CHAT_ID, "text": text[:4000],
                            "parse_mode": "Markdown"}, timeout=30)
    except Exception as e:
        log(f"  TG msg err: {e}")

# ---------------- CANDIDATES (2nd+ SNR touches) ----------------
def pick_candidates(bars_1h, bars_15m, n):
    """Pick candidate times where 15m price makes a 2nd/3rd touch on a 1H SNR level
    (double/triple top or bottom formation moments)."""
    if len(bars_1h) < 60 or len(bars_15m) < 200:
        return []

    # 1H swing pivots (3-bar)
    pivots = []
    for i in range(3, len(bars_1h) - 3):
        win_h = [b["high"] for b in bars_1h[i-3:i+4]]
        win_l = [b["low"]  for b in bars_1h[i-3:i+4]]
        if bars_1h[i]["high"] == max(win_h):
            pivots.append(("H", bars_1h[i]["high"], bars_1h[i]["time"]))
        if bars_1h[i]["low"] == min(win_l):
            pivots.append(("L", bars_1h[i]["low"], bars_1h[i]["time"]))

    # Cluster pivots within 0.5% into SNR levels (2+ touches)
    cutoff = bars_15m[-1]["time"] - timedelta(days=SAMPLE_DAYS)
    recent = [p for p in pivots if p[2] >= cutoff]
    clusters = []
    for ptype, price, ts in recent:
        found = False
        for c in clusters:
            if c["type"] == ptype and abs(c["price"] - price) / price < 0.005:
                c["touches"] += 1; found = True; break
        if not found:
            clusters.append({"type": ptype, "price": price, "touches": 1})
    snr = [c for c in clusters if c["touches"] >= 2]
    if not snr:
        snr = [{"price": p[1], "type": p[0], "touches": 1} for p in recent[-20:]]

    # Per-level 15m touches, deduped within 4h
    candidates = []
    for lvl in snr:
        touches = []
        for b in bars_15m:
            if b["time"] < cutoff: continue
            if abs(b["high"] - lvl["price"]) <= TOUCH_TOL_USD or abs(b["low"] - lvl["price"]) <= TOUCH_TOL_USD:
                if not touches or (b["time"] - touches[-1]).total_seconds() >= TOUCH_SPACING_H * 3600:
                    touches.append(b["time"])
        # Take 2nd, 3rd, 4th touches (pattern formation moments)
        for i in range(1, min(len(touches), 4)):
            candidates.append({"time": touches[i], "level": lvl["price"],
                               "type": lvl["type"], "touch_n": i + 1})

    # Sort by time, dedupe across levels within 6h, take first n
    candidates.sort(key=lambda x: x["time"])
    dedup = []
    for c in candidates:
        if not dedup or (c["time"] - dedup[-1]["time"]).total_seconds() >= 6 * 3600:
            dedup.append(c)

    log(f"  SNR levels: {len(snr)} | 2nd+ candidates: {len(candidates)} | dedup: {len(dedup)}")
    return dedup[:n]

def slice_before(bars, end_time, count):
    f = [b for b in bars if b["time"] <= end_time]
    return f[-count:] if count > 0 else []

def slice_after(bars, after_time, count):
    f = [b for b in bars if b["time"] > after_time]
    return f[:count]

# ---------------- MAIN ----------------
def main():
    log("=== King GBM v10.4 ===")
    log(f"Start equity: ${START_EQUITY}")

    if not GROQ_API_KEY and not GEMINI_API_KEY:
        log("FATAL: no AI keys"); return
    _probe_groq()
    _probe_gemini()
    if not WORKING_GROQ and not WORKING_GEMINI:
        log("FATAL: no working AI model"); tg_send_msg("v10.4: no working AI model"); return

    now_ts = int(datetime.now(timezone.utc).timestamp())
    start_ts = now_ts - SAMPLE_DAYS * 86400

    log(f"Fetching 4H paginated ({SAMPLE_DAYS}d)...")
    bars_4h = fetch_klines_paginated("4h", start_ts, now_ts, max_bars=800)
    log(f"  {len(bars_4h)} bars "
        f"({bars_4h[0]['time'] if bars_4h else '?'} → {bars_4h[-1]['time'] if bars_4h else '?'})")

    log(f"Fetching 1H paginated ({SAMPLE_DAYS}d)...")
    bars_1h = fetch_klines_paginated("1h", start_ts, now_ts, max_bars=2400)
    log(f"  {len(bars_1h)} bars "
        f"({bars_1h[0]['time'] if bars_1h else '?'} → {bars_1h[-1]['time'] if bars_1h else '?'})")

    log(f"Fetching 15M paginated ({SAMPLE_DAYS}d)...")
    bars_15m = fetch_klines_paginated("15m", start_ts, now_ts, max_bars=8000)
    log(f"  {len(bars_15m)} bars "
        f"({bars_15m[0]['time'] if bars_15m else '?'} → {bars_15m[-1]['time'] if bars_15m else '?'})")

    if not bars_4h or not bars_1h or not bars_15m:
        log("Insufficient data"); tg_send_msg("v10.4: insufficient data"); return

    cands = pick_candidates(bars_1h, bars_15m, MAX_CANDIDATES)
    log(f"Candidates: {len(cands)}")
    if not cands:
        tg_send_msg("v10.4: no candidates found"); return

    equity = START_EQUITY
    results = []

    for ci, cand in enumerate(cands):
        cand_time = cand["time"]
        log(f"\n--- Candidate {ci+1}/{len(cands)} @ {cand_time} "
            f"(level {cand['type']} {cand['level']:.2f}, touch #{cand['touch_n']}) ---")
        b4h = slice_before(bars_4h, cand_time, 60)
        b1h = slice_before(bars_1h, cand_time, 80)
        if len(b4h) < 20 or len(b1h) < 20:
            log(f"  insufficient context (4h={len(b4h)} 1h={len(b1h)})"); continue

        raw_path = f"/tmp/pass1_{ci}.png"
        render_chart(b4h, b1h, markup=None,
                     title=(f"XAUUSD RAW — {cand_time.strftime('%Y-%m-%d %H:%M UTC')} "
                            f"| {cand['type']} {cand['level']:.2f} touch #{cand['touch_n']}"),
                     out_path=raw_path)
        log("  Pass 1 → AI...")
        raw_out, provider = ai_call(img_to_b64(raw_path), PASS1_PROMPT)
        if not raw_out: log("  pass1 no response"); continue
        p1 = extract_json(raw_out)
        if not p1: log(f"  pass1 bad json: {raw_out[:150]}"); continue
        pat1 = p1.get("pattern", "none")
        pat_conf = p1.get("pattern_confidence", 0)
        log(f"  Pass 1 ({provider}): pattern={pat1} conf={pat_conf} bias={p1.get('pattern_bias')} "
            f"t1h={p1.get('trend_1h')} t4h={p1.get('trend_4h')}")

        # ALWAYS send Pass 1 raw chart to Telegram so user sees what AI saw
        tg_send_photo(raw_path,
                      f"#{ci+1} P1 RAW @ {cand_time.strftime('%m-%d %H:%M')} "
                      f"{cand['type']} {cand['level']:.2f} touch#{cand['touch_n']}\n"
                      f"AI: {pat1} conf={pat_conf} bias={p1.get('pattern_bias')}")

        if not pat1 or str(pat1).lower() == "none" or (pat_conf or 0) < MIN_PAT_CONF_P1:
            log(f"  pattern={pat1} conf={pat_conf} < {MIN_PAT_CONF_P1} — skip")
            continue

        marked_path = f"/tmp/pass2_{ci}.png"
        render_chart(b4h, b1h, markup=p1,
                     title=f"XAUUSD MARKED — {cand_time.strftime('%Y-%m-%d %H:%M UTC')}",
                     out_path=marked_path)
        log("  Pass 2 → AI (adversarial)...")
        p2_raw, provider2 = ai_call(img_to_b64(marked_path), PASS2_PROMPT)
        if not p2_raw: log("  pass2 no response"); continue
        p2 = extract_json(p2_raw)
        if not p2: log(f"  pass2 bad json: {p2_raw[:150]}"); continue
        log(f"  Pass 2 ({provider2}): decision={p2.get('decision')} conf={p2.get('confidence')} "
            f"pattern={p2.get('pattern')} drawing_ok={p2.get('drawing_correct')} "
            f"textbook={p2.get('pattern_textbook')}")

        if not p2.get("drawing_correct"):
            log("  ✗ drawing_correct=false")
            tg_send_photo(marked_path, f"#{ci+1} P2 REJECTED: drawing_correct=false")
            continue
        if not p2.get("pattern_textbook"):
            log("  ✗ pattern_textbook=false")
            tg_send_photo(marked_path, f"#{ci+1} P2 REJECTED: not textbook")
            continue
        if p2.get("decision") not in ("BUY", "SELL"):
            log(f"  ✗ decision={p2.get('decision')}")
            tg_send_photo(marked_path, f"#{ci+1} P2 WAIT")
            continue
        if (p2.get("confidence") or 0) < 70:
            log(f"  ✗ conf {p2.get('confidence')} < 70")
            tg_send_photo(marked_path, f"#{ci+1} P2 conf too low")
            continue

        news, evt = check_news_blackout(cand_time)
        if news:
            log(f"  ✗ news blackout ({evt})")
            tg_send_photo(marked_path, f"#{ci+1} P2 news blackout ({evt})")
            continue

        decision = p2["decision"]
        entry = float(p2.get("entry") or 0)
        sl    = float(p2.get("sl") or 0)
        tp    = float(p2.get("tp") or 0)
        pattern = p2.get("pattern") or pat1
        trend_1h = p1.get("trend_1h", "RANGE")

        ok, reasons, validated = validate_decision(
            decision, pattern, entry, sl, tp, trend_1h,
            p1.get("trend_4h", "RANGE"), equity)
        if not ok:
            log(f"  ✗ validation: {reasons}")
            tg_send_photo(marked_path, f"#{ci+1} P2 validation failed: {', '.join(reasons)}")
            continue

        entry, sl, tp, rr = (validated["entry"], validated["sl"],
                             validated["tp"], validated["rr"])
        sizing = validated["sizing"]
        log(f"  ✓ validated: {decision} E={entry:.2f} SL={sl:.2f} TP={tp:.2f} "
            f"RR={rr:.2f} mode={sizing['mode']} risk=${sizing['risk_usd']:.2f}")

        ctx_15m = slice_before(bars_15m, cand_time, 48)
        rej_ok, rej_reason = check_15m_rejection(ctx_15m, decision, entry, sl)
        log(f"  15m rejection: {rej_ok} ({rej_reason})")
        if not rej_ok:
            tg_send_photo(marked_path, f"#{ci+1} P2 no 15m rejection wick")
            continue

        layers = build_layers_for_sim(decision, entry, sl, tp, sizing)
        fut = slice_after(bars_15m, cand_time, MAX_HOLD_BARS)
        if not fut:
            log("  no future bars"); continue
        states = simulate_trade(fut, decision, layers, sl)
        pnl = compute_pnl(decision, states)
        new_equity = equity + pnl
        wins   = sum(1 for s in states if s["exit_type"] == "TP" and s.get("activated"))
        losses = sum(1 for s in states if s["exit_type"] == "SL" and s.get("activated"))
        log(f"  Sim: pnl={pnl:+.2f} equity {equity:.2f} → {new_equity:.2f} (TP={wins} SL={losses})")

        trade_path = f"/tmp/trade_{ci}.png"
        render_chart(b4h, b1h, markup=p1,
                     trade={"entry": entry, "sl": sl, "tp": tp},
                     title=(f"TRADE {decision} {pattern} | E={entry:.2f} SL={sl:.2f} "
                            f"TP={tp:.2f} | PnL {pnl:+.2f}"),
                     out_path=trade_path)

        tg_send_photo(marked_path, f"#{ci+1} P2 {provider2} — {decision} conf={p2.get('confidence')} RR={rr:.2f}")
        tg_send_photo(trade_path,  f"#{ci+1} TRADE {decision} @{entry:.2f} SL{sl:.2f} TP{tp:.2f} → PnL {pnl:+.2f}")

        results.append({
            "cand": ci + 1, "time": cand_time.isoformat(),
            "decision": decision, "pattern": pattern,
            "entry": entry, "sl": sl, "tp": tp, "rr": rr,
            "confidence": p2.get("confidence"),
            "mode": sizing["mode"], "risk_usd": sizing["risk_usd"],
            "pnl": pnl, "equity_after": new_equity,
            "wins": wins, "losses": losses,
        })
        equity = new_equity
        time.sleep(1.5)

    log("\n=== FINAL REPORT ===")
    lines = ["*King GBM v10.4 — Test Run*",
             f"Start: ${START_EQUITY:.2f}  →  End: ${equity:.2f}",
             f"Trades: {len(results)}"]
    if results:
        for r in results:
            lines.append(
                f"#{r['cand']} {r['time'][:16]} | {r['decision']} {r['pattern']} | "
                f"E{r['entry']:.2f} SL{r['sl']:.2f} TP{r['tp']:.2f} | "
                f"RR{r['rr']:.2f} | {r['mode']} | PnL {r['pnl']:+.2f} | ${r['equity_after']:.2f}")
        lines.append(f"*Total PnL: {sum(r['pnl'] for r in results):+.2f}*")
    else:
        lines.append("No setups validated this run.")
    report = "\n".join(lines)
    log(report)
    tg_send_msg(report)

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log(f"FATAL: {e}")
        log(traceback.format_exc())
        tg_send_msg(f"v10.4 fatal: {e}")
        sys.exit(1)
