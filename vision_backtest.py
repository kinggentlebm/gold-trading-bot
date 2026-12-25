#!/usr/bin/env python3
"""
King GBM Gold Scalper Bot — v10.1 (AI-first two-pass + safe Gate.io TradFi fetch)

FIX in v10.1:
- Gate.io TradFi klines: cap limit <= 100, paginate safely, print server error body
- If 4h interval is rejected by Gate.io, fetch 1h and resample to 4H automatically
- No crash at startup; fallback logic for 4H / 1H / 15M
"""

import os, sys, json, time, io, re, base64, traceback
from datetime import datetime, timezone
from typing import Optional

import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

# ---------------- CONFIG ----------------
GATE_BASE = "https://api.gateio.ws/api/v4"
SYMBOL = "XAUUSD"

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL   = os.getenv("GROQ_MODEL", "qwen/qwen3-vl-27b-instruct")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODELS = ["gemini-2.5-flash-lite", "gemini-2.5-flash"]
TG_TOKEN   = os.getenv("TG_TOKEN", "")
TG_CHAT_ID = os.getenv("TG_CHAT_ID", "")

START_EQUITY   = 10.0
SPREAD         = 0.27
MAX_CANDIDATES = 5
SAMPLE_DAYS    = 30
PIP            = 0.10
MIN_SL_PIPS    = 15.0
NEWS_HALF_S    = 1800

GATE_LIMIT_MAX = 100  # Gate.io TradFi safe max

INTERVAL_SECONDS = {
    "1m": 60, "5m": 300, "15m": 900, "30m": 1800,
    "1h": 3600, "4h": 14400, "1d": 86400,
}

def log(*a):
    print(*a, flush=True)

# ---------------- HTTP / DATA ----------------
def _parse_gate_rows(rows):
    out = []
    for row in rows:
        try:
            if isinstance(row, list):
                # Gate klines often: [timestamp, open, high, low, close, volume, ...]
                # Some endpoints put volume/open differently; handle common formats.
                t = row[0]
                o, h, l, c = float(row[1]), float(row[2]), float(row[3]), float(row[4])
            else:
                t  = row.get("t") or row.get("time") or row.get("timestamp")
                o  = float(row.get("o") or row.get("open"))
                h  = float(row.get("h") or row.get("high"))
                l  = float(row.get("l") or row.get("low"))
                c  = float(row.get("c") or row.get("close"))
            if isinstance(t, str) and not t.replace(".", "").isdigit():
                # ISO string fallback
                dt = datetime.fromisoformat(t.replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
            else:
                ts = float(t)
                if ts > 1e12:
                    ts = ts / 1000.0
                dt = datetime.fromtimestamp(ts, tz=timezone.utc)
            out.append({"time": dt, "open": o, "high": h, "low": l, "close": c})
        except Exception:
            continue
    out.sort(key=lambda b: b["time"])
    return out

def fetch_klines_raw(interval, limit=100, from_ts=None, to_ts=None):
    """
    Single Gate.io TradFi klines request.
    Returns (bars, error_text).
    """
    url = f"{GATE_BASE}/tradfi/symbols/{SYMBOL}/klines"
    params = {"interval": interval, "limit": int(min(limit, GATE_LIMIT_MAX))}
    if from_ts is not None:
        params["from"] = int(from_ts)
    if to_ts is not None:
        params["to"] = int(to_ts)

    try:
        r = requests.get(url, params=params, timeout=30)
        if r.status_code != 200:
            return [], f"HTTP {r.status_code} {r.text[:300]}"
        data = r.json()
        bars = _parse_gate_rows(data if isinstance(data, list) else [])
        return bars, None
    except Exception as e:
        return [], f"{type(e).__name__}: {e}"

def resample_1h_to_4h(bars_1h):
    """Aggregate 1h bars into 4H UTC buckets (00,04,08,12,16,20)."""
    buckets = {}
    for b in bars_1h:
        dt = b["time"]
        bucket_hour = (dt.hour // 4) * 4
        bucket_time = dt.replace(hour=bucket_hour, minute=0, second=0, microsecond=0)
        if bucket_time not in buckets:
            buckets[bucket_time] = {
                "time": bucket_time,
                "open": b["open"],
                "high": b["high"],
                "low": b["low"],
                "close": b["close"],
            }
        else:
            cur = buckets[bucket_time]
            cur["high"] = max(cur["high"], b["high"])
            cur["low"]  = min(cur["low"],  b["low"])
            cur["close"] = b["close"]
    out = sorted(buckets.values(), key=lambda x: x["time"])
    return out

def fetch_klines_paginated(interval, start_ts, end_ts, max_bars=4000):
    """
    Paginate with limit=100. Gate TradFi may return most recent or earliest in window;
    handle both by checking timestamps and advancing cursor.
    """
    all_bars = []
    step_sec = INTERVAL_SECONDS.get(interval, 900)
    cursor = int(start_ts)
    end_ts = int(end_ts)

    attempts = 0
    while cursor < end_ts and len(all_bars) < max_bars and attempts < 80:
        attempts += 1
        to_win = min(end_ts, cursor + step_sec * GATE_LIMIT_MAX)
        chunk, err = fetch_klines_raw(interval, limit=GATE_LIMIT_MAX,
                                      from_ts=cursor, to_ts=to_win)
        if err:
            log(f"  fetch {interval} err from={cursor} to={to_win}: {err}")
            # try without from/to as simple fallback once
            if attempts == 1:
                chunk, err2 = fetch_klines_raw(interval, limit=GATE_LIMIT_MAX)
                if err2:
                    log(f"  simple fallback {interval} err: {err2}")
                    break
                else:
                    all_bars.extend(chunk)
                    break
            else:
                break

        if not chunk:
            cursor = to_win + 1
            continue

        all_bars.extend(chunk)
        last_ts = int(chunk[-1]["time"].timestamp())
        first_ts = int(chunk[0]["time"].timestamp())

        if last_ts <= cursor:
            # server returned old window or unsupported from/to semantics
            cursor = to_win + 1
        else:
            # advance to after the last bar returned
            cursor = last_ts + 1
            # avoid infinite loop if chunk gave future bars > end_ts
            if first_ts >= end_ts:
                break

    # dedupe & sort
    seen = {}
    for b in all_bars:
        seen[b["time"]] = b
    out = sorted(seen.values(), key=lambda b: b["time"])[-max_bars:]

    # If pagination failed to give enough, try simple recent fetch limit 100
    if len(out) < 20:
        recent, err = fetch_klines_raw(interval, limit=GATE_LIMIT_MAX)
        if err:
            log(f"  recent fallback {interval} err: {err}")
        elif recent:
            out = recent
    return out

def fetch_data_robust():
    """
    Fetch 4H, 1H, 15M robustly:
    - Try 4h directly (limit 100).
    - If 4h rejected/invalid, fetch 1h and resample to 4H.
    - Fetch 1H paginated (limit 100).
    - Fetch 15M paginated (limit 100).
    """
    now_ts = int(datetime.now(timezone.utc).timestamp())
    start_ts = now_ts - SAMPLE_DAYS * 86400

    log("Fetching 4H...")
    bars_4h, err4 = fetch_klines_raw("4h", limit=GATE_LIMIT_MAX)
    if err4 or len(bars_4h) < 20:
        log(f"  4h direct failed ({err4 or 'too few bars'}) → fetching 1h to resample 4H")
        bars_1h_for_4h = fetch_klines_paginated("1h", start_ts, now_ts, max_bars=400)
        bars_4h = resample_1h_to_4h(bars_1h_for_4h)
        log(f"  resampled 4H bars: {len(bars_4h)}")
    else:
        log(f"  4H bars: {len(bars_4h)}")

    log("Fetching 1H...")
    bars_1h = fetch_klines_paginated("1h", start_ts, now_ts, max_bars=500)
    log(f"  1H bars: {len(bars_1h)}")

    log("Fetching 15M...")
    bars_15m = fetch_klines_paginated("15m", start_ts, now_ts, max_bars=4000)
    log(f"  15M bars: {len(bars_15m)}")

    if bars_1h and bars_15m:
        log(f"  1H range:  {bars_1h[0]['time']} → {bars_1h[-1]['time']}")
        log(f"  15M range: {bars_15m[0]['time']} → {bars_15m[-1]['time']}")

    return bars_4h, bars_1h, bars_15m

# ---------------- CHART ----------------
def _draw_ohlc(ax, bars, label):
    if not bars:
        ax.set_title(f"{label} — no data")
        return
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
    ymin = min(b["low"] for b in bars)
    ymax = max(b["high"] for b in bars)
    pad = (ymax - ymin) * 0.03 or 0.5
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.set_ylabel("USD/oz", fontsize=8)
    ax.set_title(label, fontsize=9, loc="left")
    ax.grid(True, alpha=0.25, linestyle="--", linewidth=0.4)

def _parse_ts(s):
    if s is None:
        return None
    if isinstance(s, (int, float)):
        return datetime.fromtimestamp(float(s) / (1000 if s > 1e10 else 1), tz=timezone.utc)
    s = str(s).strip()
    for fmt in ("%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%dT%H:%M:%SZ", "%Y-%m-%dT%H:%M:%S",
                "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            dt = datetime.strptime(s, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt
        except Exception:
            continue
    return None

def _find_idx(bars, ts):
    if ts is None or not bars:
        return None
    best_i, best_d = None, None
    for i, b in enumerate(bars):
        d = abs((b["time"] - ts).total_seconds())
        if best_d is None or d < best_d:
            best_d, best_i = d, i
    return best_i

def _draw_markup(ax, bars, markup, panel):
    if not bars:
        return
    for tl in (markup.get("trendlines") or []):
        if tl.get("panel") and tl["panel"].lower() != panel:
            continue
        p1, p2 = tl.get("p1"), tl.get("p2")
        if not p1 or not p2:
            continue
        i1 = _find_idx(bars, _parse_ts(p1.get("t")))
        i2 = _find_idx(bars, _parse_ts(p2.get("t")))
        if i1 is None or i2 is None:
            continue
        y1, y2 = p1.get("p"), p2.get("p")
        if y1 is None or y2 is None:
            continue
        ax.plot([i1, i2], [y1, y2], color="#1e88e5", linewidth=1.6, alpha=0.9)
        if tl.get("label"):
            ax.text((i1 + i2) / 2, (y1 + y2) / 2, tl["label"], color="#1e88e5",
                    fontsize=7, bbox=dict(boxstyle="round,pad=0.2", fc="white",
                                          ec="#1e88e5", alpha=0.75))
    for z in (markup.get("snr") or []):
        if z.get("panel") and z["panel"].lower() != panel:
            continue
        lo, hi = z.get("price_lo"), z.get("price_hi")
        if lo is None or hi is None:
            continue
        if lo > hi:
            lo, hi = hi, lo
        x0 = _find_idx(bars, _parse_ts(z.get("t_from"))) if z.get("t_from") else 0
        x1 = _find_idx(bars, _parse_ts(z.get("t_to"))) if z.get("t_to") else len(bars) - 1
        if x0 is None:
            x0 = 0
        if x1 is None:
            x1 = len(bars) - 1
        if x0 > x1:
            x0, x1 = x1, x0
        color = "#66bb6a" if "support" in str(z.get("type", "")).lower() else "#ef5350"
        ax.add_patch(Rectangle((x0, lo), max(1, x1 - x0), hi - lo, facecolor=color,
                               edgecolor=color, alpha=0.18, linewidth=0.8))

def _draw_trade_lines(ax, trade):
    if not trade:
        return
    for key, color, lbl in [("entry", "#2196f3", "E"),
                            ("sl", "#ef5350", "SL"),
                            ("tp", "#66bb6a", "TP")]:
        v = trade.get(key)
        if v is None:
            continue
        ax.axhline(v, color=color, linewidth=1.2, linestyle="--", alpha=0.85)
        xlim = ax.get_xlim()
        x_pos = xlim[0] + (xlim[1] - xlim[0]) * 0.02
        ax.text(x_pos, v, f"{lbl} {v:.2f}", color=color, fontsize=8,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, alpha=0.85))

def render_chart(bars_4h, bars_1h, markup=None, trade=None,
                 title="XAUUSD", out_path="/tmp/chart.png"):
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
def call_groq(image_b64, text, max_retries=3):
    if not GROQ_API_KEY:
        raise RuntimeError("GROQ_API_KEY missing")
    url = "https://api.groq.com/openai/v1/chat/completions"
    headers = {"Authorization": f"Bearer {GROQ_API_KEY}", "Content-Type": "application/json"}
    payload = {
        "model": GROQ_MODEL,
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_b64}"}}
        ]}],
        "temperature": 0.05,
        "max_tokens": 2000,
        "response_format": {"type": "json_object"},
    }
    last_err = None
    for attempt in range(max_retries):
        try:
            r = requests.post(url, headers=headers, json=payload, timeout=90)
            if r.status_code == 429:
                wait = 4 * (2 ** attempt)
                log(f"  Groq 429, sleep {wait}s")
                time.sleep(wait)
                continue
            if r.status_code != 200:
                raise RuntimeError(f"Groq HTTP {r.status_code}: {r.text[:300]}")
            return r.json()["choices"][0]["message"]["content"]
        except Exception as e:
            last_err = e
            time.sleep(2)
    raise RuntimeError(f"Groq failed: {last_err}")

def call_gemini(image_b64, text, max_retries=3):
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY missing")
    last_err = None
    for model in GEMINI_MODELS:
        url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
               f"{model}:generateContent?key={GEMINI_API_KEY}")
        payload = {
            "contents": [{"parts": [
                {"text": text},
                {"inline_data": {"mime_type": "image/png", "data": image_b64}}
            ]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.05}
        }
        for attempt in range(max_retries):
            try:
                r = requests.post(url, json=payload, timeout=90)
                if r.status_code == 429:
                    wait = 5 * (2 ** attempt)
                    log(f"  Gemini 429 on {model}, sleep {wait}s")
                    time.sleep(wait)
                    continue
                if r.status_code != 200:
                    raise RuntimeError(f"Gemini HTTP {r.status_code}: {r.text[:300]}")
                return r.json()["candidates"][0]["content"]["parts"][0]["text"]
            except Exception as e:
                last_err = e
                time.sleep(2)
    raise RuntimeError(f"Gemini failed: {last_err}")

def ai_call(image_b64, text):
    try:
        out = call_groq(image_b64, text)
        if out:
            return out, "groq"
    except Exception as e:
        log(f"  Groq error: {e}")
    try:
        out = call_gemini(image_b64, text)
        if out:
            return out, "gemini"
    except Exception as e:
        log(f"  Gemini error: {e}")
    return None, None

def extract_json(text):
    if not text:
        return None
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*", "", t)
    t = re.sub(r"\s*```$", "", t)
    try:
        return json.loads(t)
    except Exception:
        pass
    i, j = t.find("{"), t.rfind("}")
    if i >= 0 and j > i:
        try:
            return json.loads(t[i:j+1])
        except Exception:
            pass
    return None

# ---------------- PROMPTS ----------------
PASS1_PROMPT = """You are King, a professional XAUUSD scalper teacher.

Chart: TOP panel = 4H, BOTTOM panel = 1H. X axis = time (UTC). Y axis = price (USD/oz).

Read RAW price action only. Identify structure, textbook pattern, key SNR zones,
and trendlines with EXACT endpoints.

Rules:
- Only name a pattern if it is TEXTBOOK (clear swing points, clean geometry).
- Trendline endpoints MUST be at real swing points visible in the data.
- SNR zones: 2+ rejection touches. Give lo/hi around the zone.
- If nothing textbook, set pattern to "none".

Return STRICT JSON only:
{
  "pattern": "none or pattern name",
  "pattern_bias": "BUY or SELL or NONE",
  "trend_4h": "UP or DOWN or RANGE",
  "trend_1h": "UP or DOWN or RANGE",
  "trendlines": [
    {"label": "descending resistance", "panel": "4h",
     "p1": {"t": "2024-01-01T00:00:00Z", "p": 2050.0},
     "p2": {"t": "2024-01-15T00:00:00Z", "p": 2030.0}}
  ],
  "snr": [
    {"type": "resistance", "price_lo": 2045.0, "price_hi": 2050.0,
     "t_from": "2024-01-05T00:00:00Z", "t_to": "2024-01-20T00:00:00Z",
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
    if not pattern:
        return None
    p = pattern.lower()
    for k, v in PATTERN_BIAS.items():
        if k in p:
            return v
    return None

def check_pattern_direction(pattern, decision):
    b = pattern_bias(pattern)
    return True if b is None else (b == decision)

def check_news_blackout(dt):
    if dt is None:
        return False, None
    if dt.weekday() == 4:
        t0 = dt.replace(hour=13, minute=30, second=0, microsecond=0)
        if abs((dt - t0).total_seconds()) <= NEWS_HALF_S:
            return True, "NFP"
    if dt.weekday() == 2:
        t0 = dt.replace(hour=19, minute=0, second=0, microsecond=0)
        if abs((dt - t0).total_seconds()) <= NEWS_HALF_S:
            return True, "FOMC"
    return False, None

def check_15m_rejection(bars_15m, direction, entry, sl):
    if not bars_15m or len(bars_15m) < 3:
        return False, "insufficient_15m"
    trs = []
    for i in range(1, len(bars_15m)):
        b, pc = bars_15m[i], bars_15m[i - 1]["close"]
        trs.append(max(b["high"] - b["low"], abs(b["high"] - pc), abs(b["low"] - pc)))
    atr = sum(trs[-14:]) / min(14, len(trs)) if trs else 0.0
    if atr <= 0:
        return False, "atr_zero"
    near_zone = lambda p: (abs(p - sl) <= 2.2 * atr) or (abs(p - entry) <= 2.2 * atr)
    for b in bars_15m[-10:]:
        rng = b["high"] - b["low"]
        if rng <= 0:
            continue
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
                return {"mode": "low",
                        "layers": [{"lots": oz / 100.0, "oz": oz}],
                        "sl_dist": sl_dist_usd,
                        "risk_usd": oz * loss_per_oz,
                        "max_risk_frac": max_risk_frac}
        return None

    if low_mode:
        return _low_fallback()

    for combo in ([3, 3, 5], [3, 3, 3]):
        if sum(combo) * loss_per_oz <= max_risk_usd:
            return {"mode": "high",
                    "layers": [{"lots": oz / 100.0, "oz": float(oz), "level": f"L{i+1}"}
                               for i, oz in enumerate(combo)],
                    "sl_dist": sl_dist_usd,
                    "risk_usd": sum(combo) * loss_per_oz,
                    "max_risk_frac": max_risk_frac}
    return _low_fallback()

def validate_decision(decision, pattern, entry, sl, tp,
                      trend_1h, trend_4h, equity):
    reasons = []
    if decision not in ("BUY", "SELL"):
        return False, ["decision_not_trade"], None
    if not check_pattern_direction(pattern, decision):
        return False, [f"pattern_direction_contradiction:{pattern}->{decision}"], None
    if trend_1h == "UP" and decision == "SELL":
        return False, ["1h_trend_up_vs_sell"], None
    if trend_1h == "DOWN" and decision == "BUY":
        return False, ["1h_trend_down_vs_buy"], None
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
        rr = 3.0
        reasons.append("rr_trimmed_to_3R")
    sizing = compute_sizing(equity, sl_dist)
    if sizing is None:
        return False, ["lockout_even_1oz_over_cap"], None
    return True, reasons, {"sizing": sizing, "entry": entry,
                           "sl": sl, "tp": tp, "rr": rr}

# ---------------- SIM ----------------
def build_layers_for_sim(direction, entry, sl, tp, sizing):
    if sizing["mode"] == "low":
        return [{"oz": l["oz"], "entry": entry, "tp": tp} for l in sizing["layers"]]
    layers_out = []
    sl_dist = abs(entry - sl)
    if direction == "BUY":
        l2_entry = entry - 0.35 * sl_dist
        l3_entry = entry - 0.70 * sl_dist
    else:
        l2_entry = entry + 0.35 * sl_dist
        l3_entry = entry + 0.70 * sl_dist
    ls = sizing["layers"]
    layers_out.append({"oz": ls[0]["oz"], "entry": entry, "tp": tp})
    layers_out.append({"oz": ls[1]["oz"], "entry": l2_entry, "tp": entry})
    layers_out.append({"oz": ls[2]["oz"], "entry": l3_entry, "tp": l2_entry})
    return layers_out

def simulate_trade(future_bars, direction, layers, sl):
    states = [{"oz": l["oz"], "entry": l["entry"], "tp": l["tp"],
               "active": (i == 0), "closed": False,
               "exit_price": None, "exit_type": None}
              for i, l in enumerate(layers)]
    any_tp_hit = False
    for bar in future_bars:
        sl_hit = (bar["low"] <= sl) if direction == "BUY" else (bar["high"] >= sl)
        if sl_hit:
            for s in states:
                if s["active"] and not s["closed"]:
                    s["closed"] = True
                    s["exit_price"] = sl
                    s["exit_type"] = "SL"
            break
        for s in states:
            if s["active"] and not s["closed"]:
                hit = (bar["high"] >= s["tp"]) if direction == "BUY" else (bar["low"] <= s["tp"])
                if hit:
                    s["closed"] = True
                    s["exit_price"] = s["tp"]
                    s["exit_type"] = "TP"
                    any_tp_hit = True
        if not any_tp_hit:
            for s in states:
                if not s["active"] and not s["closed"]:
                    if bar["low"] <= s["entry"] <= bar["high"]:
                        s["active"] = True
        if all(s["closed"] for s in states):
            break
    last_close = future_bars[-1]["close"] if future_bars else None
    for s in states:
        if not s["closed"] and last_close is not None:
            s["closed"] = True
            s["exit_price"] = last_close
            s["exit_type"] = "TIMEOUT"
    return states

def compute_pnl(direction, states):
    pnl = 0.0
    for s in states:
        if s["exit_price"] is None:
            continue
        gross = (s["exit_price"] - s["entry"]) * s["oz"] if direction == "BUY" \
                else (s["entry"] - s["exit_price"]) * s["oz"]
        pnl += gross - s["oz"] * SPREAD
    return pnl

# ---------------- TELEGRAM ----------------
def tg_send_photo(path, caption=""):
    if not TG_TOKEN or not TG_CHAT_ID:
        log("  TG secrets missing")
        return
    try:
        with open(path, "rb") as f:
            r = requests.post(f"https://api.telegram.org/bot{TG_TOKEN}/sendPhoto",
                              data={"chat_id": TG_CHAT_ID, "caption": caption[:1024]},
                              files={"photo": f}, timeout=60)
        if r.status_code != 200:
            log(f"  TG photo fail: {r.status_code} {r.text[:200]}")
    except Exception as e:
        log(f"  TG photo err: {e}")

def tg_send_msg(text):
    if not TG_TOKEN or not TG_CHAT_ID:
        return
    try:
        requests.post(f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage",
                      data={"chat_id": TG_CHAT_ID, "text": text[:4000],
                            "parse_mode": "Markdown"}, timeout=30)
    except Exception as e:
        log(f"  TG msg err: {e}")

# ---------------- CANDIDATES ----------------
def pick_candidates(bars_15m, n):
    total = len(bars_15m)
    if total < 300 or n <= 0:
        return []
    start_idx, end_idx = 96, total - 200
    if end_idx <= start_idx:
        return [bars_15m[start_idx]["time"]]
    step = (end_idx - start_idx) // max(1, n)
    return [bars_15m[start_idx + i * step]["time"] for i in range(n)]

def slice_before(bars, end_time, count):
    f = [b for b in bars if b["time"] <= end_time]
    return f[-count:] if count > 0 else []

def slice_after(bars, after_time, count):
    f = [b for b in bars if b["time"] > after_time]
    return f[:count]

# ---------------- MAIN ----------------
def main():
    log("=== King GBM v10.1 ===")
    log(f"Start equity: ${START_EQUITY}")

    bars_4h, bars_1h, bars_15m = fetch_data_robust()

    if not bars_4h or not bars_1h or not bars_15m:
        log("Insufficient data after fetch")
        tg_send_msg(f"v10.1: insufficient data (4H={len(bars_4h)}, 1H={len(bars_1h)}, 15M={len(bars_15m)})")
        return

    candidates = pick_candidates(bars_15m, MAX_CANDIDATES)
    log(f"Candidates: {len(candidates)}")

    equity = START_EQUITY
    results = []

    for ci, cand_time in enumerate(candidates):
        log(f"\n--- Candidate {ci+1}/{len(candidates)} @ {cand_time} ---")
        b4h = slice_before(bars_4h, cand_time, 60)
        b1h = slice_before(bars_1h, cand_time, 80)
        if len(b4h) < 20 or len(b1h) < 20:
            log("  insufficient context")
            continue

        raw_path = f"/tmp/pass1_{ci}.png"
        render_chart(b4h, b1h, markup=None,
                     title=f"XAUUSD RAW — {cand_time.strftime('%Y-%m-%d %H:%M UTC')}",
                     out_path=raw_path)
        log("  Pass 1 → AI...")
        raw_out, provider = ai_call(img_to_b64(raw_path), PASS1_PROMPT)
        if not raw_out:
            log("  pass1 no response")
            continue
        p1 = extract_json(raw_out)
        if not p1:
            log(f"  pass1 bad json: {raw_out[:150]}")
            continue
        log(f"  Pass 1 ({provider}): pattern={p1.get('pattern')} "
            f"bias={p1.get('pattern_bias')} trend1h={p1.get('trend_1h')}")

        if not p1.get("pattern") or str(p1.get("pattern")).lower() == "none":
            log("  no pattern — skip")
            continue

        marked_path = f"/tmp/pass2_{ci}.png"
        render_chart(b4h, b1h, markup=p1,
                     title=f"XAUUSD MARKED — {cand_time.strftime('%Y-%m-%d %H:%M UTC')}",
                     out_path=marked_path)
        log("  Pass 2 → AI (adversarial)...")
        p2_raw, provider2 = ai_call(img_to_b64(marked_path), PASS2_PROMPT)
        if not p2_raw:
            log("  pass2 no response")
            continue
        p2 = extract_json(p2_raw)
        if not p2:
            log(f"  pass2 bad json: {p2_raw[:150]}")
            continue
        log(f"  Pass 2 ({provider2}): decision={p2.get('decision')} "
            f"conf={p2.get('confidence')} pattern={p2.get('pattern')}")

        if not p2.get("drawing_correct"):
            log("  ✗ drawing_correct=false")
            tg_send_photo(raw_path, f"Cand {ci+1} P1 RAW")
            tg_send_photo(marked_path, f"Cand {ci+1} P2 REJECTED: drawing_correct=false")
            continue
        if not p2.get("pattern_textbook"):
            log("  ✗ pattern_textbook=false")
            tg_send_photo(marked_path, f"Cand {ci+1} P2 REJECTED: not textbook")
            continue
        if p2.get("decision") not in ("BUY", "SELL"):
            log(f"  ✗ decision={p2.get('decision')}")
            tg_send_photo(marked_path, f"Cand {ci+1} P2 WAIT")
            continue
        if (p2.get("confidence") or 0) < 70:
            log(f"  ✗ conf {p2.get('confidence')} < 70")
            tg_send_photo(marked_path, f"Cand {ci+1} P2 conf too low")
            continue

        news, evt = check_news_blackout(cand_time)
        if news:
            log(f"  ✗ news blackout ({evt})")
            tg_send_photo(marked_path, f"Cand {ci+1} P2 news blackout ({evt})")
            continue

        decision = p2["decision"]
        entry = float(p2.get("entry") or 0)
        sl = float(p2.get("sl") or 0)
        tp = float(p2.get("tp") or 0)
        pattern = p2.get("pattern") or p1.get("pattern")
        trend_1h = p1.get("trend_1h", "RANGE")

        ok, reasons, validated = validate_decision(
            decision, pattern, entry, sl, tp, trend_1h,
            p1.get("trend_4h", "RANGE"), equity)
        if not ok:
            log(f"  ✗ validation: {reasons}")
            tg_send_photo(marked_path,
                          f"Cand {ci+1} P2 validation failed: {', '.join(reasons)}")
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
            tg_send_photo(marked_path, f"Cand {ci+1} P2 no 15m rejection wick")
            continue

        layers = build_layers_for_sim(decision, entry, sl, tp, sizing)
        fut = slice_after(bars_15m, cand_time, 300)
        if not fut:
            log("  no future bars")
            continue
        states = simulate_trade(fut, decision, layers, sl)
        pnl = compute_pnl(decision, states)
        new_equity = equity + pnl
        wins = sum(1 for s in states if s["exit_type"] == "TP")
        losses = sum(1 for s in states if s["exit_type"] == "SL")
        log(f"  Sim: pnl={pnl:+.2f} equity {equity:.2f} → {new_equity:.2f} "
            f"(TP={wins} SL={losses})")

        trade_path = f"/tmp/trade_{ci}.png"
        trade_info = {"entry": entry, "sl": sl, "tp": tp}
        render_chart(b4h, b1h, markup=p1, trade=trade_info,
                     title=(f"TRADE {decision} {pattern} | E={entry:.2f} "
                            f"SL={sl:.2f} TP={tp:.2f} | PnL {pnl:+.2f}"),
                     out_path=trade_path)

        tg_send_photo(raw_path, f"Cand {ci+1} P1 RAW — {pattern}")
        tg_send_photo(marked_path,
                      f"Cand {ci+1} P2 {provider2} — {decision} "
                      f"conf={p2.get('confidence')} RR={rr:.2f}")
        tg_send_photo(trade_path,
                      f"Cand {ci+1} TRADE {decision} @{entry:.2f} SL{sl:.2f} "
                      f"TP{tp:.2f} → PnL {pnl:+.2f}")

        results.append({
            "cand": ci + 1, "time": cand_time.isoformat(),
            "decision": decision, "pattern": pattern,
            "entry": entry, "sl": sl, "tp": tp, "rr": rr,
            "confidence": p2.get("confidence"),
            "mode": sizing["mode"], "risk_usd": sizing["risk_usd"],
            "pnl": pnl, "equity_after": new_equity,
            "wins": wins, "losses": losses,
            "layers": [{"oz": s["oz"], "entry": s["entry"], "tp": s["tp"],
                        "exit": s["exit_price"], "exit_type": s["exit_type"]}
                       for s in states],
        })
        equity = new_equity
        time.sleep(1.5)

    log("\n=== FINAL REPORT ===")
    lines = ["*King GBM v10.1 — Test Run*",
             f"Start: ${START_EQUITY:.2f}  →  End: ${equity:.2f}",
             f"Trades: {len(results)}"]
    if results:
        for r in results:
            lines.append(
                f"#{r['cand']} {r['time'][:16]} | {r['decision']} {r['pattern']} | "
                f"E{r['entry']:.2f} SL{r['sl']:.2f} TP{r['tp']:.2f} | "
                f"RR{r['rr']:.2f} | {r['mode']} | PnL {r['pnl']:+.2f} | ${r['equity_after']:.2f}")
        total_pnl = sum(r["pnl"] for r in results)
        lines.append(f"*Total PnL: {total_pnl:+.2f}*")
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
        tg_send_msg(f"v10.1 fatal: {e}")
        sys.exit(1)
