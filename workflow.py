"""
MacroPilot AI - multi-agent workflow engine.

Analytical decision support & simulated paper-execution desk ONLY.
No broker connection, no MetaTrader, no real-money order execution.

Pipeline (dependency graph, run by WorkflowEngine):
  Stage A  market_data | macro | news | sentiment | institutional  (parallel)
  Stage B  technical | orderflow | reversal                        (after market_data)
  Stage C  strategy -> outcome (trade-outcome simulation)
                    -> risk (independent veto)
           profit_protection (paper / recorded positions)
  Stage D  llm_review (6 independent reviewers across free LLMs)
  Stage E  supervisor (final, auditable decision)
  Stage F  monitoring = engine re-run on an interval + alert diffing
"""
from __future__ import annotations

import html
import io
import json
import math
import os
import re
import sqlite3
import sys
import threading
import time
import traceback
import uuid
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import requests

UTC = timezone.utc
UA = {"User-Agent": "Mozilla/5.0 MacroPilotAI/3.0"}


def utcnow() -> datetime:
    return datetime.now(UTC)


def iso(dt: Optional[datetime] = None) -> str:
    return (dt or utcnow()).strftime("%Y-%m-%dT%H:%M:%SZ")


def to_pkt(ts) -> str:
    t = pd.Timestamp(ts)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return t.tz_convert("Asia/Karachi").strftime("%d %b %H:%M PKT")


def get_secret(name: str, default: str = "") -> str:
    v = os.environ.get(name)
    if v:
        return v
    try:
        import streamlit as st  # type: ignore
        return str(st.secrets.get(name, default))
    except Exception:
        return default


_SECRET_RE = re.compile(r"(apikey|api_key|key|token|access_token)=[^&\s'\"]+", re.I)


def redact(x: Any) -> str:
    return _SECRET_RE.sub(r"\1=***", str(x))


# ----------------------------------------------------------------------------
# Instruments: (yahoo symbol, class, base, quote, twelvedata symbol, assumed spread)
# ----------------------------------------------------------------------------
INSTR: Dict[str, tuple] = {
    "EURUSD": ("EURUSD=X", "fx", "EUR", "USD", "EUR/USD", 0.00012),
    "GBPUSD": ("GBPUSD=X", "fx", "GBP", "USD", "GBP/USD", 0.00015),
    "USDJPY": ("USDJPY=X", "fx", "USD", "JPY", "USD/JPY", 0.015),
    "USDCHF": ("USDCHF=X", "fx", "USD", "CHF", "USD/CHF", 0.00018),
    "AUDUSD": ("AUDUSD=X", "fx", "AUD", "USD", "AUD/USD", 0.00015),
    "NZDUSD": ("NZDUSD=X", "fx", "NZD", "USD", "NZD/USD", 0.0002),
    "USDCAD": ("USDCAD=X", "fx", "USD", "CAD", "USD/CAD", 0.00018),
    "EURGBP": ("EURGBP=X", "fx", "EUR", "GBP", "EUR/GBP", 0.00015),
    "EURJPY": ("EURJPY=X", "fx", "EUR", "JPY", "EUR/JPY", 0.025),
    "GBPJPY": ("GBPJPY=X", "fx", "GBP", "JPY", "GBP/JPY", 0.035),
    "XAUUSD": ("GC=F", "commodity", "XAU", "USD", "XAU/USD", 0.35),
    "XAGUSD": ("SI=F", "commodity", "XAG", "USD", "XAG/USD", 0.03),
    "WTI": ("CL=F", "commodity", "WTI", "USD", "WTI/USD", 0.04),
    "BRENT": ("BZ=F", "commodity", "BRENT", "USD", "BRENT/USD", 0.04),
    "NATGAS": ("NG=F", "commodity", "NG", "USD", "NG/USD", 0.004),
    "BTCUSD": ("BTC-USD", "crypto", "BTC", "USD", "BTC/USD", 15.0),
    "ETHUSD": ("ETH-USD", "crypto", "ETH", "USD", "ETH/USD", 1.5),
    "DXY": ("DX-Y.NYB", "ref", "USD", "", None, 0.0),
    "VIX": ("^VIX", "ref", "", "", None, 0.0),
    "SPX": ("^GSPC", "ref", "", "", None, 0.0),
}
TRADABLE = [k for k, v in INSTR.items() if v[1] != "ref"]
FX_SYMBOLS = [k for k, v in INSTR.items() if v[1] == "fx"]
COMMODITY_SYMBOLS = [k for k, v in INSTR.items() if v[1] == "commodity"]
CRYPTO_SYMBOLS = [k for k, v in INSTR.items() if v[1] == "crypto"]

TF_MAP = {
    "1mo": ("1mo", "10y"),
    "1wk": ("1wk", "5y"),
    "1d": ("1d", "2y"),
    "4h": ("1h", "365d"),
    "1h": ("1h", "180d"),
    "15m": ("15m", "30d"),
    "5m": ("5m", "30d"),
    "1m": ("1m", "5d"),
}
TF_TTL = {"1m": 20, "5m": 60, "15m": 120, "1h": 300, "4h": 600, "1d": 1800, "1wk": 3600, "1mo": 3600}
TF_WEIGHT = {"1mo": 2.0, "1wk": 3.0, "1d": 3.0, "4h": 3.0, "1h": 2.0, "15m": 1.0, "5m": 0.5, "1m": 0.25}


@dataclass
class Config:
    symbols: List[str] = field(default_factory=lambda: ["EURUSD", "GBPUSD", "USDJPY", "XAUUSD", "BTCUSD"])
    timeframes: List[str] = field(default_factory=lambda: ["1wk", "1d", "4h", "1h", "15m", "5m"])
    equity: float = 10000.0
    risk_per_trade_pct: float = 0.5
    max_daily_risk_pct: float = 2.0
    max_positions: int = 3
    min_rr: float = 1.8
    tp_multiples: tuple = (1.5, 2.5, 4.0)
    sl_atr_mult: float = 1.5
    horizon_bars: int = 24
    min_sample: int = 15
    min_tstat: float = 0.5
    mc_paths: int = 1500
    stale_factor: float = 3.0
    news_block_minutes: int = 60
    require_news_clear: bool = False
    corr_limit: float = 0.85
    refresh_seconds: int = 180
    live_only: bool = False  # Practical default: allow delayed/weekend analysis while labeling freshness


# ----------------------------------------------------------------------------
# Provider health / HTTP
# ----------------------------------------------------------------------------
class Health:
    def __init__(self):
        self.d: Dict[str, dict] = {}
        self.l = threading.Lock()

    def rec(self, prov: str, ok: bool, ms: float, err: Any = ""):
        with self.l:
            s = self.d.setdefault(prov, {"ok": 0, "fail": 0, "last_ms": None, "last_error": "", "last_ts": ""})
            s["ok" if ok else "fail"] += 1
            s["last_ms"] = round(ms)
            s["last_ts"] = iso()
            if not ok:
                s["last_error"] = redact(err)[:200]


HEALTH = Health()


def http_get(prov: str, url: str, timeout: int = 12, **kw) -> requests.Response:
    t = time.time()
    try:
        headers = dict(UA)
        headers.update(kw.pop("headers", {}))
        r = requests.get(url, headers=headers, timeout=timeout, **kw)
        r.raise_for_status()
        HEALTH.rec(prov, True, (time.time() - t) * 1000)
        return r
    except Exception as e:
        HEALTH.rec(prov, False, (time.time() - t) * 1000, e)
        raise RuntimeError(redact(e)) from None


# ----------------------------------------------------------------------------
# Indicators (pure pandas/numpy - never LLM-estimated)
# ----------------------------------------------------------------------------
def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def rsi(s: pd.Series, n: int = 14) -> pd.Series:
    d = s.diff()
    up, dn = d.clip(lower=0), -d.clip(upper=0)
    rs = up.ewm(alpha=1 / n, adjust=False).mean() / dn.ewm(alpha=1 / n, adjust=False).mean().replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(50)


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df.close.shift()
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def macd(s: pd.Series):
    m = ema(s, 12) - ema(s, 26)
    sig = ema(m, 9)
    return m, sig, m - sig


def adx(df: pd.DataFrame, n: int = 14) -> pd.Series:
    up, dn = df.high.diff(), -df.low.diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    a = atr(df, n).replace(0, np.nan)
    pdi = 100 * plus.ewm(alpha=1 / n, adjust=False).mean() / a
    mdi = 100 * minus.ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean().fillna(0)


def bbands(s: pd.Series, n: int = 20, k: float = 2.0):
    m = s.rolling(n).mean()
    sd = s.rolling(n).std()
    return m + k * sd, m, m - k * sd


def vwap(df: pd.DataFrame) -> Optional[pd.Series]:
    if "volume" not in df or float(df.volume.sum()) == 0:
        return None
    tp = (df.high + df.low + df.close) / 3
    d = df.index.normalize()
    pv = (tp * df.volume).groupby(d).cumsum()
    v = df.volume.groupby(d).cumsum().replace(0, np.nan)
    return pv / v


def swings(df: pd.DataFrame, k: int = 3):
    ih = df.high == df.high.rolling(2 * k + 1, center=True).max()
    il = df.low == df.low.rolling(2 * k + 1, center=True).min()
    return ih.fillna(False), il.fillna(False)


def market_structure(df: pd.DataFrame, k: int = 3) -> dict:
    ih, il = swings(df, k)
    shs, sls = df.high[ih], df.low[il]
    if len(shs) < 2 or len(sls) < 2:
        return {"trend": "unknown", "bos": None, "choch": None, "last_swing_high": None, "last_swing_low": None}
    if shs.iloc[-1] > shs.iloc[-2] and sls.iloc[-1] > sls.iloc[-2]:
        trend = "up"
    elif shs.iloc[-1] < shs.iloc[-2] and sls.iloc[-1] < sls.iloc[-2]:
        trend = "down"
    else:
        trend = "range"
    c, lsh, lsl = df.close.iloc[-1], shs.iloc[-1], sls.iloc[-1]
    bos = choch = None
    if c > lsh:
        bos, choch = ("up", None) if trend == "up" else (None, "up" if trend == "down" else None)
    if c < lsl:
        bos, choch = ("down", None) if trend == "down" else (None, "down" if trend == "up" else None)
    return {"trend": trend, "bos": bos, "choch": choch, "last_swing_high": float(lsh), "last_swing_low": float(lsl)}


def fair_value_gaps(df: pd.DataFrame, lookback: int = 60) -> dict:
    h, l = df.high.values, df.low.values
    n = len(df)
    bull, bear = [], []
    for i in range(max(2, n - lookback), n):
        if l[i] > h[i - 2]:
            if n - 1 == i or l[i + 1:].min() > h[i - 2]:
                bull.append([float(h[i - 2]), float(l[i])])
        if h[i] < l[i - 2]:
            if n - 1 == i or h[i + 1:].max() < l[i - 2]:
                bear.append([float(h[i]), float(l[i - 2])])
    return {"bullish": bull[-3:], "bearish": bear[-3:]}


def liquidity_sweep(df: pd.DataFrame, look: int = 25) -> Optional[str]:
    if len(df) < look + 5:
        return None
    prior_hi, prior_lo = df.high.iloc[-look:-3].max(), df.low.iloc[-look:-3].min()
    c = df.close.iloc[-1]
    if df.high.iloc[-3:].max() > prior_hi and c < prior_hi:
        return "bearish_sweep_of_highs"
    if df.low.iloc[-3:].min() < prior_lo and c > prior_lo:
        return "bullish_sweep_of_lows"
    return None


def order_blocks(df: pd.DataFrame) -> dict:
    a = atr(df)
    body = df.close - df.open
    bull, bear = [], []
    for i in range(max(1, len(df) - 60), len(df)):
        if not np.isfinite(a.iloc[i]):
            continue
        if body.iloc[i] > 1.5 * a.iloc[i] and body.iloc[i - 1] < 0:
            bull.append([float(df.low.iloc[i - 1]), float(df.high.iloc[i - 1])])
        if body.iloc[i] < -1.5 * a.iloc[i] and body.iloc[i - 1] > 0:
            bear.append([float(df.low.iloc[i - 1]), float(df.high.iloc[i - 1])])
    return {"bullish": bull[-2:], "bearish": bear[-2:]}


def fib_levels(df: pd.DataFrame) -> dict:
    ih, il = swings(df, 3)
    shs, sls = df.high[ih], df.low[il]
    if shs.empty or sls.empty:
        return {}
    hi, lo = float(shs.iloc[-1]), float(sls.iloc[-1])
    rng = hi - lo
    up_leg = sls.index[-1] < shs.index[-1]
    lv = {}
    for r in (0.236, 0.382, 0.5, 0.618, 0.786):
        lv[str(r)] = hi - r * rng if up_leg else lo + r * rng
    return {"swing_high": hi, "swing_low": lo, "leg": "up" if up_leg else "down", "levels": lv}


def key_levels(df: pd.DataFrame) -> dict:
    ih, il = swings(df, 3)
    c = float(df.close.iloc[-1])
    res = sorted([float(x) for x in df.high[ih].tail(12) if x > c])[:3]
    sup = sorted([float(x) for x in df.low[il].tail(12) if x < c], reverse=True)[:3]
    return {"resistance": res, "support": sup}


def divergence(df: pd.DataFrame, ind: pd.Series, k: int = 3) -> Optional[str]:
    ih, il = swings(df, k)
    shs, sls = df.high[ih].tail(2), df.low[il].tail(2)
    if len(shs) == 2 and shs.iloc[1] > shs.iloc[0] and ind[shs.index[1]] < ind[shs.index[0]]:
        return "bearish"
    if len(sls) == 2 and sls.iloc[1] < sls.iloc[0] and ind[sls.index[1]] > ind[sls.index[0]]:
        return "bullish"
    return None


def volume_profile(df: pd.DataFrame, bins: int = 24) -> Optional[dict]:
    if "volume" not in df or float(df.volume.sum()) <= 0 or len(df) < 20:
        return None
    d = df.tail(150)
    lo, hi = float(d.low.min()), float(d.high.max())
    if hi <= lo:
        return None
    edges = np.linspace(lo, hi, bins + 1)
    tp = ((d.high + d.low + d.close) / 3).values
    vols = d.volume.values
    hist = np.zeros(bins)
    idx = np.clip(np.digitize(tp, edges) - 1, 0, bins - 1)
    for b, v in zip(idx, vols):
        hist[b] += v
    poc_i = int(np.argmax(hist))
    poc = float((edges[poc_i] + edges[poc_i + 1]) / 2)
    tot = hist.sum()
    if tot <= 0:
        return None
    order = np.argsort(hist)[::-1]
    cum, sel = 0.0, []
    for oi in order:
        sel.append(oi)
        cum += hist[oi]
        if cum >= 0.7 * tot:
            break
    val = float(edges[min(sel)])
    vah = float(edges[max(sel) + 1])
    return {"poc": round(poc, 5), "vah": round(vah, 5), "val": round(val, 5)}


def _f(x, nd=5):
    try:
        x = float(x)
        return None if not math.isfinite(x) else round(x, nd)
    except Exception:
        return None


def tf_bundle(df: pd.DataFrame) -> dict:
    c = df.close
    e = {n: ema(c, n) for n in (9, 20, 50, 100, 200)}
    sma = {n: c.rolling(n).mean() for n in (20, 50, 200)}
    r, (m, sg, h), a, at = rsi(c), macd(c), adx(df), atr(df)
    u, mid, lo = bbands(c)
    last = lambda s: float(s.iloc[-1])
    votes = []
    for cond, ok in (
        (last(e[9]) > last(e[20]), np.isfinite(last(e[9]))),
        (last(e[20]) > last(e[50]), np.isfinite(last(e[50]))),
        (last(e[50]) > last(e[100]), np.isfinite(last(e[100])) and len(df) > 110),
        (last(c) > last(e[200]), len(df) > 210),
        (last(h) > 0, True),
        (last(r) > 50, True),
    ):
        if ok:
            votes.append(1 if cond else 0)
    score = (2 * sum(votes) / len(votes) - 1) if votes else 0.0
    trend = "up" if score > 0.33 else "down" if score < -0.33 else "range"
    vw = vwap(df.tail(300))
    width = last(u) - last(lo)
    return {
        "bars": len(df), "last_close": _f(last(c)), "last_bar": str(df.index[-1]),
        "score": round(score, 3), "trend": trend,
        "ema": {str(n): _f(last(s)) for n, s in e.items()}, "sma": {str(n): _f(last(s)) for n, s in sma.items()},
        "rsi": _f(last(r), 2), "macd": _f(last(m)), "macd_signal": _f(last(sg)), "macd_hist": _f(last(h)),
        "adx": _f(last(a), 2), "atr": _f(last(at)),
        "atr_pct": _f(last(at) / last(c) * 100, 4), "bb_pos": _f((last(c) - last(lo)) / width, 3) if width else None,
        "vwap": _f(vw.iloc[-1]) if vw is not None and np.isfinite(vw.iloc[-1]) else None,
        "momentum": "bullish" if last(h) > 0 and last(r) > 50 else "bearish" if last(h) < 0 and last(r) < 50 else "mixed",
        "volatility": "high" if len(at) > 50 and last(at) > 1.5 * float(at.tail(100).mean()) else "normal",
        "structure": market_structure(df), "fvg": fair_value_gaps(df), "sweep": liquidity_sweep(df),
        "order_blocks": order_blocks(df), "fib": fib_levels(df), "levels": key_levels(df),
    }


# ----------------------------------------------------------------------------
# Multi-Strategy Core (Causal, Zero Lookahead)
# ----------------------------------------------------------------------------
def signal_events(df: pd.DataFrame, strategy_mode: str = "ALL"):
    """
    Causal rule sets (uses only data up to each bar). +1 long, -1 short, 0 none.
    Combines 3 deterministic strategies:
      1. TREND_PULLBACK: EMA20/50 alignment + RSI + ADX > 18 + pullback/fresh cross
      2. MOMENTUM_BREAKOUT: 20-bar range breakout + ADX > 20 + MACD hist alignment
      3. MEAN_REVERSION_SWEEP: Bollinger / RSI extreme + bullish/bearish rejection candle
    """
    c, o, h, l = df.close, df.open, df.high, df.low
    e20, e50, r, a, at = ema(c, 20), ema(c, 50), rsi(c), adx(df), atr(df)
    _, _, mh = macd(c)
    bu, _, bl = bbands(c, 20, 2.0)

    ev = pd.Series(0, index=df.index)
    strat_name = pd.Series("NONE", index=df.index)

    # 1) Trend Pullback
    L1 = (e20 > e50) & (c > e20) & r.between(44, 74) & (a > 18)
    S1 = (e20 < e50) & (c < e20) & r.between(26, 56) & (a > 18)
    pull_L = L1 & ((~L1.shift(1, fill_value=False)) | ((l <= e20 + 0.3 * at) & (c > o)))
    pull_S = S1 & ((~S1.shift(1, fill_value=False)) | ((h >= e20 - 0.3 * at) & (c < o)))

    # 2) Momentum Breakout
    hi20 = h.shift(1).rolling(20).max()
    lo20 = l.shift(1).rolling(20).min()
    brk_L = (c > hi20) & (mh > 0) & (a > 20) & (r < 76)
    brk_S = (c < lo20) & (mh < 0) & (a > 20) & (r > 24)

    # 3) Sweep / Band Rejection
    body = (c - o).abs() + 1e-12
    lower_wick = np.minimum(o, c) - l
    upper_wick = h - np.maximum(o, c)
    swp_L = (l < bl) & (c > bl) & (r < 42) & (lower_wick > 1.2 * body)
    swp_S = (h > bu) & (c < bu) & (r > 58) & (upper_wick > 1.2 * body)

    if strategy_mode in ("ALL", "MEAN_REVERSION_SWEEP"):
        ev[swp_L] = 1; strat_name[swp_L] = "LIQUIDITY_SWEEP_REVERSAL"
        ev[swp_S] = -1; strat_name[swp_S] = "LIQUIDITY_SWEEP_REVERSAL"
    if strategy_mode in ("ALL", "MOMENTUM_BREAKOUT"):
        ev[brk_L] = 1; strat_name[brk_L] = "MOMENTUM_BREAKOUT"
        ev[brk_S] = -1; strat_name[brk_S] = "MOMENTUM_BREAKOUT"
    if strategy_mode in ("ALL", "TREND_PULLBACK"):
        ev[pull_L] = 1; strat_name[pull_L] = "TREND_PULLBACK"
        ev[pull_S] = -1; strat_name[pull_S] = "TREND_PULLBACK"

    warmup = min(200, max(50, len(df) // 4))
    ev.iloc[:warmup] = 0
    strat_name.iloc[:warmup] = "NONE"
    return ev, at, strat_name


def simulate_events(df: pd.DataFrame, events: List[tuple], atr_arr, sl_mult: float, tps: tuple,
                    horizon: int, cost_abs: float) -> List[tuple]:
    hi, lo, cl = df.high.values, df.low.values, df.close.values
    out = []
    for i, side in events:
        if i + 1 >= len(df):
            continue
        a = atr_arr[i]
        if not np.isfinite(a) or a <= 0:
            continue
        R = sl_mult * a
        e = cl[i]
        sl = e - side * R
        tp = [e + side * m * R for m in tps]
        res: List[Optional[float]] = [None] * len(tps)
        end = min(i + horizon, len(df) - 1)
        for j in range(i + 1, end + 1):
            slhit = (lo[j] <= sl) if side == 1 else (hi[j] >= sl)
            for k, t in enumerate(tp):
                if res[k] is None:
                    tphit = (hi[j] >= t) if side == 1 else (lo[j] <= t)
                    if slhit:
                        res[k] = -1.0
                    elif tphit:
                        res[k] = float(tps[k])
            if all(x is not None for x in res):
                break
        for k in range(len(tps)):
            if res[k] is None:
                res[k] = side * (cl[end] - e) / R
        out.append((i, float(np.mean(res) - cost_abs / R)))
    return out


def dedupe(events: List[tuple], gap: int) -> List[tuple]:
    out, last = [], -10 ** 9
    for i, s in events:
        if i - last >= gap:
            out.append((i, s))
            last = i
    return out


def r_metrics(rs: List[float], bars_per_year: float = 6000.0, span_bars: Optional[int] = None) -> dict:
    n = len(rs)
    if n == 0:
        return {"n": 0}
    x = np.array(rs)
    wins, losses = x[x > 0], x[x <= 0]
    eq = np.cumsum(x)
    dd = float((np.maximum.accumulate(eq) - eq).max())
    streak = best = 0
    for v in x:
        streak = streak + 1 if v <= 0 else 0
        best = max(best, streak)
    sd = float(x.std(ddof=1)) if n > 1 else 0.0
    t = float(x.mean() / (sd / math.sqrt(n))) if sd > 0 else 0.0
    per_year = n / span_bars * bars_per_year if span_bars else n
    return {
        "n": n, "win_rate": round(float((x > 0).mean()), 3), "expectancy_R": round(float(x.mean()), 3),
        "profit_factor": round(float(wins.sum() / abs(losses.sum())), 2) if losses.sum() < 0 else None,
        "max_drawdown_R": round(dd, 2), "max_consec_losses": int(best), "tstat": round(t, 2),
        "avg_win_R": round(float(wins.mean()), 2) if len(wins) else 0.0,
        "avg_loss_R": round(float(losses.mean()), 2) if len(losses) else 0.0,
        "avg_reward_risk": round(float(wins.mean() / abs(losses.mean())), 2) if len(wins) and len(losses) and losses.mean() != 0 else None,
        "sharpe_per_trade": round(float(x.mean() / sd), 3) if sd > 0 else 0.0,
        "sharpe_annualised": round(float(x.mean() / sd * math.sqrt(per_year)), 2) if sd > 0 else 0.0,
        "total_R": round(float(x.sum()), 2),
    }


def run_backtest(df: pd.DataFrame, spread: float, cfg: Config, oos_frac: float = 0.3, strategy_mode: str = "ALL") -> dict:
    ev, at, _ = signal_events(df, strategy_mode=strategy_mode)
    events = [(i, int(s)) for i, s in enumerate(ev.values) if s != 0]
    events = dedupe(events, cfg.horizon_bars)
    sims = simulate_events(df, events, at.values, cfg.sl_atr_mult, cfg.tp_multiples, cfg.horizon_bars, spread * 1.5)
    cut = int(len(df) * (1 - oos_frac))
    all_r = [r for _, r in sims]
    is_r = [r for i, r in sims if i < cut]
    oos_r = [r for i, r in sims if i >= cut]
    return {
        "all": r_metrics(all_r, 6000.0, len(df)),
        "in_sample": r_metrics(is_r), "out_of_sample": r_metrics(oos_r),
        "equity_R": list(np.cumsum(all_r)), "bars": len(df), "split_index": cut,
        "strategy_mode": strategy_mode,
        "note": "Fixed-rule replay (no parameter fitting); OOS = most recent 30% of bars. Costs = 1.5x assumed spread.",
    }


def monte_carlo(df: pd.DataFrame, side: int, entry: float, R: float, tps: tuple, horizon: int,
                paths: int, cost_abs: float, seed: int = 7) -> dict:
    d = df.tail(1500)
    pc = d.close.shift(1)
    hr = (d.high / pc - 1).values[1:]
    lr = (d.low / pc - 1).values[1:]
    cr = (d.close / pc - 1).values[1:]
    drift = cr.mean()
    cr, hr, lr = cr - drift, hr - drift, lr - drift
    n = len(cr)
    rng = np.random.default_rng(seed)
    block = 4
    steps = math.ceil(horizon / block)
    starts = rng.integers(0, max(1, n - block), size=(paths, steps))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(paths, -1)[:, :horizon]
    price = np.full(paths, entry, dtype=float)
    sl = entry - side * R
    tp = [entry + side * m * R for m in tps]
    res = np.full((paths, len(tps)), np.nan)
    for j in range(horizon):
        h = price * (1 + hr[idx[:, j]])
        l = price * (1 + lr[idx[:, j]])
        slhit = (l <= sl) if side == 1 else (h >= sl)
        for k, t in enumerate(tp):
            open_ = np.isnan(res[:, k])
            tphit = (h >= t) if side == 1 else (l <= t)
            res[open_ & slhit, k] = -1.0
            res[open_ & ~slhit & tphit, k] = tps[k]
        price = price * (1 + cr[idx[:, j]])
    for k in range(len(tps)):
        o = np.isnan(res[:, k])
        res[o, k] = side * (price[o] - entry) / R
    tot = res.mean(axis=1) - cost_abs / R
    return {
        "p_stop_first": round(float((res[:, 0] == -1.0).mean()), 3),
        "p_tp1": round(float((res[:, 0] == tps[0]).mean()), 3),
        "p_tp2": round(float((res[:, 1] == tps[1]).mean()), 3) if len(tps) > 1 else None,
        "p_tp3": round(float((res[:, 2] == tps[2]).mean()), 3) if len(tps) > 2 else None,
        "baseline_expectancy_R": round(float(tot.mean()), 3), "paths": paths,
        "p05_R": round(float(np.percentile(tot, 5)), 2), "p95_R": round(float(np.percentile(tot, 95)), 2),
    }


# ----------------------------------------------------------------------------
# Market sessions
# ----------------------------------------------------------------------------
def market_closed(dt: Optional[datetime] = None) -> bool:
    dt = dt or utcnow()
    wd, h = dt.weekday(), dt.hour
    return (wd == 4 and h >= 22) or wd == 5 or (wd == 6 and h < 22)


def open_sessions(dt: Optional[datetime] = None) -> List[str]:
    dt = dt or utcnow()
    if market_closed(dt):
        return []
    h = dt.hour
    s = []
    if h >= 21 or h < 6:
        s.append("Sydney")
    if 0 <= h < 9:
        s.append("Tokyo")
    if 7 <= h < 16:
        s.append("London")
    if 12 <= h < 21:
        s.append("New York")
    return s


# ----------------------------------------------------------------------------
# Data store
# ----------------------------------------------------------------------------
def _norm(raw: pd.DataFrame) -> pd.DataFrame:
    if raw is None or len(raw) == 0:
        raise RuntimeError("empty dataframe")
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).lower() for c in df.columns]
    df = df[[c for c in ("open", "high", "low", "close", "volume") if c in df.columns]]
    if "volume" not in df:
        df["volume"] = 0.0
    df.index = pd.to_datetime(df.index)
    df.index = df.index.tz_localize("UTC") if df.index.tz is None else df.index.tz_convert("UTC")
    return df.dropna(subset=["open", "high", "low", "close"]).sort_index()


def yahoo_fetch(symbol: str, tf: str) -> pd.DataFrame:
    import yfinance as yf
    ticker = INSTR[symbol][0] if symbol in INSTR else symbol
    interval, period = TF_MAP[tf]
    t = time.time()
    try:
        raw = yf.download(ticker, interval=interval, period=period, progress=False, auto_adjust=False, threads=False)
        df = _norm(raw)
        HEALTH.rec("yahoo_finance", True, (time.time() - t) * 1000)
    except Exception as e:
        HEALTH.rec("yahoo_finance", False, (time.time() - t) * 1000, e)
        raise RuntimeError(f"yahoo {symbol} {tf}: {redact(e)}") from None
    if tf == "4h":
        df = df.resample("4h").agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
    return df


class DataStore:
    def __init__(self, fetcher: Optional[Callable[[str, str], pd.DataFrame]] = None):
        self.fetcher = fetcher or yahoo_fetch
        self._c: Dict[tuple, tuple] = {}
        self._l = threading.Lock()

    def get(self, symbol: str, tf: str) -> pd.DataFrame:
        key = (symbol, tf)
        with self._l:
            hit = self._c.get(key)
        if hit and time.time() - hit[0] < TF_TTL.get(tf, 300):
            return hit[1]
        df = self.fetcher(symbol, tf)
        with self._l:
            self._c[key] = (time.time(), df)
        return df

    def clear(self):
        with self._l:
            self._c.clear()


# ----------------------------------------------------------------------------
# Database (audit + versioned reports + paper/simulated positions)
# ----------------------------------------------------------------------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS reports(id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, agent TEXT, version INTEGER, ts TEXT, status TEXT, payload TEXT);
CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, run_id TEXT, level TEXT, agent TEXT, msg TEXT);
CREATE TABLE IF NOT EXISTS positions(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT, side TEXT, entry REAL, sl REAL, tp REAL,
    tp2 REAL, tp3 REAL, size REAL, risk_usd REAL, strategy TEXT,
    opened TEXT, status TEXT DEFAULT 'OPEN', close_price REAL, closed TEXT,
    partial_pct REAL DEFAULT 0.0, realized_usd REAL DEFAULT 0.0, note TEXT
);
CREATE TABLE IF NOT EXISTS runs(run_id TEXT PRIMARY KEY, ts TEXT, summary TEXT);
CREATE TABLE IF NOT EXISTS alerts(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT, run_id TEXT, severity TEXT, msg TEXT);
"""


def _jd(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


class DB:
    def __init__(self, path: Optional[str] = None):
        self.path = path or os.environ.get("MACROPILOT_DB", "macropilot.db")
        self.lock = threading.Lock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        with self.lock:
            self.conn.executescript(SCHEMA)
            # Safe schema migration for existing DBs
            cols = {r[1] for r in self.conn.execute("PRAGMA table_info(positions)").fetchall()}
            for col, typ in (("tp2", "REAL"), ("tp3", "REAL"), ("risk_usd", "REAL"),
                             ("strategy", "TEXT"), ("partial_pct", "REAL DEFAULT 0.0"), ("realized_usd", "REAL DEFAULT 0.0")):
                if col not in cols:
                    self.conn.execute(f"ALTER TABLE positions ADD COLUMN {col} {typ}")
            self.conn.commit()

    def exec(self, sql: str, args=()):
        with self.lock:
            cur = self.conn.execute(sql, args)
            self.conn.commit()
            return cur

    def q(self, sql: str, args=()) -> List[dict]:
        with self.lock:
            cur = self.conn.execute(sql, args)
            cols = [c[0] for c in cur.description]
            return [dict(zip(cols, r)) for r in cur.fetchall()]

    def next_version(self, agent: str) -> int:
        r = self.q("SELECT MAX(version) v FROM reports WHERE agent=?", (agent,))
        return int((r[0]["v"] or 0) + 1)

    def save_report(self, run_id: str, rpt: "AgentReport"):
        self.exec("INSERT INTO reports(run_id,agent,version,ts,status,payload) VALUES(?,?,?,?,?,?)",
                  (run_id, rpt.agent, rpt.version, rpt.finished or iso(), rpt.status, json.dumps(asdict(rpt), default=_jd)))

    def audit(self, run_id: str, level: str, agent: str, msg: str):
        self.exec("INSERT INTO audit(ts,run_id,level,agent,msg) VALUES(?,?,?,?,?)", (iso(), run_id, level, agent, redact(msg)[:600]))

    def add_position(self, symbol: str, side: str, entry: float, sl: float, tp: float, size: float,
                     note: str = "", tp2: Optional[float] = None, tp3: Optional[float] = None,
                     risk_usd: Optional[float] = None, strategy: str = "MANUAL"):
        self.exec(
            "INSERT INTO positions(symbol,side,entry,sl,tp,tp2,tp3,size,risk_usd,strategy,opened,note) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
            (symbol, side, entry, sl, tp, tp2, tp3, size, risk_usd, strategy, iso(), note),
        )

    def open_positions(self) -> List[dict]:
        return self.q("SELECT * FROM positions WHERE status='OPEN' ORDER BY id DESC")

    def update_position_sl(self, pid: int, new_sl: float):
        self.exec("UPDATE positions SET sl=? WHERE id=?", (float(new_sl), pid))

    def partial_close_position(self, pid: int, close_frac: float, close_price: float, realized_usd: float):
        rows = self.q("SELECT size, partial_pct, realized_usd FROM positions WHERE id=?", (pid,))
        if not rows:
            return
        r = rows[0]
        rem_size = float(r["size"]) * (1.0 - close_frac)
        new_partial = min(100.0, float(r.get("partial_pct") or 0.0) + close_frac * 100.0)
        new_realized = float(r.get("realized_usd") or 0.0) + realized_usd
        self.exec("UPDATE positions SET size=?, partial_pct=?, realized_usd=? WHERE id=?",
                  (rem_size, new_partial, new_realized, pid))

    def close_position(self, pid: int, price: float, realized_usd: Optional[float] = None):
        if realized_usd is not None:
            rows = self.q("SELECT realized_usd FROM positions WHERE id=?", (pid,))
            prev_r = float(rows[0].get("realized_usd") or 0.0) if rows else 0.0
            self.exec("UPDATE positions SET status='CLOSED', close_price=?, closed=?, realized_usd=? WHERE id=?",
                      (price, iso(), prev_r + realized_usd, pid))
        else:
            self.exec("UPDATE positions SET status='CLOSED', close_price=?, closed=? WHERE id=?", (price, iso(), pid))

    def add_alert(self, run_id: str, sev: str, msg: str):
        self.exec("INSERT INTO alerts(ts,run_id,severity,msg) VALUES(?,?,?,?)", (iso(), run_id, sev, msg))


# ----------------------------------------------------------------------------
# Agent framework
# ----------------------------------------------------------------------------
class Skip(Exception):
    pass


@dataclass
class AgentReport:
    agent: str
    title: str = ""
    stage: str = ""
    status: str = "PENDING"
    version: int = 0
    started: str = ""
    finished: str = ""
    duration_s: float = 0.0
    confidence: Optional[float] = None
    data: dict = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    logs: List[str] = field(default_factory=list)
    sources: List[str] = field(default_factory=list)
    waiting_on: List[str] = field(default_factory=list)

    def log(self, msg: str):
        self.logs.append(f"{iso()} {redact(msg)}")


class Context:
    def __init__(self, cfg: Config, store: DataStore, db: DB, reports: Optional[Dict[str, AgentReport]] = None):
        self.cfg, self.store, self.db = cfg, store, db
        self.reports: Dict[str, AgentReport] = reports if reports is not None else {}
        self.run_id = uuid.uuid4().hex[:10]
        self.lock = threading.Lock()

    def data(self, name: str) -> Optional[dict]:
        r = self.reports.get(name)
        return r.data if r and r.status in ("OK", "DEGRADED") else None

    def price(self, sym: str) -> Optional[float]:
        md = self.data("market_data")
        if md and sym in md.get("symbols", {}) and md["symbols"][sym].get("price"):
            return md["symbols"][sym]["price"]
        try:
            return float(self.store.get(sym, "1h").close.iloc[-1])
        except Exception:
            return None


class Agent:
    name = "agent"
    title = "Agent"
    stage = "-"
    depends_on: tuple = ()
    optional_deps: tuple = ()
    mandatory = False
    timeout = 120
    retries = 1
    required_output: tuple = ()
    description = ""

    def validate_input(self, ctx: Context):
        if not ctx.cfg.symbols:
            raise ValueError("no symbols configured")

    def execute(self, ctx: Context, rpt: AgentReport):
        raise NotImplementedError

    def run(self, ctx: Context) -> AgentReport:
        rpt = AgentReport(agent=self.name, title=self.title, stage=self.stage, status="RUNNING",
                          started=iso(), version=ctx.db.next_version(self.name))
        t0 = time.time()
        for attempt in range(self.retries + 1):
            rpt.errors, rpt.warnings, rpt.data = [], [], {}
            try:
                self.validate_input(ctx)
                rpt.log(f"attempt {attempt + 1}")
                self.execute(ctx, rpt)
                miss = [k for k in self.required_output if k not in rpt.data]
                if miss:
                    raise ValueError(f"output schema violation, missing {miss}")
                rpt.status = "DEGRADED" if rpt.warnings else "OK"
                break
            except Skip as s:
                rpt.status = "SKIPPED"
                rpt.warnings.append(str(s))
                break
            except Exception as e:
                rpt.status = "FAILED"
                rpt.errors.append(f"{type(e).__name__}: {redact(e)}")
                rpt.log(redact(traceback.format_exc(limit=3)))
                time.sleep(min(1.0 * (attempt + 1), 2.5))
        rpt.finished = iso()
        rpt.duration_s = round(time.time() - t0, 2)
        return rpt


def par(fn: Callable, items: list, workers: int = 6):
    ok, bad = {}, {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {it: ex.submit(fn, it) for it in items}
        for it, f in futs.items():
            try:
                ok[it] = f.result()
            except Exception as e:
                bad[it] = redact(e)
    return ok, bad


def sgn(x: float, th: float = 0.2) -> int:
    return 1 if x > th else -1 if x < -th else 0


# ----------------------------------------------------------------------------
# AGENT 1 - Market Data
# ----------------------------------------------------------------------------
class MarketDataAgent(Agent):
    name, title, stage, mandatory = "market_data", "Market Data Intelligence", "A", True
    required_output = ("symbols",)
    timeout = 150

    def _xcheck(self, sym: str, price: float) -> dict:
        out = {}
        td = get_secret("TWELVEDATA_API_KEY")
        if td and sym in INSTR and INSTR[sym][4]:
            try:
                r = http_get("twelvedata", "https://api.twelvedata.com/price",
                             params={"symbol": INSTR[sym][4], "apikey": td}, timeout=8).json()
                if "price" in r:
                    out["twelvedata"] = float(r["price"])
            except Exception as e:
                out["twelvedata_error"] = redact(e)[:80]
        av = get_secret("ALPHAVANTAGE_API_KEY")
        if av and sym in INSTR and INSTR[sym][1] == "fx":
            try:
                r = http_get("alphavantage", "https://www.alphavantage.co/query",
                             params={"function": "CURRENCY_EXCHANGE_RATE", "from_currency": INSTR[sym][2],
                                     "to_currency": INSTR[sym][3], "apikey": av}, timeout=8).json()
                out["alphavantage"] = float(r["Realtime Currency Exchange Rate"]["5. Exchange Rate"])
            except Exception as e:
                out["alphavantage_error"] = redact(e)[:80]
        tol = 0.002 if INSTR[sym][1] == "fx" else 0.015
        diffs = {k: abs(v - price) / price for k, v in out.items() if not k.endswith("_error") and price}
        out["max_discrepancy_pct"] = round(max(diffs.values()) * 100, 4) if diffs else None
        out["abnormal"] = bool(diffs and max(diffs.values()) > tol)
        return out

    def _one(self, ctx: Context, sym: str) -> dict:
        df5 = None
        try:
            df5 = ctx.store.get(sym, "5m")
        except Exception:
            pass
        dfh = ctx.store.get(sym, "1h")
        base, bar = (df5, 5) if df5 is not None and len(df5) else (dfh, 60)
        last = base.index[-1]
        age = (utcnow() - last.to_pydatetime()).total_seconds() / 60
        is_crypto = INSTR[sym][1] == "crypto"
        closed = False if is_crypto else market_closed()
        if closed:
            fresh = "MARKET_CLOSED"
        elif age <= bar * 2.0:
            fresh = "LIVE"
        elif age <= bar * ctx.cfg.stale_factor * 3:
            fresh = "DELAYED"
        else:
            fresh = "STALE"
        d = dfh.index.to_series().diff().dropna().tail(300)
        gaps = 0
        for ts, g in d.items():
            if g > pd.Timedelta(hours=3):
                prev = ts - g
                if not (prev.weekday() == 4 and g < pd.Timedelta(days=3)):
                    gaps += 1
        price = float(base.close.iloc[-1])
        spread = INSTR[sym][5]
        x = self._xcheck(sym, price)
        live_ok = fresh == "LIVE" and not x.get("abnormal")
        return {
            "live_ok": live_ok,
            "usable": fresh in ("LIVE", "DELAYED", "MARKET_CLOSED") or not ctx.cfg.live_only,
            "price": price,
            "last_bar_utc": str(last),
            "last_bar_pkt": to_pkt(last),
            "age_minutes": round(age, 1),
            "freshness": fresh,
            "data_type": "LIVE (near real-time)" if fresh == "LIVE" else ("HISTORICAL (market closed)" if closed else fresh),
            "spread_assumed": spread,
            "missing_candles_1h": gaps,
            "cross_check": x,
            "bars_1h": len(dfh),
            "provider": "yahoo_finance" + (" + twelvedata" if "twelvedata" in x else ""),
        }

    def execute(self, ctx, rpt):
        syms = list(dict.fromkeys(ctx.cfg.symbols))
        ok, bad = par(lambda s: self._one(ctx, s), syms, workers=6)
        for s, e in bad.items():
            rpt.warnings.append(f"{s}: {e}")
        if not ok:
            raise RuntimeError("no market data available for any symbol")
        for s, v in ok.items():
            if v["freshness"] == "STALE":
                rpt.warnings.append(f"{s}: STALE price ({v['age_minutes']} min old)")
            elif ctx.cfg.live_only and not v["live_ok"]:
                rpt.warnings.append(f"{s}: {v['freshness']} (strict live-only enabled)")
            if v["cross_check"].get("abnormal"):
                rpt.warnings.append(f"{s}: provider discrepancy {v['cross_check']['max_discrepancy_pct']}%")
        rpt.data = {"symbols": ok, "failed": bad, "sessions_open": open_sessions(), "market_closed": market_closed(),
                    "sessions_note": "Session windows are approximate (UTC). Crypto trades 24/7."}
        rpt.sources = ["Yahoo Finance (yfinance)", "Twelve Data (optional)", "Alpha Vantage (optional)"]
        rpt.confidence = round(len(ok) / len(syms), 2)


# ----------------------------------------------------------------------------
# AGENT 2 - Macro
# ----------------------------------------------------------------------------
def fred(series: str) -> pd.DataFrame:
    r = http_get("fred", "https://fred.stlouisfed.org/graph/fredgraph.csv", params={"id": series}, timeout=15)
    df = pd.read_csv(io.StringIO(r.text))
    df.columns = ["date", "value"]
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["date"] = pd.to_datetime(df["date"])
    return df.dropna()


def macro_bias(sym: str, usd: float) -> tuple:
    base, quote, cls = INSTR[sym][2], INSTR[sym][3], INSTR[sym][1]
    if quote == "USD" and cls == "fx":
        s, why = -usd, f"USD strength {usd:+.2f} -> bearish {base}/USD"
    elif base == "USD":
        s, why = usd, f"USD strength {usd:+.2f} -> bullish USD/{quote}"
    elif base in ("XAU", "XAG"):
        s, why = -usd, f"USD strength {usd:+.2f} headwind for {base}"
    elif base in ("BTC", "ETH"):
        s, why = -0.5 * usd, f"USD liquidity tilt for {base}"
    elif base in ("WTI", "BRENT"):
        s, why = -0.3 * usd, "oil mildly inverse to USD"
    else:
        s, why = 0.0, "neutral cross-currency macro"
    return float(np.clip(s, -1, 1)), why


class MacroAgent(Agent):
    name, title, stage = "macro", "Macroeconomic Intelligence", "A"
    required_output = ("usd_score", "bias")
    SERIES = {"DGS10": "US 10Y yield", "DGS2": "US 2Y yield", "FEDFUNDS": "Fed funds rate", "CPIAUCSL": "CPI index",
              "UNRATE": "Unemployment rate", "PAYEMS": "Nonfarm payrolls", "ECBDFR": "ECB deposit rate"}

    def execute(self, ctx, rpt):
        res, bad = par(fred, list(self.SERIES), workers=7)
        for k, e in bad.items():
            rpt.warnings.append(f"FRED {k} unavailable: {e}")
        facts: Dict[str, Any] = {}
        comps = []
        if "DGS10" in res:
            s = res["DGS10"].value
            d20 = float(s.iloc[-1] - s.iloc[-21]) if len(s) > 21 else 0.0
            facts["us10y"], facts["us10y_20d_change_pp"] = float(s.iloc[-1]), round(d20, 3)
            comps.append(float(np.tanh(d20 / 0.25)))
        if "DGS2" in res and "DGS10" in res:
            facts["curve_10y_2y_pp"] = round(float(res["DGS10"].value.iloc[-1] - res["DGS2"].value.iloc[-1]), 3)
        if "FEDFUNDS" in res:
            facts["fed_funds"] = float(res["FEDFUNDS"].value.iloc[-1])
        if "ECBDFR" in res:
            facts["ecb_deposit_rate"] = float(res["ECBDFR"].value.iloc[-1])
        if "CPIAUCSL" in res and len(res["CPIAUCSL"]) > 13:
            c = res["CPIAUCSL"].value
            facts["cpi_yoy_pct"] = round(float((c.iloc[-1] / c.iloc[-13] - 1) * 100), 2)
        if "UNRATE" in res:
            facts["unemployment_pct"] = float(res["UNRATE"].value.iloc[-1])
        if "PAYEMS" in res and len(res["PAYEMS"]) > 2:
            facts["nfp_last_change_k"] = float(res["PAYEMS"].value.diff().iloc[-1])
        try:
            dx = ctx.store.get("DXY", "1d").close
            r20 = float(dx.iloc[-1] / dx.iloc[-21] - 1)
            facts["dxy"], facts["dxy_20d_return_pct"] = float(dx.iloc[-1]), round(r20 * 100, 2)
            comps.append(float(np.tanh(r20 / 0.015)))
        except Exception as e:
            rpt.warnings.append(f"DXY unavailable: {redact(e)}")
        if not comps:
            raise RuntimeError("no macro inputs (FRED + DXY) available")
        usd = float(np.mean(comps))
        bias = {}
        for s in ctx.cfg.symbols:
            sc, why = macro_bias(s, usd)
            bias[s] = {"score": round(sc, 3), "label": "bullish" if sc > 0.2 else "bearish" if sc < -0.2 else "neutral", "why": why}
        rpt.data = {"usd_score": round(usd, 3), "usd_label": "strong" if usd > 0.2 else "weak" if usd < -0.2 else "neutral",
                    "facts": facts, "bias": bias,
                    "coverage_note": "FRED official macro series + Yahoo DXY."}
        rpt.sources = ["FRED (fredgraph.csv)", "Yahoo Finance DX-Y.NYB"]
        rpt.confidence = round((len(res) + (1 if "dxy" in facts else 0)) / (len(self.SERIES) + 1), 2)


# ----------------------------------------------------------------------------
# AGENT 10 - News & Economic Calendar
# ----------------------------------------------------------------------------
INJ = re.compile(r"(ignore (all|any|previous|prior)|system prompt|you are (now )?an? |disregard|assistant:|<\s*/?\s*(system|script)|```)", re.I)


def sanitize(t: Any, n: int = 200) -> str:
    t = html.unescape(re.sub(r"<[^>]+>", " ", str(t or "")))
    t = re.sub(r"\s+", " ", t).strip()
    return INJ.sub("[removed]", t)[:n]


HAWK = ("hike", "hawkish", "hot inflation", "inflation rises", "strong jobs", "beats", "higher for longer", "tightening", "surge", "rally")
DOVE = ("cut", "dovish", "slowdown", "weak jobs", "misses", "recession", "easing", "contraction", "drop", "plunge")


def lexicon_score(texts: List[str]) -> float:
    h = sum(any(w in t.lower() for w in HAWK) for t in texts)
    d = sum(any(w in t.lower() for w in DOVE) for t in texts)
    return (h - d) / (h + d) if (h + d) else 0.0


class NewsAgent(Agent):
    name, title, stage = "news", "News & Event Intelligence", "A"
    required_output = ("events", "symbol_risk")
    CAL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
    FEEDS = {
        "FXStreet": "https://www.fxstreet.com/rss/news",
        "Federal Reserve": "https://www.federalreserve.gov/feeds/press_all.xml",
        "MarketPulse": "https://feeds.content.dowjones.io/public/rss/mw_marketpulse",
    }

    def execute(self, ctx, rpt):
        now = utcnow()
        events, cal_ok = [], True
        try:
            for e in http_get("forexfactory_calendar", self.CAL, timeout=12).json():
                dt = pd.to_datetime(e.get("date"), utc=True)
                if now - timedelta(days=7) <= dt <= now + timedelta(days=5):
                    events.append({
                        "title": sanitize(e.get("title"), 90),
                        "currency": sanitize(e.get("country"), 4),
                        "impact": sanitize(e.get("impact"), 10),
                        "time_utc": str(dt),
                        "time_pkt": to_pkt(dt),
                        "forecast": sanitize(e.get("forecast"), 20),
                        "previous": sanitize(e.get("previous"), 20),
                        "actual": sanitize(e.get("actual"), 20) or None,
                    })
        except Exception as e:
            cal_ok = False
            rpt.warnings.append(f"economic calendar unavailable: {redact(e)}")
        heads = []
        try:
            import feedparser
        except Exception:
            feedparser = None
            rpt.warnings.append("feedparser not installed - RSS skipped")
        if feedparser:
            def feed(item):
                name, url = item
                fp = feedparser.parse(http_get("rss_" + name, url, timeout=10).content)
                return [{"source": name, "title": sanitize(x.get("title"), 160),
                         "published": sanitize(x.get("published", ""), 40), "link": sanitize(x.get("link"), 200)}
                        for x in fp.entries[:12]]
            got, bad = par(feed, list(self.FEEDS.items()), 3)
            for v in got.values():
                heads += v
            for k, e in bad.items():
                rpt.warnings.append(f"RSS {k[0]} unavailable: {e}")
        if not cal_ok and not heads:
            raise RuntimeError("neither calendar nor news feeds reachable")
        risk = {}
        blk = ctx.cfg.news_block_minutes
        for s in ctx.cfg.symbols:
            ccy = {INSTR[s][2], INSTR[s][3]} & {"USD", "EUR", "GBP", "JPY", "CHF", "AUD", "NZD", "CAD"}
            if INSTR[s][1] in ("commodity", "crypto"):
                ccy = ccy | {"USD"}
            rel = [e for e in events if e["currency"] in ccy and e["impact"] == "High"]
            lvl, why = ("UNKNOWN", "calendar unavailable") if not cal_ok else ("LOW", "no high-impact event nearby")
            for e in rel:
                dm = (pd.Timestamp(e["time_utc"]) - pd.Timestamp(now)).total_seconds() / 60
                if -blk <= dm <= blk:
                    lvl, why = "HIGH", f"{e['title']} ({e['currency']}) at {e['time_pkt']}"
                    break
                if 0 < dm <= 1440 and lvl != "HIGH":
                    lvl, why = "ELEVATED", f"{e['title']} ({e['currency']}) at {e['time_pkt']}"
            risk[s] = {"level": lvl, "why": why}
        texts = [h["title"] for h in heads]
        rpt.data = {"events": sorted(events, key=lambda e: e["time_utc"]), "headlines": heads[:30], "symbol_risk": risk,
                    "usd_headline_score": round(lexicon_score(texts), 2), "calendar_ok": cal_ok,
                    "note": "Headlines are sanitised. Calendar events are plotted directly on price charts."}
        rpt.sources = ["ForexFactory weekly calendar JSON", *self.FEEDS.keys()]
        rpt.confidence = round((0.6 if cal_ok else 0) + (0.4 if heads else 0), 2)


# ----------------------------------------------------------------------------
# AGENT 5 - Sentiment
# ----------------------------------------------------------------------------
RISK_SENS = {"EURUSD": .2, "GBPUSD": .3, "USDJPY": .5, "USDCHF": .3, "AUDUSD": .6, "NZDUSD": .6, "USDCAD": -.2,
             "EURGBP": 0, "EURJPY": .5, "GBPJPY": .5, "XAUUSD": -.3, "XAGUSD": .2, "WTI": .4, "BRENT": .4, "NATGAS": 0,
             "BTCUSD": .6, "ETHUSD": .6}


class SentimentAgent(Agent):
    name, title, stage = "sentiment", "Market Sentiment", "A"
    optional_deps = ("news", "institutional")
    required_output = ("risk_regime", "bias")

    def execute(self, ctx, rpt):
        parts = []
        reg: Dict[str, Any] = {}
        try:
            vix = ctx.store.get("VIX", "1d").close
            spx = ctx.store.get("SPX", "1d").close
            v_s = float(-np.tanh((vix.iloc[-1] / vix.tail(60).mean() - 1) / 0.25))
            s_s = float(np.tanh((spx.iloc[-1] / spx.iloc[-21] - 1) / 0.03))
            reg.update({"vix": round(float(vix.iloc[-1]), 2), "spx_20d_pct": round(float(spx.iloc[-1] / spx.iloc[-21] - 1) * 100, 2)})
            parts += [v_s, s_s]
        except Exception as e:
            rpt.warnings.append(f"VIX/SPX unavailable: {redact(e)}")
        nd = ctx.data("news")
        if nd:
            parts.append(-nd["usd_headline_score"] * 0.3)
        if not parts:
            raise RuntimeError("no sentiment inputs")
        risk = float(np.clip(np.mean(parts), -1, 1))
        bias = {}
        for s in ctx.cfg.symbols:
            sc = float(np.clip(RISK_SENS.get(s, 0) * risk, -1, 1))
            bias[s] = {"score": round(sc, 3), "label": "bullish" if sc > 0.15 else "bearish" if sc < -0.15 else "neutral"}
        rpt.data = {"risk_regime": "risk_on" if risk > 0.2 else "risk_off" if risk < -0.2 else "mixed",
                    "risk_score": round(risk, 3), "regime_inputs": reg, "bias": bias,
                    "limitations": "Combines VIX, SPX momentum, and news lexicon. Institutional positioning is tracked by InstitutionalAgent."}
        rpt.sources = ["Yahoo Finance VIX/SPX", "News lexicon"]
        rpt.confidence = round(min(1.0, len(parts) / 3), 2)


# ----------------------------------------------------------------------------
# AGENT 13 - Institutional Positioning & Smart Money Flow
# ----------------------------------------------------------------------------
COT_NAMES = {
    "EUR": "EURO FX", "GBP": "BRITISH POUND", "JPY": "JAPANESE YEN", "CHF": "SWISS FRANC",
    "AUD": "AUSTRALIAN DOLLAR", "NZD": "NZ DOLLAR", "CAD": "CANADIAN DOLLAR",
    "XAU": "GOLD - COMMODITY EXCHANGE", "XAG": "SILVER - COMMODITY EXCHANGE",
    "WTI": "CRUDE OIL, LIGHT SWEET", "NG": "NAT GAS NYME", "BTC": "BITCOIN", "ETH": "ETHER",
}
ETF_PROXY = {"XAUUSD": "GLD", "XAGUSD": "SLV", "WTI": "USO", "EURUSD": "FXE", "USDJPY": "FXY", "GBPUSD": "FXB", "BTCUSD": "IBIT"}


class InstitutionalAgent(Agent):
    """
    Gathers verifiable institutional positioning & volume flow:
      1. CFTC Commitments of Traders (official weekly institutional Long/Short contracts, %, OI, WoW change)
      2. Institutional ETF Money Flow & Volume Ratio (GLD, SLV, USO, FXE, FXY, FXB, IBIT)
      3. Live Institutional/Whale Block Trades (95th-percentile trade size on Bybit/Binance for XAU/BTC/ETH)
    """
    name, title, stage = "institutional", "Institutional Positioning & Flow", "A"
    required_output = ("cot", "symbols")
    timeout = 120

    def _cot_2w(self, code: str) -> dict:
        r = http_get(
            "cftc_cot",
            "https://publicreporting.cftc.gov/resource/6dca-aqww.json",
            params={"$limit": 2, "$order": "report_date_as_yyyy_mm_dd DESC",
                    "$where": f"market_and_exchange_names like '%{COT_NAMES[code]}%'"},
            timeout=12,
        ).json()
        if not r:
            raise RuntimeError("no COT row")
        x = r[0]
        lg = float(x["noncomm_positions_long_all"])
        sh = float(x["noncomm_positions_short_all"])
        oi = float(x.get("open_interest_all", lg + sh) or (lg + sh))
        tot_ls = lg + sh if (lg + sh) > 0 else 1.0
        long_pct = round(lg / tot_ls * 100, 1)
        short_pct = round(sh / tot_ls * 100, 1)
        wow_net = None
        wow_long = None
        wow_short = None
        if len(r) > 1:
            p = r[1]
            plg, psh = float(p["noncomm_positions_long_all"]), float(p["noncomm_positions_short_all"])
            wow_long = int(lg - plg)
            wow_short = int(sh - psh)
            wow_net = int((lg - sh) - (plg - psh))
        net = int(lg - sh)
        trade = "BUY" if (wow_net is not None and wow_net > 0 and long_pct > 52) or long_pct >= 58 else \
                "SELL" if (wow_net is not None and wow_net < 0 and short_pct > 52) or short_pct >= 58 else "NEUTRAL"
        return {
            "report_date": x.get("report_date_as_yyyy_mm_dd", "")[:10],
            "long_contracts": int(lg),
            "short_contracts": int(sh),
            "open_interest": int(oi),
            "long_pct": long_pct,
            "short_pct": short_pct,
            "net_contracts": net,
            "net_pct_oi": round(net / oi * 100, 2) if oi else 0.0,
            "wow_long_vol": wow_long,
            "wow_short_vol": wow_short,
            "wow_net_change": wow_net,
            "institutional_trade": trade,
            "sentiment": "BULLISH" if long_pct > 55 else "BEARISH" if short_pct > 55 else "NEUTRAL",
        }

    def _etf_flow(self, sym: str) -> Optional[dict]:
        tkr = ETF_PROXY.get(sym)
        if not tkr:
            return None
        try:
            df = yahoo_fetch(tkr, "1d").tail(30)
            if len(df) < 10 or float(df.volume.sum()) <= 0:
                return None
            last = df.iloc[-1]
            rng = float(last.high - last.low)
            clv = ((2 * float(last.close) - float(last.high) - float(last.low)) / rng) if rng > 0 else 0.0
            vol_avg = float(df.volume.tail(20).mean())
            vol_ratio = float(last.volume / vol_avg) if vol_avg > 0 else 1.0
            dollar_vol = float(last.close * last.volume)
            buy_pct = round(max(0.0, min(100.0, (clv + 1.0) * 50.0)), 1)
            return {
                "etf_ticker": tkr,
                "last_volume": int(last.volume),
                "dollar_volume_m": round(dollar_vol / 1e6, 2),
                "vol_vs_20d": round(vol_ratio, 2),
                "etf_buy_pct": buy_pct,
                "etf_sell_pct": round(100.0 - buy_pct, 1),
                "flow_signal": "ACCUMULATION (BUY)" if buy_pct > 55 else "DISTRIBUTION (SELL)" if buy_pct < 45 else "NEUTRAL",
            }
        except Exception:
            return None

    def _whale_flow(self, sym: str) -> Optional[dict]:
        try:
            if sym == "XAUUSD":
                r = http_get("bybit_trades", "https://api.bybit.com/v5/market/recent-trade",
                             params={"category": "linear", "symbol": "XAUUSDT", "limit": 1000}, timeout=8).json()
                rows = r["result"]["list"]
                d = pd.DataFrame(rows)
                d["size"] = d["size"].astype(float)
                d["price"] = d["price"].astype(float)
                thresh = d["size"].quantile(0.90)
                whales = d[d["size"] >= thresh]
                bv = float(whales.loc[whales["side"] == "Buy", "size"].sum())
                sv = float(whales.loc[whales["side"] == "Sell", "size"].sum())
                tot = bv + sv
                bp = round(bv / tot * 100, 1) if tot > 0 else 50.0
                return {"venue": "Bybit XAUUSDT Perp (Top 10% Block Trades)", "whale_buy_vol": round(bv, 2),
                        "whale_sell_vol": round(sv, 2), "whale_buy_pct": bp, "whale_sell_pct": round(100 - bp, 1),
                        "whale_bias": "BUY" if bp > 55 else "SELL" if bp < 45 else "NEUTRAL"}
            if sym in ("BTCUSD", "ETHUSD"):
                pair = "BTCUSDT" if sym == "BTCUSD" else "ETHUSDT"
                rows = http_get("binance_trades", "https://api.binance.com/api/v3/trades",
                                params={"symbol": pair, "limit": 1000}, timeout=8).json()
                d = pd.DataFrame(rows)
                d["qty"] = d["qty"].astype(float)
                thresh = d["qty"].quantile(0.90)
                whales = d[d["qty"] >= thresh]
                # isBuyerMaker == False means buyer was the aggressor
                bv = float(whales.loc[~whales["isBuyerMaker"], "qty"].sum())
                sv = float(whales.loc[whales["isBuyerMaker"], "qty"].sum())
                tot = bv + sv
                bp = round(bv / tot * 100, 1) if tot > 0 else 50.0
                return {"venue": f"Binance {pair} (Top 10% Block Trades)", "whale_buy_vol": round(bv, 3),
                        "whale_sell_vol": round(sv, 3), "whale_buy_pct": bp, "whale_sell_pct": round(100 - bp, 1),
                        "whale_bias": "BUY" if bp > 55 else "SELL" if bp < 45 else "NEUTRAL"}
        except Exception:
            return None
        return None

    def execute(self, ctx, rpt):
        codes = {c for s in ctx.cfg.symbols for c in (INSTR[s][2], INSTR[s][3]) if c in COT_NAMES}
        cot, bad = par(self._cot_2w, sorted(codes), 4)
        for k, e in bad.items():
            rpt.warnings.append(f"CFTC COT {k} unavailable: {e}")

        etfs, _ = par(self._etf_flow, ctx.cfg.symbols, 4)
        whales, _ = par(self._whale_flow, [s for s in ctx.cfg.symbols if s in ("XAUUSD", "BTCUSD", "ETHUSD")], 3)

        sym_out = {}
        for s in ctx.cfg.symbols:
            base, quote = INSTR[s][2], INSTR[s][3]
            c_info = None
            inverted = False
            if base in cot:
                c_info = cot[base]
            elif quote in cot and base == "USD":
                c_info = cot[quote]
                inverted = True

            long_pct = (c_info["short_pct"] if inverted else c_info["long_pct"]) if c_info else 50.0
            short_pct = (c_info["long_pct"] if inverted else c_info["short_pct"]) if c_info else 50.0
            net_c = (-c_info["net_contracts"] if inverted else c_info["net_contracts"]) if c_info else 0
            wow_chg = (-c_info["wow_net_change"] if (inverted and c_info["wow_net_change"] is not None) else c_info["wow_net_change"]) if c_info else None
            oi = c_info["open_interest"] if c_info else 0

            score = (long_pct - 50.0) / 25.0  # -2..+2
            w_info = whales.get(s)
            if w_info:
                score = 0.5 * score + 0.5 * ((w_info["whale_buy_pct"] - 50.0) / 25.0)
            e_info = etfs.get(s)
            if e_info:
                score = 0.7 * score + 0.3 * ((e_info["etf_buy_pct"] - 50.0) / 25.0)

            score = float(np.clip(score, -1.0, 1.0))
            trade_dir = "BUY" if score > 0.15 else "SELL" if score < -0.15 else "NEUTRAL"
            sentiment = "BULLISH" if score > 0.15 else "BEARISH" if score < -0.15 else "NEUTRAL"
            sym_out[s] = {
                "symbol": s,
                "institutional_trade": trade_dir,
                "sentiment": sentiment,
                "score": round(score, 3),
                "cot_long_pct": long_pct,
                "cot_short_pct": short_pct,
                "cot_net_contracts": net_c,
                "cot_open_interest": oi,
                "cot_wow_volume_change": wow_chg,
                "cot_report_date": c_info["report_date"] if c_info else "unavailable",
                "etf_flow": e_info,
                "live_whale_flow": w_info,
                "data_cadence": "Live Whale Blocks + Daily ETF + Weekly CFTC COT" if w_info else "Daily ETF + Weekly CFTC COT" if e_info else "Weekly CFTC COT",
            }
        rpt.data = {"cot": cot, "symbols": sym_out,
                    "note": "CFTC COT is official weekly institutional futures positioning; live whale flow uses real-time exchange block prints where supported."}
        rpt.sources = ["CFTC Public Reporting (COT)", "Yahoo Finance ETF Flows", "Bybit/Binance Block Trades"]
        rpt.confidence = round(min(1.0, 0.5 + 0.5 * (len(cot) / max(1, len(codes)))), 2)


# ----------------------------------------------------------------------------
# AGENT 3 - Technical
# ----------------------------------------------------------------------------
class TechnicalAgent(Agent):
    name, title, stage = "technical", "Technical Analysis", "B"
    depends_on = ("market_data",)
    required_output = ("symbols",)
    timeout = 240

    def _one(self, ctx, sym):
        tfs, errs = {}, []
        for tf in ctx.cfg.timeframes:
            try:
                df = ctx.store.get(sym, tf)
                if len(df) < 50:
                    raise RuntimeError(f"only {len(df)} bars")
                tfs[tf] = tf_bundle(df)
            except Exception as e:
                errs.append(f"{tf}: {redact(e)}")
        if len(tfs) < 2:
            raise RuntimeError(f"fewer than 2 timeframes available ({'; '.join(errs)})")
        w = sum(TF_WEIGHT.get(t, 1) for t in tfs)
        bias = sum(TF_WEIGHT.get(t, 1) * b["score"] for t, b in tfs.items()) / w
        return {"bias": round(float(bias), 3), "label": "bullish" if bias > 0.25 else "bearish" if bias < -0.25 else "neutral",
                "alignment": round(float(np.mean([np.sign(b["score"]) == np.sign(bias) for b in tfs.values()])), 2),
                "tfs": tfs, "tf_errors": errs}

    def execute(self, ctx, rpt):
        ok, bad = par(lambda s: self._one(ctx, s), ctx.cfg.symbols, 4)
        for s, e in bad.items():
            rpt.warnings.append(f"{s}: {e}")
        if not ok:
            raise RuntimeError("technical analysis failed for all symbols")
        rpt.data = {"symbols": ok, "failed": bad}
        rpt.sources = ["Indicators computed in Python (pandas/numpy) from OHLCV"]
        rpt.confidence = round(len(ok) / len(ctx.cfg.symbols), 2)


# ----------------------------------------------------------------------------
# AGENT 4 - Order Flow & Buyer/Seller Presence
# ----------------------------------------------------------------------------
BYBIT_MAP = {"XAUUSD": "XAUUSDT", "BTCUSD": "BTCUSDT", "ETHUSD": "ETHUSDT"}
BINANCE_MAP = {"XAUUSD": "PAXGUSDT", "BTCUSD": "BTCUSDT", "ETHUSD": "ETHUSDT"}


def live_orderflow_and_book(sym: str) -> dict:
    """Fetches real live aggressor trades + L2 order book depth for supported instruments."""
    if sym in BINANCE_MAP:
        try:
            pair = BINANCE_MAP[sym]
            trades = http_get("binance_trades", "https://api.binance.com/api/v3/trades",
                              params={"symbol": pair, "limit": 1000}, timeout=8).json()
            depth = http_get("binance_depth", "https://api.binance.com/api/v3/depth",
                             params={"symbol": pair, "limit": 50}, timeout=8).json()
            d = pd.DataFrame(trades)
            d["price"], d["qty"], d["t"] = d["price"].astype(float), d["qty"].astype(float), d["time"].astype("int64")
            d = d.sort_values("t")
            sign = np.where(~d["isBuyerMaker"], 1.0, -1.0)
            signed = sign * d["qty"].values
            bv = float(d.loc[sign > 0, "qty"].sum())
            sv = float(d.loc[sign < 0, "qty"].sum())
            tot = bv + sv
            bids = sum(float(p) * float(q) for p, q in depth.get("bids", []))
            asks = sum(float(p) * float(q) for p, q in depth.get("asks", []))
            btot = bids + asks
            buyer_pct = round(bv / tot * 100, 1) if tot > 0 else 50.0
            book_bid_pct = round(bids / btot * 100, 1) if btot > 0 else 50.0
            delta = float(signed.sum())
            pchg = float(d["price"].iloc[-1] - d["price"].iloc[0])
            div = "bearish_delta_divergence" if pchg > 0 and delta < 0 else "bullish_delta_divergence" if pchg < 0 and delta > 0 else None
            return {
                "available": True,
                "volume_type": f"LIVE Aggressor Trades + L2 Order Book (Binance {pair})",
                "live": True,
                "trades": len(d),
                "buy_volume": round(bv, 3),
                "sell_volume": round(sv, 3),
                "buyer_pct": buyer_pct,
                "seller_pct": round(100.0 - buyer_pct, 1),
                "book_bid_pct": book_bid_pct,
                "book_ask_pct": round(100.0 - book_bid_pct, 1),
                "delta": round(delta, 3),
                "imbalance": round(delta / tot, 3) if tot else 0.0,
                "cvd_last": round(float(np.cumsum(signed)[-1]), 3),
                "delta_divergence": div,
                "bias": round(float(np.clip((buyer_pct - 50.0) / 25.0, -1, 1)), 3),
            }
        except Exception:
            pass

    if sym in BYBIT_MAP:
        pair = BYBIT_MAP[sym]
        r = http_get("bybit_trades", "https://api.bybit.com/v5/market/recent-trade",
                     params={"category": "linear", "symbol": pair, "limit": 1000}, timeout=8).json()
        ob = http_get("bybit_book", "https://api.bybit.com/v5/market/orderbook",
                      params={"category": "linear", "symbol": pair, "limit": 50}, timeout=8).json()
        rows = r["result"]["list"]
        d = pd.DataFrame(rows)
        d["price"], d["size"], d["t"] = d["price"].astype(float), d["size"].astype(float), d["time"].astype("int64")
        d = d.sort_values("t")
        sign = np.where(d["side"] == "Buy", 1.0, -1.0)
        signed = sign * d["size"].values
        bv = float(d.loc[sign > 0, "size"].sum())
        sv = float(d.loc[sign < 0, "size"].sum())
        tot = bv + sv
        bids = sum(float(p) * float(q) for p, q in ob["result"].get("b", []))
        asks = sum(float(p) * float(q) for p, q in ob["result"].get("a", []))
        btot = bids + asks
        buyer_pct = round(bv / tot * 100, 1) if tot > 0 else 50.0
        book_bid_pct = round(bids / btot * 100, 1) if btot > 0 else 50.0
        delta = float(signed.sum())
        pchg = float(d["price"].iloc[-1] - d["price"].iloc[0])
        div = "bearish_delta_divergence" if pchg > 0 and delta < 0 else "bullish_delta_divergence" if pchg < 0 and delta > 0 else None
        return {
            "available": True,
            "volume_type": f"LIVE Aggressor Trades + L2 Order Book (Bybit {pair})",
            "live": True,
            "trades": len(d),
            "buy_volume": round(bv, 3),
            "sell_volume": round(sv, 3),
            "buyer_pct": buyer_pct,
            "seller_pct": round(100.0 - buyer_pct, 1),
            "book_bid_pct": book_bid_pct,
            "book_ask_pct": round(100.0 - book_bid_pct, 1),
            "delta": round(delta, 3),
            "imbalance": round(delta / tot, 3) if tot else 0.0,
            "cvd_last": round(float(np.cumsum(signed)[-1]), 3),
            "delta_divergence": div,
            "bias": round(float(np.clip((buyer_pct - 50.0) / 25.0, -1, 1)), 3),
        }
    raise RuntimeError("no live trade feed")


class OrderFlowAgent(Agent):
    name, title, stage = "orderflow", "Order Flow & Buyer/Seller Pressure", "B"
    depends_on = ("market_data",)
    required_output = ("symbols",)

    def _one(self, ctx, sym):
        if sym in BYBIT_MAP or sym in BINANCE_MAP:
            try:
                res = live_orderflow_and_book(sym)
                df = ctx.store.get(sym, "15m").tail(150)
                res["sweep_15m"] = liquidity_sweep(df)
                res["volume_profile"] = volume_profile(df)
                return res
            except Exception as e:
                ctx.db.audit(ctx.run_id, "WARN", "orderflow", f"{sym} live feed unavailable: {redact(e)}")

        df = ctx.store.get(sym, "15m").tail(200)
        rng = (df.high - df.low).replace(0, np.nan)
        vol_ok = float(df.volume.sum()) > 0 and (df.volume > 0).mean() > 0.5
        sweep = liquidity_sweep(df)
        vp = volume_profile(df)

        # Price-action buyer/seller pressure (wick + close location) for instruments without exchange volume
        clv = ((2 * df.close - df.high - df.low) / rng).fillna(0)
        pa_buy_pct = round(float(np.clip((clv.tail(10).mean() + 1.0) * 50.0, 0.0, 100.0)), 1)

        if not vol_ok:
            return {
                "available": False,
                "volume_type": "Price-Action Pressure Only (Spot FX feed has no exchange volume)",
                "buyer_pct": pa_buy_pct,
                "seller_pct": round(100.0 - pa_buy_pct, 1),
                "sweep_15m": sweep,
                "volume_profile": None,
                "bias": round(float(np.clip((pa_buy_pct - 50.0) / 35.0, -1, 1)), 3),
                "note": "Real bid/ask volume unavailable on free spot FX feeds; showing price-action close-location pressure only.",
            }

        delta = clv * df.volume
        cvd = delta.cumsum()
        w = 20
        tot_v = float(df.volume.tail(w).sum())
        buy_v = float(((clv.tail(w) + 1.0) * 0.5 * df.volume.tail(w)).sum())
        sell_v = max(0.0, tot_v - buy_v)
        buyer_pct = round(buy_v / tot_v * 100, 1) if tot_v > 0 else 50.0
        imb = float(delta.tail(w).sum() / tot_v) if tot_v > 0 else 0.0
        avgv, avgr = df.volume.tail(50).mean(), rng.tail(50).mean()
        absorption = bool(df.volume.iloc[-1] > 1.5 * avgv and rng.iloc[-1] < 0.6 * avgr)
        pdiv = None
        if df.close.tail(10).idxmax() == df.close.index[-1] and cvd.tail(10).idxmax() != cvd.index[-1]:
            pdiv = "bearish_volume_divergence"
        elif df.close.tail(10).idxmin() == df.close.index[-1] and cvd.tail(10).idxmin() != cvd.index[-1]:
            pdiv = "bullish_volume_divergence"
        return {
            "available": True,
            "volume_type": "ESTIMATED Exchange/Futures Volume (CLV split)",
            "buy_volume": round(buy_v, 1),
            "sell_volume": round(sell_v, 1),
            "buyer_pct": buyer_pct,
            "seller_pct": round(100.0 - buyer_pct, 1),
            "imbalance": round(imb, 3),
            "cvd_last": _f(cvd.iloc[-1], 2),
            "absorption_last_bar": absorption,
            "volume_divergence": pdiv,
            "sweep_15m": sweep,
            "volume_profile": vp,
            "bias": round(float(np.clip(imb * 2, -1, 1)), 3),
        }

    def execute(self, ctx, rpt):
        ok, bad = par(lambda s: self._one(ctx, s), ctx.cfg.symbols, 4)
        for s, e in bad.items():
            rpt.warnings.append(f"{s}: {e}")
        if not ok:
            raise RuntimeError("order-flow failed for all symbols")
        rpt.data = {"symbols": ok}
        rpt.sources = ["Binance/Bybit Live L2 & Trades (Crypto/Gold)", "Yahoo Contract Volume / CLV"]
        rpt.confidence = round(0.5 + 0.5 * sum(v["available"] for v in ok.values()) / len(ok), 2)


# ----------------------------------------------------------------------------
# AGENT 7 - Reversal Detection
# ----------------------------------------------------------------------------
class ReversalAgent(Agent):
    name, title, stage = "reversal", "Reversal Detection", "B"
    depends_on = ("market_data",)
    required_output = ("symbols",)
    timeout = 150

    def _one(self, ctx, sym):
        h1 = ctx.store.get(sym, "1h")
        h4 = None
        try:
            h4 = ctx.store.get(sym, "4h")
        except Exception:
            pass
        c = h1.close
        e9, e20, e50 = ema(c, 9), ema(c, 20), ema(c, 50)
        trend = 1 if e20.iloc[-1] > e50.iloc[-1] and c.iloc[-1] > e50.iloc[-1] else -1 if e20.iloc[-1] < e50.iloc[-1] and c.iloc[-1] < e50.iloc[-1] else 0
        if trend == 0:
            return {"trend": "range", "level": 0, "label": "NONE", "direction": None, "evidence": ["no established 1h trend"], "structural": 0}
        opp = -trend
        ev, structural = [], 0
        r, (_, _, hist), a, at = rsi(c), macd(c), adx(h1), atr(h1)
        d = divergence(h1.tail(200), r.tail(200))
        if d and (d == "bearish") == (trend == 1):
            ev.append(f"RSI {d} divergence (1h)")
        d2 = divergence(h1.tail(200), hist.tail(200))
        if d2 and (d2 == "bearish") == (trend == 1):
            ev.append(f"MACD-hist {d2} divergence (1h)")
        if abs(hist.iloc[-1]) < abs(hist.tail(6).max() if trend == 1 else hist.tail(6).min()) * 0.5 and np.sign(hist.iloc[-1]) == trend:
            ev.append("momentum deterioration (MACD hist halved)")
        if a.iloc[-1] < a.tail(10).max() - 5 and a.tail(10).max() > 25:
            ev.append("ADX falling from >25")
        if (e9.iloc[-1] - e20.iloc[-1]) * trend < 0 <= (e9.iloc[-2] - e20.iloc[-2]) * trend:
            ev.append("EMA9/20 crossed against trend")
        if at.iloc[-1] > 1.5 * at.tail(50).mean():
            ev.append("ATR expansion")
        o, h, l, cl = h1.open.iloc[-1], h1.high.iloc[-1], h1.low.iloc[-1], h1.close.iloc[-1]
        body = abs(cl - o) + 1e-12
        wick = (h - max(o, cl)) if trend == 1 else (min(o, cl) - l)
        if wick > 2 * body and wick > 0.5 * (h - l):
            ev.append("rejection wick against trend")
        lvl = h1.high.iloc[-25:-4].max() if trend == 1 else h1.low.iloc[-25:-4].min()
        brk = (h1.close.iloc[-4:-1] > lvl).any() if trend == 1 else (h1.close.iloc[-4:-1] < lvl).any()
        back = h1.close.iloc[-1] < lvl if trend == 1 else h1.close.iloc[-1] > lvl
        if brk and back:
            ev.append("failed breakout"); structural += 1
        sw = liquidity_sweep(h1)
        if sw and (("bearish" in sw) == (trend == 1)):
            ev.append(f"liquidity sweep ({sw})"); structural += 1
        ms = market_structure(h1)
        if ms["choch"] and (ms["choch"] == ("down" if trend == 1 else "up")):
            ev.append(f"CHoCH {ms['choch']}"); structural += 1
        if ms["bos"] and ms["bos"] == ("down" if trend == 1 else "up"):
            ev.append(f"opposing BOS {ms['bos']}"); structural += 1
        lv = key_levels(h1)
        near = lv["resistance"][:1] if trend == 1 else lv["support"][:1]
        if near and abs(near[0] - cl) < 0.25 * at.iloc[-1] and wick > body:
            ev.append("S/R rejection")
        htf_conflict = False
        if h4 is not None and len(h4) > 60:
            c4 = h4.close
            t4 = 1 if ema(c4, 20).iloc[-1] > ema(c4, 50).iloc[-1] else -1
            htf_conflict = t4 == opp
            if htf_conflict:
                ev.append("4h trend opposes 1h trend")
        n = len(ev)
        level = 0
        if n >= 2:
            level = 1
        if n >= 3 and structural >= 1:
            level = 2
        if n >= 5 or (structural >= 2 and n >= 4) or (level == 2 and htf_conflict and n >= 4):
            level = 3
        labels = ["NONE", "LEVEL 1: REVERSAL WATCH", "LEVEL 2: REVERSAL CONFIRMATION", "LEVEL 3: HIGH REVERSAL RISK"]
        return {
            "trend": "up" if trend == 1 else "down", "potential_reversal": "down" if trend == 1 else "up",
            "level": level, "label": labels[level], "direction": "bearish" if trend == 1 else "bullish",
            "evidence": ev, "evidence_count": n, "structural": structural,
            "protective_action": ["none", "tighten risk, avoid new entries with trend",
                                  "move stops to break-even / reduce size", "partial/full exit or no new entries"][level],
        }

    def execute(self, ctx, rpt):
        ok, bad = par(lambda s: self._one(ctx, s), ctx.cfg.symbols, 4)
        for s, e in bad.items():
            rpt.warnings.append(f"{s}: {e}")
        if not ok:
            raise RuntimeError("reversal analysis failed for all symbols")
        rpt.data = {"symbols": ok, "failed": bad}
        rpt.sources = ["Python indicators on 1h/4h OHLCV"]
        rpt.confidence = round(0.7 * len(ok) / len(ctx.cfg.symbols), 2)


# ----------------------------------------------------------------------------
# AGENT 6 - Multi-Strategy Trade Setup Generator
# ----------------------------------------------------------------------------
def risk_units(ctx: Context, sym: str, dist: float, risk_usd: float) -> Optional[float]:
    q = INSTR[sym][3]
    if q == "USD":
        f = 1.0
    else:
        ref = {"JPY": ("USDJPY", True), "CHF": ("USDCHF", True), "CAD": ("USDCAD", True), "GBP": ("GBPUSD", False),
               "EUR": ("EURUSD", False), "AUD": ("AUDUSD", False), "NZD": ("NZDUSD", False)}.get(q)
        if not ref:
            return None
        p = ctx.price(ref[0])
        if not p:
            return None
        f = 1 / p if ref[1] else p
    return risk_usd / (dist * f) if dist > 0 else None


class StrategyAgent(Agent):
    name, title, stage = "strategy", "Independent Trading Strategy", "C"
    depends_on = ("market_data",)
    optional_deps = ("technical", "macro", "news", "orderflow", "institutional")
    required_output = ("setups",)
    timeout = 150

    def _one(self, ctx, sym, md):
        cfg = ctx.cfg
        base = {"instrument": sym, "direction": "NO_TRADE", "reasons": []}
        info = md["symbols"].get(sym)
        if not info:
            base["reasons"].append("no market data"); return base
        if info["freshness"] == "STALE" and cfg.live_only:
            base["reasons"].append(f"live-only mode: data is {info['freshness']}"); return base
        if cfg.live_only and not info.get("live_ok"):
            base["reasons"].append(f"live-only mode: data is {info['freshness']}"); return base

        df = ctx.store.get(sym, "1h")
        ev, at, sname = signal_events(df, strategy_mode="ALL")
        side, trig_strat = 0, "NONE"
        for idx_back in (-1, -2, -3):
            if abs(idx_back) <= len(ev) and int(ev.iloc[idx_back]) != 0:
                side = int(ev.iloc[idx_back])
                trig_strat = str(sname.iloc[idx_back])
                break

        # Also check 15m timeframe for tactical entry if 1h didn't trigger
        if side == 0:
            try:
                df15 = ctx.store.get(sym, "15m")
                ev15, at15, sn15 = signal_events(df15, strategy_mode="ALL")
                for idx_back in (-1, -2):
                    if abs(idx_back) <= len(ev15) and int(ev15.iloc[idx_back]) != 0:
                        c4 = ctx.store.get(sym, "4h").close
                        htf = 1 if ema(c4, 20).iloc[-1] > ema(c4, 50).iloc[-1] else -1
                        if htf == int(ev15.iloc[idx_back]):
                            side = int(ev15.iloc[idx_back])
                            trig_strat = str(sn15.iloc[idx_back]) + "_15M"
                            break
            except Exception:
                pass

        if side == 0:
            base["reasons"].append("no entry trigger across Trend Pullback / Breakout / Sweep rules"); return base

        try:
            c4 = ctx.store.get(sym, "4h").close
            htf = 1 if ema(c4, 20).iloc[-1] > ema(c4, 50).iloc[-1] else -1
        except Exception:
            htf = side
        if htf != side and "SWEEP" not in trig_strat:
            base["reasons"].append("4h trend conflicts with 1h trigger"); return base

        a_now, entry = float(at.iloc[-1]), float(info["price"])
        ih, il = swings(df, 3)
        if side == 1:
            sw = df.low[il].iloc[-1] if il.any() else np.nan
            struct = entry - (sw - 0.25 * a_now) if np.isfinite(sw) and sw < entry else 0.0
        else:
            sw = df.high[ih].iloc[-1] if ih.any() else np.nan
            struct = (sw + 0.25 * a_now) - entry if np.isfinite(sw) and sw > entry else 0.0
        dist = float(min(max(cfg.sl_atr_mult * a_now, struct), 3.0 * a_now))
        sl = entry - side * dist
        tps = [entry + side * m * dist for m in cfg.tp_multiples]
        spread = INSTR[sym][5]
        rr_net = (cfg.tp_multiples[1] * dist - spread) / (dist + spread)
        adx_v, rsi_v = float(adx(df).iloc[-1]), float(rsi(df.close).iloc[-1])

        evid = [
            f"Strategy: {trig_strat} ({'BUY' if side == 1 else 'SELL'})",
            f"1h RSI {rsi_v:.0f}, ADX {adx_v:.0f}, 4h trend {'agrees' if htf == side else 'counter-trend sweep'}",
            f"Stop = {dist / a_now:.2f} ATR ({'structure' if struct > cfg.sl_atr_mult * a_now else 'ATR'}-based)",
        ]
        score = 45 + (10 if adx_v > 22 else 0) + (10 if htf == side else 0)
        fund = tech = liq = inst_b = news_r = "unavailable"
        md_macro = ctx.data("macro")
        nd = ctx.data("news")
        od = ctx.data("orderflow")
        td = ctx.data("technical")
        inst_d = ctx.data("institutional")

        if md_macro and sym in md_macro["bias"]:
            b = md_macro["bias"][sym]; fund = f"{b['label']} ({b['score']:+.2f})"
            score += 8 if sgn(b["score"]) == side else -8 if sgn(b["score"]) == -side else 0
        if td and sym in td["symbols"]:
            t = td["symbols"][sym]; tech = f"multi-TF {t['label']} ({t['bias']:+.2f}), align {t['alignment']}"
            score += 10 if sgn(t["bias"], .25) == side else -10 if sgn(t["bias"], .25) == -side else 0
        if od and sym in od["symbols"]:
            o = od["symbols"][sym]
            liq = f"Buyers {o.get('buyer_pct', 50)}% / Sellers {o.get('seller_pct', 50)}% ({o['volume_type'][:24]})"
            score += 7 if sgn(o["bias"]) == side else -7 if sgn(o["bias"]) == -side else 0
        if inst_d and sym in inst_d["symbols"]:
            ins = inst_d["symbols"][sym]
            inst_b = f"{ins['institutional_trade']} ({ins['cot_long_pct']}% L / {ins['cot_short_pct']}% S)"
            score += 8 if sgn(ins["score"]) == side else -8 if sgn(ins["score"]) == -side else 0
        if nd and sym in nd["symbol_risk"]:
            news_r = f"{nd['symbol_risk'][sym]['level']}: {nd['symbol_risk'][sym]['why']}"
            score += 5 if nd["symbol_risk"][sym]["level"] == "LOW" else 0

        risk_usd = cfg.equity * cfg.risk_per_trade_pct / 100
        units = risk_units(ctx, sym, dist, risk_usd)
        return {
            "instrument": sym, "direction": "BUY" if side == 1 else "SELL", "side": side,
            "strategy_name": trig_strat, "data_freshness": info["freshness"],
            "entry": entry,
            "entry_zone": [entry - side * 0.25 * a_now, entry] if side == 1 else [entry, entry + 0.25 * a_now],
            "stop_loss": sl, "take_profits": tps, "tp_multiples": list(cfg.tp_multiples),
            "risk_distance": dist, "atr": a_now,
            "risk_reward_net_tp2": round(rr_net, 2), "spread_assumed": spread,
            "market_trend": f"4h {'up' if htf == 1 else 'down'}",
            "fundamental_bias": fund, "institutional_bias": inst_b,
            "technical_evidence": evid, "multi_tf_technical": tech,
            "liquidity_evidence": liq, "news_risk": news_r,
            "invalidation": f"close beyond {sl:.5f}",
            "expires": iso(utcnow() + timedelta(hours=4)),
            "evidence_score": int(np.clip(score, 0, 100)),
            "size_estimate_units": _f(units, 2), "risk_usd": round(risk_usd, 2), "reasons": [],
        }

    def execute(self, ctx, rpt):
        md = ctx.data("market_data")
        ok, bad = par(lambda s: self._one(ctx, s, md), ctx.cfg.symbols, 4)
        for s, e in bad.items():
            rpt.warnings.append(f"{s}: {e}")
        setups = [ok[s] for s in ctx.cfg.symbols if s in ok]
        rpt.data = {"setups": setups, "actionable": sum(s["direction"] != "NO_TRADE" for s in setups)}
        rpt.sources = ["Deterministic 3-Strategy Engine (Python)"]
        rpt.confidence = round(len(ok) / len(ctx.cfg.symbols), 2)


# ----------------------------------------------------------------------------
# Trade-Outcome Simulation Agent
# ----------------------------------------------------------------------------
class OutcomeAgent(Agent):
    name, title, stage = "outcome", "Trade Outcome Simulator", "C"
    depends_on = ("strategy",)
    required_output = ("outcomes",)
    timeout = 180

    def _one(self, ctx, st):
        cfg, sym, side = ctx.cfg, st["instrument"], st["side"]
        df = ctx.store.get(sym, "1h")
        ev, at, _ = signal_events(df, strategy_mode="ALL")
        sl_mult = st["risk_distance"] / st["atr"]
        events = dedupe([(i, int(s)) for i, s in enumerate(ev.values) if s == side], cfg.horizon_bars)
        cost = st["spread_assumed"] * 1.5
        sims = simulate_events(df, events, at.values, sl_mult, cfg.tp_multiples, cfg.horizon_bars, cost)
        cut = int(len(df) * 0.7)
        rs = [r for _, r in sims]
        oos = [r for i, r in sims if i >= cut]
        rep = r_metrics(rs)
        rep["oos"] = r_metrics(oos)
        mc = monte_carlo(df, side, st["entry"], st["risk_distance"], cfg.tp_multiples, cfg.horizon_bars, cfg.mc_paths, cost)
        reasons = []
        if rep["n"] < cfg.min_sample:
            reasons.append(f"only {rep['n']} historical analogues (< {cfg.min_sample})")
        else:
            if rep["expectancy_R"] <= 0:
                reasons.append(f"historical expectancy {rep['expectancy_R']}R <= 0 after costs")
            if rep["tstat"] < cfg.min_tstat:
                reasons.append(f"t-stat {rep['tstat']} < {cfg.min_tstat}")
        verdict = "PASS" if not reasons else "FAIL"
        scen = {"stop_loss": {"R": -1.0, "usd": -st["risk_usd"]},
                **{f"tp{k + 1}": {"R": m, "usd": round(m * st["risk_usd"], 2)} for k, m in enumerate(cfg.tp_multiples)}}
        return {"instrument": sym, "direction": st["direction"], "verdict": verdict, "fail_reasons": reasons,
                "historical_replay": rep, "monte_carlo_baseline": mc, "scenarios": scen,
                "expected_value_R": rep.get("expectancy_R"),
                "expected_value_usd": round((rep.get("expectancy_R") or 0) * st["risk_usd"], 2),
                "horizon_bars_1h": cfg.horizon_bars,
                "note": "Historical replay + zero-drift Monte Carlo. Same-bar SL/TP conflicts count as losses."}

    def execute(self, ctx, rpt):
        sd = ctx.data("strategy")
        act = [s for s in sd["setups"] if s["direction"] != "NO_TRADE"]
        if not act:
            rpt.data = {"outcomes": {}}
            return
        ok, bad = {}, {}
        for st in act:
            try:
                ok[st["instrument"]] = self._one(ctx, st)
            except Exception as e:
                bad[st["instrument"]] = redact(e)
        for s, e in bad.items():
            rpt.warnings.append(f"{s}: {e}")
        rpt.data = {"outcomes": ok, "failed": bad}
        rpt.sources = ["Historical replay + Monte Carlo"]
        rpt.confidence = round(len(ok) / len(act), 2)


# ----------------------------------------------------------------------------
# AGENT 9 - Risk Management (independent veto)
# ----------------------------------------------------------------------------
class RiskAgent(Agent):
    name, title, stage = "risk", "Independent Risk Management", "C"
    depends_on = ("strategy",)
    optional_deps = ("news", "market_data")
    required_output = ("assessments",)

    def execute(self, ctx, rpt):
        cfg = ctx.cfg
        sd = ctx.data("strategy")
        nd, md = ctx.data("news"), ctx.data("market_data")
        open_pos = ctx.db.open_positions()
        open_risk = 0.0
        for p in open_pos:
            f = risk_units(ctx, p["symbol"], 1.0, 1.0)
            u = abs(p["entry"] - p["sl"]) * p["size"] * (1 / f if f else 0)
            open_risk += u
        open_pct = open_risk / cfg.equity * 100
        accepted: List[dict] = []
        out = {}
        cands = sorted([s for s in sd["setups"] if s["direction"] != "NO_TRADE"], key=lambda s: -s["evidence_score"])
        for st in cands:
            sym, side = st["instrument"], st["side"]
            chk = []
            def add(name, ok, detail, mandatory=True):
                chk.append({"check": name, "pass": bool(ok), "detail": detail, "mandatory": mandatory})
            add("stop-loss present", st.get("stop_loss") is not None, "SL set")
            add("min reward/risk", st["risk_reward_net_tp2"] >= cfg.min_rr, f"{st['risk_reward_net_tp2']} vs {cfg.min_rr}")
            add("risk per trade", st["risk_usd"] / cfg.equity * 100 <= cfg.risk_per_trade_pct + 1e-9, f"{st['risk_usd'] / cfg.equity * 100:.2f}% <= {cfg.risk_per_trade_pct}%")
            n_pos = len(open_pos) + len(accepted)
            add("max simultaneous positions", n_pos < cfg.max_positions, f"{n_pos} < {cfg.max_positions}")
            tot = open_pct + sum(a["risk_usd"] for a in accepted) / cfg.equity * 100 + st["risk_usd"] / cfg.equity * 100
            add("daily risk budget", tot <= cfg.max_daily_risk_pct + 1e-9, f"{tot:.2f}% <= {cfg.max_daily_risk_pct}%")
            k = st["risk_distance"] / st["atr"]
            add("stop distance (0.8-3.2 ATR)", 0.8 <= k <= 3.2, f"{k:.2f} ATR")
            add("spread vs stop", st["spread_assumed"] / st["risk_distance"] < 0.2, f"{st['spread_assumed'] / st['risk_distance']:.3f}")
            lvl = nd["symbol_risk"].get(sym, {}).get("level", "UNKNOWN") if nd else "UNKNOWN"
            ok_news = lvl in ("LOW", "ELEVATED") or (lvl == "UNKNOWN" and not cfg.require_news_clear)
            add("news exposure", ok_news, f"{lvl}")
            add("units computable", st.get("size_estimate_units") is not None, f"{st.get('size_estimate_units')} units")
            fresh = md["symbols"][sym]["freshness"] if md and sym in md["symbols"] else "UNKNOWN"
            live = md["symbols"][sym].get("live_ok") if md and sym in md["symbols"] else False
            add("data freshness", (fresh == "LIVE" and live) if cfg.live_only else fresh in ("LIVE", "DELAYED", "MARKET_CLOSED"), f"{fresh}")
            for a in accepted:
                try:
                    r1 = ctx.store.get(sym, "1h").close.pct_change().tail(200)
                    r2 = ctx.store.get(a["instrument"], "1h").close.pct_change().tail(200)
                    cc = float(pd.concat([r1, r2], axis=1).dropna().corr().iloc[0, 1]) * side * a["side"]
                    add("correlated exposure", cc < cfg.corr_limit, f"{cc:+.2f} vs {a['instrument']}")
                except Exception as e:
                    add("correlated exposure", True, f"skip: {redact(e)}", False)
            veto = [c for c in chk if c["mandatory"] and not c["pass"]]
            out[sym] = {"instrument": sym, "verdict": "VETO" if veto else "APPROVE",
                        "veto_reasons": [f"{c['check']}: {c['detail']}" for c in veto],
                        "checks": chk, "risk_usd": st["risk_usd"], "units": st.get("size_estimate_units"),
                        "open_risk_pct_existing": round(open_pct, 3)}
            if not veto:
                accepted.append(st)
        rpt.data = {"assessments": out,
                    "settings": {k: getattr(cfg, k) for k in ("risk_per_trade_pct", "max_daily_risk_pct", "max_positions", "min_rr", "equity")},
                    "veto_authority": True}
        rpt.sources = ["Deterministic risk rules"]
        rpt.confidence = 0.9


# ----------------------------------------------------------------------------
# AGENT 8 - Smart Profit Protection (Paper / Recorded Positions)
# ----------------------------------------------------------------------------
class ProfitProtectionAgent(Agent):
    name, title, stage = "profit_protection", "Smart Profit Protection", "C"
    depends_on = ("market_data",)
    optional_deps = ("reversal", "technical")
    required_output = ("positions",)

    def execute(self, ctx, rpt):
        pos = ctx.db.open_positions()
        if not pos:
            rpt.data = {"positions": []}
            return
        rev = ctx.data("reversal")
        res = []
        for p in pos:
            sym, side = p["symbol"], 1 if p["side"] == "BUY" else -1
            try:
                px = ctx.price(sym)
                df = ctx.store.get(sym, "1h")
                at = float(atr(df).iloc[-1])
                R = abs(p["entry"] - p["sl"])
                pnl_px = (px - p["entry"]) * side
                r_now = pnl_px / R if R else 0.0
                f = risk_units(ctx, sym, 1.0, 1.0)
                unrealized_usd = pnl_px * float(p["size"]) * (1 / f if f else 1.0)
                cost = INSTR[sym][5] * 1.5
                be = p["entry"] + side * cost
                ih, il = swings(df, 3)
                sw = (df.low[il].iloc[-1] - 0.1 * at) if side == 1 and il.any() else (df.high[ih].iloc[-1] + 0.1 * at) if side == -1 and ih.any() else None
                trail_atr = px - side * 2 * at
                cands = [x for x in (trail_atr, sw) if x is not None and (x - p["entry"]) * side > 0 and (px - x) * side > 0]
                trail = (max(cands) if side == 1 else min(cands)) if cands and r_now >= 1 else None
                actions, decision = [], "HOLD"
                if (px - p["sl"]) * side <= 0:
                    actions.append("stop level breached on last price"); decision = "FULL EXIT RECOMMENDATION"
                if r_now >= 1:
                    actions.append(f"move stop to break-even ~{be:.5f}")
                if r_now >= 1.5:
                    actions.append("consider partial profit (~50%)"); decision = "PROTECT PROFITS" if decision == "HOLD" else decision
                if trail is not None:
                    actions.append(f"trail stop to ~{trail:.5f}")
                rv = rev["symbols"].get(sym) if rev else None
                if rv and rv["level"] >= 2 and rv.get("direction") == ("bearish" if side == 1 else "bullish"):
                    if rv["level"] == 3:
                        actions.append("LEVEL 3 reversal risk against position")
                        decision = "FULL EXIT RECOMMENDATION" if r_now <= 0 else "PARTIAL EXIT RECOMMENDATION"
                    else:
                        actions.append("LEVEL 2 reversal confirmation against position")
                        decision = "PROTECT PROFITS" if decision == "HOLD" else decision
                res.append({
                    "id": p["id"], "symbol": sym, "side": p["side"], "entry": p["entry"],
                    "sl": p["sl"], "tp": p["tp"], "tp2": p.get("tp2"), "tp3": p.get("tp3"),
                    "size": p["size"], "strategy": p.get("strategy") or "MANUAL",
                    "price": px, "unrealized_price_move": round(pnl_px, 6),
                    "unrealized_usd": round(unrealized_usd, 2),
                    "r_multiple": round(r_now, 2), "break_even_stop": round(be, 6),
                    "trailing_stop": _f(trail, 6), "decision": decision,
                    "actions": actions or ["thesis intact - hold"],
                })
            except Exception as e:
                rpt.warnings.append(f"position {p['id']} {sym}: {redact(e)}")
        rpt.data = {"positions": res}
        rpt.sources = ["Paper Positions (SQLite) + Market Data + Reversal Agent"]
        rpt.confidence = 0.8


# ----------------------------------------------------------------------------
# AGENT 11 - Multi-LLM Independent Review (Fast Parallel + Auto-Fallback)
# ----------------------------------------------------------------------------
PROVIDERS = {"groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY", "openrouter": "OPENROUTER_API_KEY"}
ROLES = {
    "A_market_analyst": "Evaluate overall market regime and trend conditions.",
    "B_technical_critic": "Challenge the technical structure, levels, and entry timing.",
    "C_fundamental_critic": "Look for macroeconomic or institutional COT contradictions.",
    "D_risk_critic": "Challenge the stop-loss, position size, and reward/risk.",
    "E_reversal_critic": "Assess opposing reversal risk and order-flow divergence.",
    "F_final_reviewer": "Synthesize all evidence and highlight unresolved disagreements.",
}

_MODEL_CACHE: Dict[str, tuple] = {}


def list_models(provider: str) -> List[str]:
    hit = _MODEL_CACHE.get(provider)
    if hit and time.time() - hit[0] < 600:
        return hit[1]
    key = get_secret(PROVIDERS[provider])
    if provider == "groq":
        r = http_get("groq", "https://api.groq.com/openai/v1/models", headers={"Authorization": f"Bearer {key}"}, timeout=10).json()
        ms = [m["id"] for m in r.get("data", [])]
    elif provider == "openrouter":
        r = http_get("openrouter", "https://openrouter.ai/api/v1/models", headers={"Authorization": f"Bearer {key}"}, timeout=12).json()
        ms = [m["id"] for m in r.get("data", []) if str(m["id"]).endswith(":free")]
    else:
        r = http_get("gemini", "https://generativelanguage.googleapis.com/v1beta/models", headers={"x-goog-api-key": key}, timeout=10).json()
        ms = [m["name"].split("/")[-1] for m in r.get("models", []) if "generateContent" in m.get("supportedGenerationMethods", [])]
    _MODEL_CACHE[provider] = (time.time(), ms)
    return ms


def pick_models(provider: str, models: List[str]) -> List[str]:
    forced = get_secret(provider.upper() + "_MODEL")
    ms = [m for m in models if not any(x in m.lower() for x in ("guard", "whisper", "tts", "embed", "image", "vision", "audio", "safeguard"))]
    pref = {"groq": ("llama-3.3-70b", "70b", "llama", "mixtral", "gemma"),
            "gemini": ("gemini-2.5-flash", "2.0-flash", "flash", "pro"),
            "openrouter": ("llama-3.3", "gemini", "qwen", "deepseek", "mistral")}[provider]
    ranked = []
    if forced:
        ranked.append(forced)
    for p in pref:
        for m in ms:
            if p in m.lower() and m not in ranked:
                ranked.append(m)
    for m in ms:
        if m not in ranked:
            ranked.append(m)
    return ranked[:4]


def llm_chat(provider: str, model: str, system: str, user: str, timeout: int = 25) -> str:
    key = get_secret(PROVIDERS[provider])
    t = time.time()
    try:
        if provider in ("groq", "openrouter"):
            base = {"groq": "https://api.groq.com/openai/v1", "openrouter": "https://openrouter.ai/api/v1"}[provider]
            r = requests.post(base + "/chat/completions", headers={"Authorization": f"Bearer {key}"}, timeout=timeout,
                              json={"model": model, "temperature": 0.15, "max_tokens": 900,
                                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
            r.raise_for_status()
            txt = r.json()["choices"][0]["message"]["content"]
        else:
            r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                              headers={"x-goog-api-key": key}, timeout=timeout,
                              json={"systemInstruction": {"parts": [{"text": system}]},
                                    "contents": [{"role": "user", "parts": [{"text": user}]}],
                                    "generationConfig": {"temperature": 0.15, "maxOutputTokens": 900}})
            r.raise_for_status()
            txt = r.json()["candidates"][0]["content"]["parts"][0]["text"]
        HEALTH.rec("llm_" + provider, True, (time.time() - t) * 1000)
        return txt
    except Exception as e:
        HEALTH.rec("llm_" + provider, False, (time.time() - t) * 1000, e)
        raise RuntimeError(redact(e)) from None


def parse_review(txt: str, symbols: List[str]) -> dict:
    a, b = txt.find("{"), txt.rfind("}")
    if a < 0 or b < 0:
        raise ValueError("no JSON object in reply")
    obj = json.loads(txt[a:b + 1])
    out = {}
    for r in obj.get("reviews", []):
        s = r.get("symbol")
        if s not in symbols:
            continue
        v = str(r.get("verdict", "")).lower()
        if v not in ("approve", "reject", "wait"):
            v = "wait"
        cl = lambda k: [sanitize(x, 160) for x in (r.get(k) or [])][:4] if isinstance(r.get(k), list) else []
        out[s] = {"verdict": v, "supporting": cl("supporting"), "contradicting": cl("contradicting"),
                  "missing_data": cl("missing_data"), "limitations": cl("limitations")}
    if not out:
        raise ValueError("no valid reviews in reply")
    return out


class LLMReviewAgent(Agent):
    name, title, stage = "llm_review", "Multi-LLM Independent Review", "D"
    depends_on = ("strategy",)
    optional_deps = ("outcome", "risk", "technical", "macro", "reversal", "sentiment", "news", "institutional", "orderflow")
    required_output = ("mode",)
    timeout = 120
    retries = 0

    def _evidence(self, ctx, sym) -> dict:
        g = lambda n: ctx.data(n) or {}
        st = next((s for s in g("strategy").get("setups", []) if s["instrument"] == sym), {})
        ev = {"setup": {k: st.get(k) for k in ("direction", "strategy_name", "entry", "stop_loss", "take_profits",
                                                "risk_reward_net_tp2", "evidence_score")}}
        o = g("outcome").get("outcomes", {}).get(sym)
        if o:
            ev["outcome"] = {"verdict": o["verdict"], "expectancy_R": o["historical_replay"].get("expectancy_R"),
                             "win_rate": o["historical_replay"].get("win_rate")}
        r = g("risk").get("assessments", {}).get(sym)
        if r:
            ev["risk"] = {"verdict": r["verdict"], "veto_reasons": r["veto_reasons"]}
        rv = g("reversal").get("symbols", {}).get(sym)
        if rv:
            ev["reversal"] = {"level": rv["level"], "evidence": rv["evidence"][:4]}
        ins = g("institutional").get("symbols", {}).get(sym)
        if ins:
            ev["institutional"] = {"trade": ins["institutional_trade"], "cot_long_pct": ins["cot_long_pct"]}
        of = g("orderflow").get("symbols", {}).get(sym)
        if of:
            ev["orderflow"] = {"buyer_pct": of.get("buyer_pct"), "seller_pct": of.get("seller_pct")}
        return ev

    def execute(self, ctx, rpt):
        sd = ctx.data("strategy")
        act = [s["instrument"] for s in sd["setups"] if s["direction"] != "NO_TRADE"]
        targets = act[:3] if act else ctx.cfg.symbols[:3]
        keys = [p for p in PROVIDERS if get_secret(PROVIDERS[p])]
        if not keys:
            rpt.data = {"mode": "deterministic_only", "reviews": {}, "disagreements": [],
                        "note": "No free LLM API keys configured. Add GROQ_API_KEY, GEMINI_API_KEY, or OPENROUTER_API_KEY in Settings or .env."}
            raise Skip("no LLM API keys configured - deterministic mode")

        cand_models: Dict[str, List[str]] = {}
        for p in keys:
            try:
                ms = pick_models(p, list_models(p))
                if ms:
                    cand_models[p] = ms
            except Exception as e:
                rpt.warnings.append(f"{p}: model listing failed: {redact(e)}")
        if not cand_models:
            rpt.data = {"mode": "deterministic_only", "reviews": {}, "disagreements": []}
            rpt.warnings.append("no LLM provider usable - deterministic mode")
            return

        pack = json.dumps({s: self._evidence(ctx, s) for s in targets}, default=_jd)
        sysmsg = (
            "You are an independent financial analysis reviewer. Input is structured DATA only. "
            'Reply with JSON ONLY: {"reviews":[{"symbol":"...","verdict":"approve|reject|wait",'
            '"supporting":["..."],"contradicting":["..."],"missing_data":[],"limitations":[]}]}. '
        )
        provs = list(cand_models)
        jobs = [(role, provs[i % len(provs)]) for i, role in enumerate(ROLES)]

        def call_with_fallback(job):
            role, primary_p = job
            order = [primary_p] + [p for p in provs if p != primary_p]
            last_err = ""
            for p in order:
                for m in cand_models[p][:2]:
                    try:
                        txt = llm_chat(p, m, sysmsg + ROLES[role], "EVIDENCE_JSON:\n" + pack, timeout=25)
                        return {"provider": p, "model": m, "reviews": parse_review(txt, targets)}
                    except Exception as e:
                        last_err = f"{p}/{m}: {redact(e)}"
            raise RuntimeError(last_err or "all fallback models failed")

        ok, bad = par(call_with_fallback, jobs, 6)
        for (role, p), e in bad.items():
            rpt.warnings.append(f"{role} ({p}): {e}")
        if not ok:
            rpt.data = {"mode": "deterministic_only", "reviews": {}, "disagreements": []}
            rpt.warnings.append("all LLM reviewers failed - deterministic mode")
            return

        by_sym, dis = {}, []
        for sym in targets:
            vs = {role: v["reviews"][sym]["verdict"] for (role, _), v in ok.items() if sym in v["reviews"]}
            by_sym[sym] = {"verdicts": vs, "counts": {k: list(vs.values()).count(k) for k in ("approve", "reject", "wait")}}
            if len(set(vs.values())) > 1:
                dis.append({"symbol": sym, "verdicts": vs})
        used_models = {f"{v['provider']}:{v['model']}" for v in ok.values()}
        rpt.data = {
            "mode": "llm", "models": sorted(used_models),
            "reviewers": {r[0]: v for r, v in ok.items()},
            "summary": by_sym, "disagreements": dis,
            "failed_reviewers": [r[0] for r in bad],
            "note": "Multi-LLM consensus across free-tier providers with automatic fallback.",
        }
        rpt.sources = sorted(used_models)
        rpt.confidence = round(len(ok) / len(ROLES), 2)


# ----------------------------------------------------------------------------
# AGENT 12 - Final Supervisor
# ----------------------------------------------------------------------------
def detect_conflicts(ctx: Context) -> List[dict]:
    out = []
    tech, mac, sen, of, ins = (ctx.data("technical"), ctx.data("macro"), ctx.data("sentiment"),
                               ctx.data("orderflow"), ctx.data("institutional"))
    for s in ctx.cfg.symbols:
        votes = {}
        if tech and s in tech["symbols"]:
            votes["technical"] = sgn(tech["symbols"][s]["bias"], .25)
        if mac and s in mac["bias"]:
            votes["macro"] = sgn(mac["bias"][s]["score"])
        if sen and s in sen["bias"]:
            votes["sentiment"] = sgn(sen["bias"][s]["score"], .15)
        if of and s in of["symbols"]:
            votes["orderflow"] = sgn(of["symbols"][s]["bias"])
        if ins and s in ins["symbols"]:
            votes["institutional"] = sgn(ins["symbols"][s]["score"])
        v = {k: x for k, x in votes.items() if x != 0}
        if len(set(v.values())) > 1:
            out.append({"symbol": s, "votes": v})
    return out


class SupervisorAgent(Agent):
    name, title, stage, mandatory = "supervisor", "Final AI Supervisor", "E", True
    depends_on = ("strategy", "risk", "outcome", "market_data")
    optional_deps = ("technical", "macro", "sentiment", "institutional", "orderflow", "reversal", "news", "llm_review", "profit_protection")
    required_output = ("decisions",)

    def execute(self, ctx, rpt):
        md, sd, rk, oc = ctx.data("market_data"), ctx.data("strategy"), ctx.data("risk"), ctx.data("outcome")
        rev, mac, llm, pp = ctx.data("reversal"), ctx.data("macro"), ctx.data("llm_review"), ctx.data("profit_protection")
        conflicts = detect_conflicts(ctx)
        cmap = {c["symbol"]: c for c in conflicts}
        decisions = []
        for st in sd["setups"]:
            sym = st["instrument"]
            d = {"instrument": sym, "decision": "NO TRADE", "why": [], "against": [], "setup": None}
            if st["direction"] == "NO_TRADE":
                d["why"] = st["reasons"]
                decisions.append(d)
                continue
            side = st["side"]
            o, r = (oc or {}).get("outcomes", {}).get(sym), (rk or {}).get("assessments", {}).get(sym)
            fresh = md["symbols"].get(sym, {}).get("freshness")
            live = md["symbols"].get(sym, {}).get("live_ok")
            hard_data = []
            if ctx.cfg.live_only and not live:
                hard_data.append(f"live-only mode: data is {fresh}")
            if o is None:
                hard_data.append("trade-outcome calculation missing")
            if r is None:
                hard_data.append("risk assessment missing")
            if st.get("stop_loss") is None:
                hard_data.append("stop-loss missing")
            if hard_data:
                d.update(decision="NO TRADE", against=hard_data)
            else:
                hard_risk = []
                if r["verdict"] != "APPROVE":
                    hard_risk += [f"risk veto: {x}" for x in r["veto_reasons"]]
                if st["risk_reward_net_tp2"] < ctx.cfg.min_rr:
                    hard_risk.append("minimum reward/risk not met")
                d["setup"] = st
                if hard_risk:
                    d.update(decision="REJECTED SETUP", against=hard_risk)
                else:
                    soft = []
                    if o["verdict"] != "PASS":
                        soft += [f"outcome warning: {x}" for x in o["fail_reasons"]]
                    rv = (rev or {}).get("symbols", {}).get(sym)
                    adverse = rv and rv["level"] >= 2 and rv.get("direction") == ("bearish" if side == 1 else "bullish")
                    if adverse:
                        d["decision"] = "REVERSAL WATCH"
                        soft.append(f"{rv['label']}: {', '.join(rv['evidence'][:3])}")
                    if mac and sym in mac["bias"] and sgn(mac["bias"][sym]["score"], 0.4) == -side:
                        soft.append(f"macro bias opposes setup ({mac['bias'][sym]['score']:+.2f})")
                    if sym in cmap and len(cmap[sym]["votes"]) >= 3:
                        soft.append(f"agent conflict: {cmap[sym]['votes']}")
                    if llm and llm.get("mode") == "llm" and sym in llm["summary"]:
                        c = llm["summary"][sym]["counts"]; n = sum(c.values())
                        if n and c["reject"] * 2 >= n:
                            soft.append(f"LLM reviewers lean reject {c}")
                    if soft and d["decision"] == "NO TRADE":
                        d["decision"] = "WAIT FOR CONFIRMATION"
                    if not soft:
                        d["decision"] = f"APPROVED {'BUY' if side == 1 else 'SELL'} SETUP"
                    d["against"] = soft
                    d["why"] = st["technical_evidence"] + [
                        f"Outcome: {o['historical_replay'].get('expectancy_R')}R avg over {o['historical_replay'].get('n')} analogues",
                        f"Risk: {r['verdict']} ({r['units']} units, ${r['risk_usd']} risk)",
                    ]
            decisions.append(d)
        pos_dec = [{"id": p["id"], "symbol": p["symbol"], "decision": p["decision"], "actions": p["actions"], "r": p["r_multiple"]}
                   for p in (pp or {}).get("positions", [])]
        versions = {n: ctx.reports[n].version for n in ctx.reports}
        rpt.data = {
            "decisions": decisions, "position_decisions": pos_dec, "conflicts": conflicts,
            "source_report_versions": versions,
            "statuses": {n: r.status for n, r in ctx.reports.items()},
            "disclaimer": "Analytical decision support & paper-trading simulation only. No real-money broker order is placed.",
        }
        rpt.sources = ["All 13 upstream agent reports"]
        rpt.confidence = round(float(np.mean([r.confidence for r in ctx.reports.values() if r.confidence is not None] or [0])), 2)


# ----------------------------------------------------------------------------
# Orchestrator
# ----------------------------------------------------------------------------
def default_agents() -> List[Agent]:
    return [
        MarketDataAgent(), MacroAgent(), NewsAgent(), SentimentAgent(), InstitutionalAgent(),
        TechnicalAgent(), OrderFlowAgent(), ReversalAgent(),
        StrategyAgent(), OutcomeAgent(), RiskAgent(), ProfitProtectionAgent(),
        LLMReviewAgent(), SupervisorAgent(),
    ]


class WorkflowEngine:
    GOOD = ("OK", "DEGRADED")

    def __init__(self, ctx: Context, agents: Optional[List[Agent]] = None):
        self.ctx = ctx
        self.agents = {a.name: a for a in (agents or default_agents())}

    def closure(self, names: List[str]) -> List[str]:
        need, stack = set(), list(names)
        while stack:
            n = stack.pop()
            if n in need:
                continue
            need.add(n)
            for d in self.agents[n].depends_on:
                if d not in self.ctx.reports or self.ctx.reports[d].status not in self.GOOD:
                    stack.append(d)
        return list(need)

    def run(self, only: Optional[List[str]] = None, progress: Optional[Callable[[str, AgentReport], None]] = None) -> Dict[str, AgentReport]:
        ctx = self.ctx
        ctx.run_id = uuid.uuid4().hex[:10]
        names = self.closure(only) if only else list(self.agents)
        pending, running, done = set(names), {}, set()
        ctx.db.audit(ctx.run_id, "INFO", "engine", f"run start: {sorted(names)}")
        prev = {k: v.data for k, v in ctx.reports.items()} if only is None else {}
        if only is None:
            ctx.reports.clear()
        with ThreadPoolExecutor(max_workers=8) as ex:
            while pending or running:
                for n in sorted(pending):
                    a = self.agents[n]
                    if any(d in names and d not in done for d in a.depends_on):
                        continue
                    bad = [d for d in a.depends_on if d not in ctx.reports or ctx.reports[d].status not in self.GOOD]
                    pending.discard(n)
                    if bad:
                        r = AgentReport(agent=n, title=a.title, stage=a.stage, status="BLOCKED", started=iso(), finished=iso(),
                                        version=ctx.db.next_version(n), waiting_on=bad,
                                        errors=[f"blocked: required upstream agent(s) not healthy: {bad}"])
                        ctx.reports[n] = r; done.add(n); ctx.db.save_report(ctx.run_id, r)
                        ctx.db.audit(ctx.run_id, "WARN", n, r.errors[0])
                        if progress:
                            progress(n, r)
                    else:
                        running[n] = (ex.submit(a.run, ctx), time.time())
                if not running:
                    continue
                wait([f for f, _ in running.values()], timeout=0.2, return_when=FIRST_COMPLETED)
                for n, (f, t0) in list(running.items()):
                    a = self.agents[n]
                    if f.done():
                        r = f.result()
                    elif time.time() - t0 > a.timeout * (a.retries + 1):
                        r = AgentReport(agent=n, title=a.title, stage=a.stage, status="TIMEOUT",
                                        started=iso(datetime.fromtimestamp(t0, UTC)),
                                        finished=iso(), version=ctx.db.next_version(n), errors=[f"exceeded {a.timeout}s timeout"])
                    else:
                        continue
                    running.pop(n); done.add(n)
                    ctx.reports[n] = r
                    ctx.db.save_report(ctx.run_id, r)
                    ctx.db.audit(ctx.run_id, "ERROR" if r.status in ("FAILED", "TIMEOUT") else "INFO", n, f"{r.status} in {r.duration_s}s {r.errors[:1]}")
                    if progress:
                        progress(n, r)
        alerts = generate_alerts(prev, ctx)
        for sev, msg in alerts:
            ctx.db.add_alert(ctx.run_id, sev, msg)
        sup = ctx.data("supervisor")
        ctx.db.exec("INSERT OR REPLACE INTO runs(run_id,ts,summary) VALUES(?,?,?)",
                    (ctx.run_id, iso(), json.dumps({"decisions": [(d["instrument"], d["decision"]) for d in (sup or {}).get("decisions", [])],
                                                    "statuses": {n: r.status for n, r in ctx.reports.items()}}, default=_jd)))
        ctx.db.audit(ctx.run_id, "INFO", "engine", "run complete")
        return ctx.reports


def generate_alerts(prev: dict, ctx: Context) -> List[tuple]:
    out = []
    sup, psup = ctx.data("supervisor"), prev.get("supervisor")
    pm = {d["instrument"]: d["decision"] for d in (psup or {}).get("decisions", [])}
    for d in (sup or {}).get("decisions", []):
        if d["decision"].startswith("APPROVED") and pm.get(d["instrument"]) != d["decision"]:
            out.append(("INFO", f"{d['instrument']}: {d['decision']}"))
        if d["decision"] == "REVERSAL WATCH" and pm.get(d["instrument"]) != "REVERSAL WATCH":
            out.append(("WARN", f"{d['instrument']}: reversal risk against active setup"))
    for p in (sup or {}).get("position_decisions", []):
        if p["decision"] != "HOLD":
            out.append(("WARN", f"position #{p['id']} {p['symbol']}: {p['decision']}"))
    for n, r in ctx.reports.items():
        if r.status in ("FAILED", "TIMEOUT"):
            out.append(("ERROR", f"agent {n} {r.status}"))
    return out


# ----------------------------------------------------------------------------
# Self-test (synthetic data ONLY for testing)
# ----------------------------------------------------------------------------
def synthetic_fetcher(symbol: str, tf: str) -> pd.DataFrame:
    n = {"1mo": 120, "1wk": 260, "1d": 500, "4h": 1500, "1h": 4000, "15m": 3000, "5m": 3000, "1m": 1000}[tf]
    step = {"1mo": "30D", "1wk": "7D", "1d": "1D", "4h": "4h", "1h": "1h", "15m": "15min", "5m": "5min", "1m": "1min"}[tf]
    rng = np.random.default_rng(sum(map(ord, symbol)))
    base = 1.1 if INSTR.get(symbol, ("", "fx"))[1] == "fx" else 2600.0 if symbol == "XAUUSD" else 100.0
    base = 150.0 if symbol.endswith("JPY") else base
    vol = 0.0006 * {"1mo": 8, "1wk": 5, "1d": 3, "4h": 1.6, "1h": 1, "15m": .5, "5m": .3, "1m": .15}[tf]
    regime = np.repeat(rng.choice([-1, 1], size=n // 80 + 1) * 0.05, 80)[:n]
    ret = rng.normal(regime * vol, vol)
    close = base * np.exp(np.cumsum(ret))
    op = np.r_[close[0], close[:-1]]
    hi = np.maximum(op, close) * (1 + np.abs(rng.normal(0, vol / 2, n)))
    lo = np.minimum(op, close) * (1 - np.abs(rng.normal(0, vol / 2, n)))
    idx = pd.date_range(end=pd.Timestamp.now(tz="UTC").floor("min"), periods=n, freq=step)
    return pd.DataFrame({"open": op, "high": hi, "low": lo, "close": close, "volume": rng.integers(100, 1000, n).astype(float)}, index=idx)


def selftest() -> int:
    import tempfile
    os.environ.pop("GROQ_API_KEY", None); os.environ.pop("GEMINI_API_KEY", None); os.environ.pop("OPENROUTER_API_KEY", None)
    db = DB(os.path.join(tempfile.mkdtemp(), "t.db"))
    cfg = Config(symbols=["EURUSD", "USDJPY", "XAUUSD"], mc_paths=400)
    ctx = Context(cfg, DataStore(synthetic_fetcher), db)
    p0 = float(ctx.store.get("EURUSD", "1h").close.iloc[-1])
    db.add_position("EURUSD", "BUY", p0 * 0.995, p0 * 0.99, p0 * 1.01, 1000, strategy="TREND_PULLBACK")
    t = time.time()
    reps = WorkflowEngine(ctx).run()
    print(f"workflow finished in {time.time() - t:.1f}s ({len(reps)} agents)")
    fails = 0
    for n, r in reps.items():
        print(f"  {n:18s} {r.status:9s} {r.duration_s:6.1f}s conf={r.confidence} warn={len(r.warnings)}")
    must_ok = ["market_data", "technical", "orderflow", "reversal", "strategy", "outcome", "risk", "profit_protection", "supervisor"]
    for n in must_ok:
        if reps[n].status not in ("OK", "DEGRADED"):
            print("FAIL", n); fails += 1
    df = synthetic_fetcher("EURUSD", "1h")
    e_full, _, _ = signal_events(df)
    e_cut, _, _ = signal_events(df.iloc[:-300])
    if not (e_full.iloc[:-300].values == e_cut.values).all():
        print("FAIL lookahead in signal_events"); fails += 1
    bt = run_backtest(df, 0.00012, cfg)
    print("  backtest:", bt["all"])
    print("PASS" if not fails else f"{fails} FAILURES")
    return fails


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(1 if selftest() else 0)
    print("Run the dashboard with: streamlit run app.py   |   self-test: python workflow.py --selftest")
