"""
MacroPilot AI - Streamlit Multi-Agent Trading Intelligence & Paper-Execution Command Center.
Analytical decision support & simulated paper-execution desk only (no broker, no MT5).
"""
import json
import os
import time

import numpy as np
import pandas as pd
import streamlit as st

import workflow as wf

st.set_page_config(page_title="MacroPilot AI", page_icon="🧭", layout="wide")

SYNTH = os.environ.get("MACROPILOT_SYNTHETIC_TEST") == "1"


@st.cache_resource
def core():
    return wf.DB(), wf.DataStore(wf.synthetic_fetcher if SYNTH else None)


db, store = core()
if "cfg" not in st.session_state:
    st.session_state.cfg = wf.Config()
if "reports" not in st.session_state:
    st.session_state.reports = {}
if "last_run" not in st.session_state:
    st.session_state.last_run = 0.0
cfg: wf.Config = st.session_state.cfg
reports = st.session_state.reports


def make_engine():
    return wf.WorkflowEngine(wf.Context(cfg, store, db, reports))


def run_workflow(only=None):
    eng = make_engine()
    box = st.status("Running 14-agent intelligence workflow...", expanded=True)

    def prog(n, r):
        icon = "✅" if r.status in ("OK", "DEGRADED") else "⏭️" if r.status == "SKIPPED" else "⚠️"
        box.write(f"{icon} **{n}** — {r.status} ({r.duration_s}s)")

    eng.run(only=only, progress=prog)
    box.update(label="Workflow complete", state="complete", expanded=False)
    st.session_state.last_run = time.time()


def D(name):
    r = reports.get(name)
    return r.data if r and r.status in ("OK", "DEGRADED") else None


def need(name):
    r = reports.get(name)
    if r is None:
        st.info(f"No `{name}` report yet — click **▶ Run All Workflow** in the sidebar.")
        return None
    if r.status not in ("OK", "DEGRADED"):
        st.error(f"`{name}` is {r.status}: {'; '.join(r.errors or r.warnings)}")
        return None
    for w in r.warnings[:4]:
        st.caption(f"⚠️ {w}")
    return r.data


def execute_paper_trade(s: dict):
    db.add_position(
        symbol=s["instrument"],
        side=s["direction"],
        entry=float(s["entry"]),
        sl=float(s["stop_loss"]),
        tp=float(s["take_profits"][0]),
        tp2=float(s["take_profits"][1]) if len(s["take_profits"]) > 1 else None,
        tp3=float(s["take_profits"][2]) if len(s["take_profits"]) > 2 else None,
        size=float(s.get("size_estimate_units") or 1000.0),
        risk_usd=float(s.get("risk_usd") or 0.0),
        strategy=str(s.get("strategy_name") or "STRATEGY"),
        note=f"Paper trade | {s.get('strategy_name', '')} | RR {s.get('risk_reward_net_tp2', '')}",
    )


BADGE = {
    "OK": "🟢", "DEGRADED": "🟡", "FAILED": "🔴", "SKIPPED": "⚪",
    "BLOCKED": "🟠", "TIMEOUT": "🔴", "RUNNING": "🔵", "PENDING": "⚪",
}

# ---------------------------------------------------------------- sidebar
PAGES = [
    "Executive Dashboard", "Live Forex", "Commodities", "Crypto",
    "Institutional Flow", "Order Flow", "Technical Analysis",
    "AI Trading Setups", "Profit Protection", "Reversal Detection",
    "Macroeconomic Intelligence", "Market Sentiment", "News Intelligence",
    "Risk Management", "Multi-LLM Consensus", "Multi-Agent Command Center",
    "Backtesting", "Performance Analytics", "Data Provider Health", "Application Settings",
]
st.sidebar.title("🧭 MacroPilot AI")
page = st.sidebar.radio("Navigation", PAGES, label_visibility="collapsed")
if st.sidebar.button("▶ Run All Workflow", type="primary", use_container_width=True):
    run_workflow()

auto = st.sidebar.toggle("Continuous monitoring", value=False)
if auto:
    try:
        from streamlit_autorefresh import st_autorefresh
        st_autorefresh(interval=max(60, cfg.refresh_seconds) * 1000, key="auto")
        if time.time() - st.session_state.last_run >= max(60, cfg.refresh_seconds) - 2:
            run_workflow()
    except ImportError:
        st.sidebar.warning("Install streamlit-autorefresh for auto-refresh")

st.sidebar.caption(
    f"Last run: {wf.to_pkt(pd.Timestamp(st.session_state.last_run, unit='s', tz='UTC')) if st.session_state.last_run else '-'}"
)
st.sidebar.caption(f"Open sessions (UTC approx): {', '.join(wf.open_sessions()) or 'FX/Comm closed (Crypto 24/7)'}")
if SYNTH:
    st.error("SYNTHETIC TEST DATA ACTIVE — not real market data.")
st.sidebar.caption("Simulated Paper Execution Desk & Analytical Support. No broker / MT5 connection.")
st.title(page)


def df_show(rows, **kw):
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True, **kw)


# ---------------------------------------------------------------- chart with News Impact & Trade Setup
def chart(sym: str, tf: str, levels: bool = True, setup: dict = None, show_news: bool = True):
    import plotly.graph_objects as go

    full_df = store.get(sym, tf)
    df = full_df.tail(180)
    fig = go.Figure(go.Candlestick(x=df.index, open=df.open, high=df.high, low=df.low, close=df.close, name=sym))

    for n, col in ((20, "#38bdf8"), (50, "#f59e0b"), (200, "#94a3b8")):
        if len(full_df) >= n:
            fig.add_scatter(x=df.index, y=wf.ema(full_df.close, n).tail(180), name=f"EMA{n}", line=dict(width=1.2, color=col))

    if levels:
        k = wf.key_levels(df)
        for v in k["resistance"]:
            fig.add_hline(y=v, line_dash="dot", line_width=1, line_color="#ef4444", opacity=0.45)
        for v in k["support"]:
            fig.add_hline(y=v, line_dash="dot", line_width=1, line_color="#22c55e", opacity=0.45)

    # Overlay Trade Setup (Entry, SL, TP1, TP2, TP3)
    if setup is None:
        sd = D("strategy")
        if sd:
            match = next((s for s in sd.get("setups", []) if s["instrument"] == sym and s["direction"] != "NO_TRADE"), None)
            setup = match
    if setup and setup.get("direction") != "NO_TRADE":
        fig.add_hline(y=setup["entry"], line_dash="solid", line_width=1.5, line_color="#3b82f6",
                      annotation_text=f"ENTRY ({setup['direction']}) {setup['entry']:.5f}", annotation_position="top left")
        fig.add_hline(y=setup["stop_loss"], line_dash="dash", line_width=1.5, line_color="#ef4444",
                      annotation_text=f"SL {setup['stop_loss']:.5f}", annotation_position="bottom left")
        for idx_tp, tp_val in enumerate(setup.get("take_profits", []), start=1):
            fig.add_hline(y=tp_val, line_dash="dash", line_width=1.2, line_color="#10b981",
                          annotation_text=f"TP{idx_tp} {tp_val:.5f}", annotation_position="top right")

    # Overlay News Impact on Chart
    nd = D("news")
    if show_news and nd and nd.get("events"):
        ccy = {wf.INSTR[sym][2], wf.INSTR[sym][3]} & {"USD", "EUR", "GBP", "JPY", "CHF", "AUD", "NZD", "CAD"}
        if wf.INSTR[sym][1] in ("commodity", "crypto"):
            ccy = ccy | {"USD"}
        t_min, t_max = df.index.min(), df.index.max()
        plotted = 0
        for ev in nd["events"]:
            if ev.get("currency") not in ccy or ev.get("impact") not in ("High", "Medium"):
                continue
            ev_t = pd.Timestamp(ev["time_utc"])
            if ev_t.tzinfo is None:
                ev_t = ev_t.tz_localize("UTC")
            if t_min <= ev_t <= t_max and plotted < 12:
                col = "#ef4444" if ev["impact"] == "High" else "#f59e0b"
                fig.add_vline(x=ev_t, line_width=1.2, line_dash="dashdot", line_color=col, opacity=0.75)
                fig.add_annotation(
                    x=ev_t, y=1.0, yref="paper",
                    text=f"📰 {ev['currency']} {ev['title'][:22]}",
                    showarrow=False, textangle=-90, xanchor="left", yanchor="top",
                    font=dict(size=10, color=col),
                )
                plotted += 1

    fig.update_layout(
        height=500, template="plotly_dark", xaxis_rangeslider_visible=False,
        margin=dict(l=10, r=10, t=25, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------- pages
def p_exec():
    if "supervisor" not in reports:
        st.info("Click **▶ Run All Workflow** in the sidebar to run all 14 autonomous agents.")
        return
    sup = need("supervisor")
    if not sup:
        return
    c = st.columns(4)
    c[0].metric("Tracked Symbols", len(cfg.symbols))
    c[1].metric("Approved Setups", sum(d["decision"].startswith("APPROVED") for d in sup["decisions"]))
    c[2].metric("Agents Healthy", f"{sum(r.status in ('OK', 'DEGRADED') for r in reports.values())}/{len(reports)}")
    c[3].metric("Open Paper Positions", len(db.open_positions()))

    st.subheader("Supervisor Decisions & One-Click Paper Execution")
    for d in sup["decisions"]:
        icon = "✅" if d["decision"].startswith("APPROVED") else "⏳" if d["decision"] in ("WAIT FOR CONFIRMATION", "REVERSAL WATCH") else "⛔"
        with st.expander(f"{icon} {d['instrument']} — {d['decision']}", expanded=d["decision"].startswith("APPROVED") or d["decision"] == "WAIT FOR CONFIRMATION"):
            for w in d["why"]:
                st.write("• " + w)
            for a in d["against"]:
                st.write("⚠️ " + a)
            s = d.get("setup")
            if s and s.get("direction") != "NO_TRADE":
                col1, col2, col3, col4, col5 = st.columns(5)
                col1.metric("Direction", s["direction"])
                col2.metric("Entry", f"{s['entry']:.5f}")
                col3.metric("Stop Loss", f"{s['stop_loss']:.5f}")
                col4.metric("TP1 / TP2", f"{s['take_profits'][0]:.5f} / {s['take_profits'][1]:.5f}")
                col5.metric("R:R (TP2)", s["risk_reward_net_tp2"])
                if st.button(f"⚡ Execute Paper {s['direction']} ({s['instrument']})", key=f"exec_home_{s['instrument']}"):
                    execute_paper_trade(s)
                    st.success(f"Paper {s['direction']} executed for {s['instrument']} @ {s['entry']:.5f} (SL {s['stop_loss']:.5f}, TP2 {s['take_profits'][1]:.5f}).")

    inst = D("institutional")
    of = D("orderflow")
    if inst or of:
        st.subheader("Live Order Flow & Institutional Snapshot")
        snap = []
        for sym in cfg.symbols:
            row = {"Symbol": sym}
            if of and sym in of["symbols"]:
                o = of["symbols"][sym]
                row["Buyers %"] = f"{o.get('buyer_pct', 50)}%"
                row["Sellers %"] = f"{o.get('seller_pct', 50)}%"
                row["OrderFlow Source"] = o.get("volume_type", "-")[:32]
            if inst and sym in inst["symbols"]:
                i = inst["symbols"][sym]
                row["Inst. Trade"] = i["institutional_trade"]
                row["COT Long %"] = f"{i['cot_long_pct']}%"
                row["COT Short %"] = f"{i['cot_short_pct']}%"
                row["COT WoW Vol"] = i["cot_wow_volume_change"]
            snap.append(row)
        df_show(snap)

    if sup["position_decisions"]:
        st.subheader("Active Paper Position Management")
        df_show(sup["position_decisions"])
    al = db.q("SELECT ts,severity,msg FROM alerts ORDER BY id DESC LIMIT 12")
    if al:
        st.subheader("System Alerts")
        df_show(al)
    st.caption(sup["disclaimer"])


def price_table(symbols):
    md = need("market_data")
    if not md:
        return
    rows = [
        {"symbol": s, "price": v["price"], "freshness": v["freshness"], "type": v["data_type"],
         "age_min": v["age_minutes"], "last bar (PKT)": v["last_bar_pkt"], "spread (assumed)": v["spread_assumed"],
         "1h gaps": v["missing_candles_1h"], "x-check %": v["cross_check"].get("max_discrepancy_pct")}
        for s, v in md["symbols"].items() if s in symbols
    ]
    df_show(rows)
    sel = st.selectbox("Chart Instrument", [r["symbol"] for r in rows] or [None], key="sel_" + str(symbols[:1]))
    if sel:
        tf = st.selectbox("Timeframe", ["1h", "15m", "5m", "4h", "1d"], key="pt_" + str(symbols[:1]))
        try:
            chart(sel, tf, show_news=True)
        except Exception as e:
            st.warning(wf.redact(e))


def p_fx(): price_table(wf.FX_SYMBOLS)
def p_comm(): price_table(wf.COMMODITY_SYMBOLS)
def p_crypto(): price_table(wf.CRYPTO_SYMBOLS)


def p_inst():
    d = need("institutional")
    if not d:
        return
    st.write("**Institutional Positioning, Sentiment, Current Trade (BUY/SELL) % & Volume**")
    rows = []
    for s, v in d["symbols"].items():
        w = v.get("live_whale_flow") or {}
        e = v.get("etf_flow") or {}
        rows.append({
            "Symbol": s,
            "Inst. Trade": v["institutional_trade"],
            "Sentiment": v["sentiment"],
            "COT Long %": f"{v['cot_long_pct']}%",
            "COT Short %": f"{v['cot_short_pct']}%",
            "COT Net Contracts": v["cot_net_contracts"],
            "COT WoW Vol Change": v["cot_wow_volume_change"],
            "COT Open Interest": v["cot_open_interest"],
            "ETF Proxy": e.get("etf_ticker", "-"),
            "ETF Buy %": f"{e['etf_buy_pct']}%" if e else "-",
            "ETF Vol ($M)": e.get("dollar_volume_m", "-"),
            "Live Whale Buy %": f"{w['whale_buy_pct']}%" if w else "-",
            "Whale Vol": f"{w.get('whale_buy_vol', 0)} B / {w.get('whale_sell_vol', 0)} S" if w else "-",
            "Cadence": v["data_cadence"],
        })
    df_show(rows)
    with st.expander("Raw CFTC COT Institutional Contracts Table"):
        st.json(d["cot"])
    st.caption(d["note"])


def p_flow():
    d = need("orderflow")
    if not d:
        return
    rows = []
    for s, x in d["symbols"].items():
        rows.append({
            "Symbol": s,
            "Buyers %": f"{x.get('buyer_pct', 50)}%",
            "Sellers %": f"{x.get('seller_pct', 50)}%",
            "L2 Book Bid %": f"{x['book_bid_pct']}%" if "book_bid_pct" in x else "-",
            "L2 Book Ask %": f"{x['book_ask_pct']}%" if "book_ask_pct" in x else "-",
            "Buy Vol": x.get("buy_volume", "-"),
            "Sell Vol": x.get("sell_volume", "-"),
            "Net Delta": x.get("delta", x.get("imbalance", "-")),
            "CVD": x.get("cvd_last", "-"),
            "Divergence": x.get("delta_divergence") or x.get("volume_divergence") or "-",
            "15m Sweep": x.get("sweep_15m") or "-",
            "POC / VAH / VAL": f"{x['volume_profile']['poc']} / {x['volume_profile']['vah']} / {x['volume_profile']['val']}" if x.get("volume_profile") else "-",
            "Data Source": x.get("volume_type", "-"),
        })
    df_show(rows)
    st.caption("Crypto & XAUUSDT use live exchange aggressor trades + L2 order book depth. Futures use contract volume; Spot FX uses price-action close-location pressure only.")


def p_tech():
    d = need("technical")
    if not d:
        return
    sym = st.selectbox("Instrument", list(d["symbols"]))
    s = d["symbols"][sym]
    st.metric("Multi-timeframe bias", f"{s['label']} ({s['bias']:+.2f})", f"alignment {s['alignment']}")
    rows = [
        {"TF": tf, "trend": b["trend"], "score": b["score"], "RSI": b["rsi"], "ADX": b["adx"], "ATR": b["atr"],
         "MACD hist": b["macd_hist"], "structure": b["structure"]["trend"], "BOS": b["structure"]["bos"],
         "CHoCH": b["structure"]["choch"], "sweep": b["sweep"], "volatility": b["volatility"]}
        for tf, b in s["tfs"].items()
    ]
    df_show(rows)
    tf = st.selectbox("Chart TF", list(s["tfs"]), index=min(3, len(s["tfs"]) - 1))
    chart(sym, tf, show_news=True)
    b = s["tfs"][tf]
    with st.expander("Levels, FVG, Order Blocks, Fibonacci"):
        st.json({k: b[k] for k in ("levels", "fvg", "order_blocks", "fib", "ema", "vwap")})


def p_setups():
    sd, oc = need("strategy"), D("outcome")
    if not sd:
        return
    sup = D("supervisor")
    dec = {x["instrument"]: x for x in (sup or {}).get("decisions", [])}
    for s in sd["setups"]:
        d = dec.get(s["instrument"], {})
        title = f"{s['instrument']} — {s['direction']} ({s.get('strategy_name', '')})" + (f" → {d['decision']}" if d else "")
        with st.expander(title, expanded=s["direction"] != "NO_TRADE"):
            if s["direction"] == "NO_TRADE":
                st.write("; ".join(s["reasons"]))
                continue
            c = st.columns(5)
            c[0].metric("Entry", f"{s['entry']:.5f}")
            c[1].metric("Stop Loss", f"{s['stop_loss']:.5f}")
            c[2].metric("TP1 / TP2 / TP3", f"{s['take_profits'][0]:.5f} | {s['take_profits'][1]:.5f} | {s['take_profits'][2]:.5f}")
            c[3].metric("R:R (TP2)", s["risk_reward_net_tp2"])
            c[4].metric("Evidence Score", s["evidence_score"])
            st.write(f"**Size Estimate:** {s['size_estimate_units']} units for **${s['risk_usd']}** risk · **Expires:** {wf.to_pkt(s['expires'])}")
            for k in ("fundamental_bias", "institutional_bias", "multi_tf_technical", "liquidity_evidence", "news_risk"):
                st.write(f"**{k.replace('_', ' ').title()}:** {s.get(k, '-')}")
            if st.button(f"⚡ Execute Paper {s['direction']} ({s['instrument']})", key=f"exec_setup_{s['instrument']}"):
                execute_paper_trade(s)
                st.success(f"Paper {s['direction']} opened for {s['instrument']} @ {s['entry']:.5f}!")
            chart(s["instrument"], "1h", setup=s, show_news=True)
            o = (oc or {}).get("outcomes", {}).get(s["instrument"])
            if o:
                st.markdown(f"#### Outcome Simulation: **{o['verdict']}**")
                h, m = o["historical_replay"], o["monte_carlo_baseline"]
                df_show([
                    {"Source": "Historical Replay", "Samples": h["n"], "Win Rate": h.get("win_rate"),
                     "Expectancy R": h.get("expectancy_R"), "Profit Factor": h.get("profit_factor"), "t-stat": h.get("tstat")},
                    {"Source": "Monte Carlo (No-Edge Baseline)", "Samples": m["paths"], "Win Rate": m["p_tp1"],
                     "Expectancy R": m["baseline_expectancy_R"], "Profit Factor": None, "t-stat": None},
                ])


def p_pp():
    st.subheader("Quick Paper Trade Execution Ticket (Simulated)")
    with st.form("pos"):
        c = st.columns(6)
        sym = c[0].selectbox("Symbol", wf.TRADABLE)
        side = c[1].selectbox("Side", ["BUY", "SELL"])
        live_px = 0.0
        try:
            live_px = float(store.get(sym, "1h").close.iloc[-1])
        except Exception:
            pass
        entry = c[2].number_input("Entry (0 = live)", value=live_px, format="%.5f")
        sl = c[3].number_input("Stop Loss (0 = auto ATR)", value=0.0, format="%.5f")
        tp = c[4].number_input("Take Profit (0 = auto 2.5R)", value=0.0, format="%.5f")
        size = c[5].number_input("Units", value=1000.0)
        if st.form_submit_button("⚡ Execute Paper Trade") and entry > 0:
            if sl == 0.0 or tp == 0.0:
                try:
                    df = store.get(sym, "1h")
                    a = float(wf.atr(df).iloc[-1])
                    sgn_i = 1 if side == "BUY" else -1
                    if sl == 0.0:
                        sl = entry - sgn_i * cfg.sl_atr_mult * a
                    if tp == 0.0:
                        tp = entry + sgn_i * 2.5 * abs(entry - sl)
                except Exception:
                    pass
            if sl > 0:
                db.add_position(sym, side, entry, sl, tp, size, strategy="MANUAL_TICKET")
                st.success(f"Executed Paper {side} {sym} @ {entry:.5f} (SL {sl:.5f}, TP {tp:.5f}).")

    pos = db.open_positions()
    if pos:
        st.subheader("Open Paper Positions & Live Management")
        d = D("profit_protection")
        pmap = {p["id"]: p for p in (d or {}).get("positions", [])}
        for p in pos:
            pp = pmap.get(p["id"])
            px = pp["price"] if pp else p["entry"]
            r_mult = pp["r_multiple"] if pp else 0.0
            u_usd = pp["unrealized_usd"] if pp else 0.0
            dec = pp["decision"] if pp else "OPEN"
            with st.expander(f"#{p['id']} {p['symbol']} {p['side']} | {dec} | {r_mult:+.2f}R (${u_usd:+.2f})", expanded=True):
                c1, c2, c3, c4, c5 = st.columns(5)
                c1.metric("Entry", f"{p['entry']:.5f}")
                c2.metric("Live Price", f"{px:.5f}")
                c3.metric("Stop Loss", f"{p['sl']:.5f}")
                c4.metric("TP1 / TP2", f"{p['tp']:.5f} / {p.get('tp2') or '-'}")
                c5.metric("Units", f"{p['size']:.2f}")
                if pp:
                    for a in pp["actions"]:
                        st.write("• " + a)
                b1, b2, b3, b4 = st.columns(4)
                if pp and b1.button("Move SL to Break-Even", key=f"be_{p['id']}"):
                    db.update_position_sl(p["id"], pp["break_even_stop"]); st.rerun()
                if pp and pp.get("trailing_stop") and b2.button("Apply ATR Trail SL", key=f"tr_{p['id']}"):
                    db.update_position_sl(p["id"], pp["trailing_stop"]); st.rerun()
                if b3.button("Partial Close 50%", key=f"pc_{p['id']}"):
                    db.partial_close_position(p["id"], 0.5, px, u_usd * 0.5); st.rerun()
                if b4.button("Close at Market", key=f"cl_{p['id']}"):
                    db.close_position(p["id"], px, u_usd); st.rerun()


def p_rev():
    d = need("reversal")
    if not d:
        return
    for s, v in d["symbols"].items():
        icon = ["🟢", "🟡", "🟠", "🔴"][v["level"]]
        with st.expander(f"{icon} {s} — {v['label']} (trend {v['trend']})", expanded=v["level"] > 0):
            st.write(f"Potential reversal: **{v.get('potential_reversal')}**")
            for e in v["evidence"]:
                st.write("• " + e)
            if "protective_action" in v:
                st.write("Suggested protective action: " + v["protective_action"])


def p_macro():
    d = need("macro")
    if not d:
        return
    c = st.columns(3)
    c[0].metric("USD strength score", d["usd_score"], d["usd_label"])
    f = d["facts"]
    c[1].metric("US 10Y", f.get("us10y"), f.get("us10y_20d_change_pp"))
    c[2].metric("DXY 20d %", f.get("dxy_20d_return_pct"))
    st.json(f)
    df_show([{"symbol": s, **v} for s, v in d["bias"].items()])


def p_sent():
    d = need("sentiment")
    if not d:
        return
    st.metric("Risk regime", d["risk_regime"], d["risk_score"])
    df_show([{"symbol": s, **v} for s, v in d["bias"].items()])
    st.caption(d["limitations"])


def p_news():
    d = need("news")
    if not d:
        return
    st.write("**Economic Calendar Events (plotted directly on charts)**")
    df_show([{k: e[k] for k in ("time_pkt", "currency", "impact", "title", "forecast", "previous", "actual")} for e in d["events"]])
    st.write("**Per-Symbol News Risk**")
    df_show([{"symbol": s, **v} for s, v in d["symbol_risk"].items()])
    st.write("**Latest Headlines**")
    df_show(d["headlines"])


def p_risk():
    d = need("risk")
    if not d:
        return
    st.json(d["settings"])
    for s, a in d["assessments"].items():
        with st.expander(f"{'✅' if a['verdict'] == 'APPROVE' else '⛔'} {s} — {a['verdict']}"):
            df_show(a["checks"])


def p_llm():
    st.subheader("Free Multi-LLM Consensus (Groq, Google Gemini, OpenRouter)")
    if "llm_review" in reports:
        r = reports["llm_review"]
        st.write(f"Status: **{r.status}** · mode: **{r.data.get('mode', '-')}**")
        for w in r.warnings:
            st.caption("⚠️ " + w)
        if r.data.get("mode") == "llm":
            st.write("**Active Free Models:**", ", ".join(r.data.get("models", [])))
            for sym, s in r.data["summary"].items():
                st.subheader(sym)
                df_show([{"Reviewer": k, "Verdict": v} for k, v in s["verdicts"].items()])
            for role, v in r.data["reviewers"].items():
                with st.expander(f"{role} ({v['provider']} / {v['model']})"):
                    st.json(v["reviews"])
        else:
            st.info(r.data.get("note", "Add free API keys below to enable all 6 independent LLM reviewers."))

    with st.expander("Configure & Test Free LLM Keys (Session Only)", expanded="llm_review" not in reports):
        c1, c2, c3 = st.columns(3)
        gk = c1.text_input("GROQ_API_KEY", value=wf.get_secret("GROQ_API_KEY"), type="password")
        gmk = c2.text_input("GEMINI_API_KEY", value=wf.get_secret("GEMINI_API_KEY"), type="password")
        ork = c3.text_input("OPENROUTER_API_KEY", value=wf.get_secret("OPENROUTER_API_KEY"), type="password")
        if st.button("Save Keys to Session & Test"):
            for k, val in (("GROQ_API_KEY", gk), ("GEMINI_API_KEY", gmk), ("OPENROUTER_API_KEY", ork)):
                if val.strip():
                    os.environ[k] = val.strip()
            for p in wf.PROVIDERS:
                if wf.get_secret(wf.PROVIDERS[p]):
                    try:
                        ms = wf.pick_models(p, wf.list_models(p))
                        st.success(f"{p}: connected ({len(ms)} models ready, top: {ms[0] if ms else '-'})")
                    except Exception as e:
                        st.error(f"{p}: {wf.redact(e)}")


def p_cmd():
    eng = make_engine()
    rows = []
    for n, a in eng.agents.items():
        r = reports.get(n)
        rows.append({
            "": BADGE.get(r.status if r else "PENDING"), "agent": n, "stage": a.stage,
            "status": r.status if r else "PENDING", "v": r.version if r else None,
            "duration s": r.duration_s if r else None, "confidence": r.confidence if r else None,
            "warnings": len(r.warnings) if r else 0, "errors": len(r.errors) if r else 0,
        })
    df_show(rows)
    c = st.columns([3, 1])
    sel = c[0].selectbox("Inspect / Run Agent", list(eng.agents))
    if c[1].button("Run This Agent", use_container_width=True):
        run_workflow(only=[sel]); st.rerun()
    r = reports.get(sel)
    if r:
        st.write(f"**{r.title}** — {r.status} · sources: {', '.join(r.sources) or '-'}")
        for e in r.errors:
            st.error(e)
        for w in r.warnings:
            st.warning(w)
        with st.expander("Raw Agent Output"):
            st.json(json.loads(json.dumps(r.data, default=wf._jd)))


def p_bt():
    c = st.columns(4)
    sym = c[0].selectbox("Instrument", wf.TRADABLE)
    tf = c[1].selectbox("Timeframe", ["1h", "4h", "15m"])
    smode = c[2].selectbox("Strategy", ["ALL", "TREND_PULLBACK", "MOMENTUM_BREAKOUT", "MEAN_REVERSION_SWEEP"])
    if c[3].button("Run Backtest", type="primary"):
        res = wf.run_backtest(store.get(sym, tf), wf.INSTR[sym][5], cfg, strategy_mode=smode)
        st.session_state["bt"] = (sym, tf, res)
    if "bt" in st.session_state:
        sym, tf, res = st.session_state["bt"]
        st.subheader(f"{sym} {tf} ({res['strategy_mode']}) — {res['bars']} bars")
        df_show([{"set": k, **res[k]} for k in ("all", "in_sample", "out_of_sample")])
        if res["equity_R"]:
            st.line_chart(pd.Series(res["equity_R"], name="Cumulative R"))


def p_perf():
    runs = db.q("SELECT run_id,ts,summary FROM runs ORDER BY ts DESC LIMIT 100")
    rows = []
    for r in runs:
        s = json.loads(r["summary"])
        for sym, dec in s["decisions"]:
            rows.append({"ts": r["ts"], "run": r["run_id"], "symbol": sym, "decision": dec})
    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True, hide_index=True)
    closed = db.q("SELECT * FROM positions WHERE status='CLOSED'")
    if closed:
        st.subheader("Closed Paper Trades")
        df_show(closed)


def p_health():
    rows = [{"provider": k, **v} for k, v in wf.HEALTH.d.items()]
    df_show(rows)
    if st.button("Clear Data Cache"):
        store.clear(); st.success("Cache cleared")


def p_set():
    c = st.columns(2)
    cfg.symbols = c[0].multiselect("Instruments", wf.TRADABLE, cfg.symbols)
    cfg.timeframes = c[1].multiselect("Technical Timeframes", ["1mo", "1wk", "1d", "4h", "1h", "15m", "5m", "1m"], cfg.timeframes)
    c = st.columns(4)
    cfg.equity = c[0].number_input("Account Equity (USD)", value=cfg.equity, step=500.0)
    cfg.risk_per_trade_pct = c[1].number_input("Risk per trade %", value=cfg.risk_per_trade_pct, step=0.1)
    cfg.max_daily_risk_pct = c[2].number_input("Max daily risk %", value=cfg.max_daily_risk_pct, step=0.5)
    cfg.max_positions = int(c[3].number_input("Max positions", value=cfg.max_positions, step=1))
    c = st.columns(4)
    cfg.min_rr = c[0].number_input("Min Reward/Risk", value=cfg.min_rr, step=0.1)
    cfg.sl_atr_mult = c[1].number_input("Stop (ATR mult)", value=cfg.sl_atr_mult, step=0.1)
    cfg.min_sample = int(c[2].number_input("Min analogues", value=cfg.min_sample, step=5))
    cfg.refresh_seconds = int(c[3].number_input("Refresh seconds", value=cfg.refresh_seconds, step=30, min_value=60))
    cfg.live_only = st.checkbox("Strict Live-Only Mode (reject delayed/weekend setups)", cfg.live_only)
    cfg.require_news_clear = st.checkbox("Veto when economic calendar is unavailable", cfg.require_news_clear)


{
    "Executive Dashboard": p_exec, "Live Forex": p_fx, "Commodities": p_comm, "Crypto": p_crypto,
    "Institutional Flow": p_inst, "Order Flow": p_flow, "Technical Analysis": p_tech,
    "AI Trading Setups": p_setups, "Profit Protection": p_pp, "Reversal Detection": p_rev,
    "Macroeconomic Intelligence": p_macro, "Market Sentiment": p_sent, "News Intelligence": p_news,
    "Risk Management": p_risk, "Multi-LLM Consensus": p_llm, "Multi-Agent Command Center": p_cmd,
    "Backtesting": p_bt, "Performance Analytics": p_perf, "Data Provider Health": p_health,
    "Application Settings": p_set,
}[page]()
