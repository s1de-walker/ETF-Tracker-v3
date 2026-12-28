import datetime as dt

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="ETF Analysis", layout="wide")

ETFS = ["URTH", "SPY", "QQQ", "SCHD", "XMAG", "IXN", "IXC", "VYMI", "IYG", "JXI", "EQWL", "IXJ", "QQQE", "BOTZ", "UFOX", "FGDL"]
DEFAULTS = ["URTH", "EQWL", "IYG", "IXC", "IXUS", "SCHD"]
TRADING_DAYS = 252

# date(yyyy, mm, dd)
REGIMES = {
    "FED: Post-COVID Inflation Shock (Hiking) (Mar 2022 – Jul 2023)": {
        "start": dt.date(2022, 3, 17),
        "end": dt.date(2023, 7, 26),
        "detail": "0.25% → 5.25–5.50% · 525 bps of hikes in 16 months (four 75 bps hikes in 2022).",
    },
    "FED: 2024–2025 Easing Pivot": {
        "start": dt.date(2024, 9, 18),
        "end": dt.date(2025, 12, 10),
        "detail": "5.50% → 3.50–3.75% · Six cuts (starting with 50 bps in Sep 2024) before stalling.",
    },
    "Global Momentum & Crowding Unwind (Sep 2024 – Mar 2025)": {
        "start": dt.date(2024, 9, 1),
        "end": dt.date(2025, 3, 31),
        "detail": "Sep 2024 – Mar 2025 · Crowded long AI, defense, and momentum unwinds across U.S. & EM.",
    },
    "Volmageddon & Q4 QT Sell-Off (Jan 2018 - Dec 2018)": {
        "start": dt.date(2018, 1, 1),
        "end": dt.date(2018, 12, 31),
        "detail": "Feb 2018 inverse-VIX ETN blowup, U.S.–China tariff escalation, and Fed balance sheet runoff.",
    },
    "Russia–Ukraine War - Initial Invasion Shock & Relief Rally (Feb 2022 - Mar 2022)": {
        "start": dt.date(2022, 2, 1),
        "end": dt.date(2022, 3, 31),
        "detail": "Russia–Ukraine War shocks and relief",
    },
    "2026 U.S.–Israel–Iran War & Strait of Hormuz Crisis (Feb 2026 - Oct 2026)": {
        "start": dt.date(2026, 2, 1),
        "end": dt.date(2026, 10, 31),
        "detail": "Initial Strikes & Strait Closure Shock, Ceasefire Collapse, Second Oil Peak & Fed Re-Tightening.",
    },
    "COVID Emergency Cuts & Unlimited QE (Mar 2020 - Apr 2020)": {
        "start": dt.date(2020, 3, 1),
        "end": dt.date(2020, 4, 30),
        "detail": "150 bps cut in two weeks, corporate bond buying, and massive balance sheet expansion.",
    },
    "Yen Carry Trade Unwind (Jul 2024 - Aug 2024)": {
        "start": dt.date(2024, 7, 1),
        "end": dt.date(2024, 8, 30),
        "detail": "Surprise Bank of Japan rate hike forced rapid liquidation of yen-funded global risk positions.",
    },
}

ETF_GROUPS = {
    "Custom": [],
    "Sector": ["IYG", "XLK", "IXN", "IXC", "XLV", "XLP", "XLI", "XLB", "XME", "JXI", "IXJ"],
    "Factor": ["MTUM", "QUAL", "VLUE", "VUG", "USMV", "SCHD", "VYMI", "RSP"],
    "Thematics": ["UFOX", "QTUM", "CIBR", "BOTZ", "REMX"],
    "Global Financial Markets": [
        "URTH", "IXUS", "EQWL", "VGK", "EWJ", "EEM", "FXI", "INDA", "GLD", "TLT", "LQD", "USO", "DBC", "ETHB"
    ],
    "Indian Sectors": [
        "BANKBEES.NS", "PVTBANIETF.NS", "TECH.NS", "HEALTHIETF.NS", "OILIETF.NS",
        "CONSUMBEES.NS", "INFRA.NS", "AUTOBEES.NS", "METALIETF.NS", "MOREALTY.NS", "GROWPOWER.NS"
    ],
    "Indian Factors": [
        "MOMOMENTUM.NS", "NIFTYQLITY.NS", "VAL30IETF.NS", "LOWVOLIETF.NS", "DIVOPPBEES.NS", "EQUAL50ADD.NS"
    ],
}

ALL_ETFS = sorted({t for tickers in ETF_GROUPS.values() for t in tickers})

@st.cache_data(show_spinner="Downloading prices...", ttl=3600)
def load_prices(tickers: tuple, start: dt.date, end: dt.date) -> pd.DataFrame:
    # auto_adjust=True -> "Close" is the split/dividend adjusted close
    data = yf.download(
        list(tickers),
        start=start,
        end=end + dt.timedelta(days=1),  # yfinance end date is exclusive
        auto_adjust=True,
        progress=False,
    )
    close = data["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])
    return close.sort_index()

def load_52w_extrema(tickers: tuple, as_of: dt.date) -> pd.DataFrame:
    lookback_start = as_of - dt.timedelta(days=370)
    data = yf.download(
        list(tickers),
        start=lookback_start,
        end=as_of + dt.timedelta(days=1),
        auto_adjust=True,
        progress=False,
    )
    close = data["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])
    close = close.sort_index()

    out = {}
    for t in tickers:
        if t not in close.columns:
            continue
        s = close[t].dropna().tail(TRADING_DAYS)
        if s.empty:
            continue
        last_px = s.iloc[-1]
        hi_52w = s.max()
        lo_52w = s.min()
        out[t] = {
            "52W High": hi_52w,
            "% From 52W High": last_px / hi_52w - 1,
            "52W Low": lo_52w,
            "% Above 52W Low": last_px / lo_52w - 1,
        }
    return pd.DataFrame.from_dict(out, orient="index")

def max_drawdown(returns: pd.Series) -> float:
    wealth = (1 + returns).cumprod()
    return (wealth / wealth.cummax() - 1).min()


# ---------------- UI ----------------
st.title("ETF Analysis")

today = dt.date.today()
st.session_state.setdefault("custom_start", today - dt.timedelta(days=365 * 2))
st.session_state.setdefault("custom_end", today)



mode_col, _ = st.columns([1, 3])


with mode_col:
    mode = st.selectbox(
        "Date mode",
        options=["Lookback Preset", "Market Regime", "Custom"],
        index=0,
        key="date_mode",
    )

sorted_regime_keys = sorted(REGIMES.keys(), key=lambda k: REGIMES[k]["start"])

if mode == "Market Regime":
    regime_col, _ = st.columns([2, 2])
    with regime_col:
        regime = st.selectbox(
            "Market regime",
            options=sorted_regime_keys,
            key="regime_select",
        )
    info = REGIMES[regime]
    start, end = info["start"], info["end"]
    st.caption(f"{start:%d %b %Y} → {end:%d %b %Y} · {info['detail']}")
    
elif mode == "Lookback Preset":
    preset_col, _ = st.columns([1, 3])
    with preset_col:
        preset = st.selectbox(
            "Preset window",
            options=["YTD", "1Y", "2Y", "5Y"],
            index=2,
            key="preset_select",
        )
    if preset == "YTD":
        start, end = dt.date(today.year, 1, 1), today
    elif preset == "1Y":
        start, end = today - dt.timedelta(days=365), today
    elif preset == "2Y":
        start, end = today - dt.timedelta(days=365 * 2), today
    else:
        start, end = today - dt.timedelta(days=365 * 5), today
else:
    c1, c2, _ = st.columns([1, 1, 2])
    with c1:
        start = st.date_input(
            "Start date",
            max_value=today,
            key="custom_start",
        )
    with c2:
        end = st.date_input(
            "End date",
            max_value=today,
            key="custom_end",
        )

rf_col, _ = st.columns([1, 3])

with rf_col:
    rf = (
        st.number_input(
            "Risk-free rate (annual, %)",
            value=0.0,
            step=0.25,
            format="%.2f",
            key="rf_pct",
        )
        / 100
    )


st.session_state.setdefault("selected_etfs", DEFAULTS)


def apply_etf_group():
    group = st.session_state["etf_group_select"]
    if group != "Custom":
        st.session_state["selected_etfs"] = ETF_GROUPS[group]


def mark_etfs_custom():
    st.session_state["etf_group_select"] = "Custom"


group_col, _ = st.columns([1.5, 2.5])
with group_col:
    st.selectbox(
        "ETF basket",
        options=list(ETF_GROUPS.keys()),
        index=0,
        key="etf_group_select",
        on_change=apply_etf_group,
    )

selected = st.multiselect(
    "ETFs",
    options=ALL_ETFS,
    key="selected_etfs",
    on_change=mark_etfs_custom,
)


if start >= end:
    st.error("Start date must be before end date.")
    st.stop()
if not selected:
    st.info("Select at least one ETF.")
    st.stop()

prices = load_prices(tuple(selected), start, end)
missing = [t for t in selected if t not in prices.columns or prices[t].dropna().empty]
if missing:
    st.warning(f"No data for: {', '.join(missing)} in this period.")
    prices = prices.drop(columns=missing, errors="ignore")

# Keep each ETF's full available history inside [start, end]
prices = prices.dropna(how="all")
if len(prices) < 2:
    st.error("Not enough price data for the selected ETFs and dates.")
    st.stop()

st.caption(
    f"Adjusted close prices · requested window: "
    f"{prices.index[0]:%d %b %Y} → {prices.index[-1]:%d %b %Y} "
    f"(each ETF starts from its first available date in this range)"
)


def compute_stats_per_etf(prices_df: pd.DataFrame, rf: float) -> pd.DataFrame:
    rows = {}
    for col in prices_df.columns:
        s = prices_df[col].dropna()
        if len(s) < 2:
            continue
        rets = s.pct_change().dropna()
        n_years = (s.index[-1] - s.index[0]).days / 365.25
        total = s.iloc[-1] / s.iloc[0] - 1
        ann_ret = (1 + total) ** (1 / n_years) - 1 if n_years > 0 else np.nan
        ann_vol = rets.std() * np.sqrt(TRADING_DAYS)
        sharpe = (ann_ret - rf) / ann_vol if ann_vol > 0 else np.nan
        mdd = max_drawdown(rets) if not rets.empty else np.nan

        rows[col] = {
            "Start Date": s.index[0].date(),
            "Return (period)": total,
            "Annualized Return": ann_ret,
            "Annualized Volatility": ann_vol,
            "Sharpe Ratio": sharpe,
            "Max Drawdown": mdd,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


# ---------------- Cumulative returns chart ----------------
fig = go.Figure()
for col in prices.columns:
    s = prices[col].dropna()
    if s.empty:
        continue
    cum_s = s / s.iloc[0] - 1
    fig.add_trace(
        go.Scatter(
            x=cum_s.index,
            y=cum_s,
            mode="lines",
            name=col,
            line=dict(width=1.8),
            hovertemplate="%{y:.1%}",
        )
    )

fig.update_layout(
    template="simple_white",
    height=420,
    margin=dict(l=0, r=0, t=10, b=0),
    hovermode="x unified",
    legend=dict(orientation="h", y=1.08, x=0),
    xaxis=dict(showgrid=False, title=None, range=[start, end]),
    yaxis=dict(
        showgrid=True,
        gridcolor="rgba(128,128,128,0.15)",
        tickformat=".0%",
        title=None,
        zeroline=True,
        zerolinecolor="rgba(128,128,128,0.4)",
    ),
)
st.plotly_chart(fig, width="stretch")

# ---------------- Stats table ----------------
stats = compute_stats_per_etf(prices, rf)

extrema_52w = load_52w_extrema(tuple(stats.index), end)
stats = stats.join(extrema_52w)

st.subheader("Performance summary")
st.dataframe(
    stats.style.format(
        {
            "Return (period)": "{:.0%}",
            "Annualized Return": "{:.0%}",
            "Annualized Volatility": "{:.0%}",
            "Sharpe Ratio": "{:.1f}",
            "Max Drawdown": "{:.0%}",
            "52W High": "{:.0f}",
            "% From 52W High": "{:.0%}",
            "52W Low": "{:.0f}",
            "% Above 52W Low": "{:.0%}",
        }
    ),
    width="stretch",
)

