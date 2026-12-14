import datetime as dt

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="ETF Analysis", layout="wide")

ETFS = ["URTH", "SPY", "QQQ", "SCHD", "XMAG", "IXN", "IXC", "VYMI", "IYG", "JXI"]
DEFAULTS = ["URTH", "IYG", "IXC", "IXN", "SCHD"]
TRADING_DAYS = 252

REGIMES = {
    "Post-COVID Inflation Shock (Hiking) (Mar 2022 – Jul 2023)": {
        "start": dt.date(2022, 3, 17),
        "end": dt.date(2023, 7, 26),
        "detail": "0.25% → 5.25–5.50% · 525 bps of hikes in 16 months (four 75 bps hikes in 2022).",
    },
    "2024–2025 Easing Pivot": {
        "start": dt.date(2024, 9, 18),
        "end": dt.date(2025, 12, 10),
        "detail": "5.50% → 3.50–3.75% · Six cuts (starting with 50 bps in Sep 2024) before stalling.",
    },
    "Global Momentum & Crowding Unwind (Sep 2024 – Mar 2025)": {
        "start": dt.date(2024, 9, 1),
        "end": dt.date(2025, 3, 31),
        "detail": "Sep 2024 – Mar 2025 · Crowded long AI, defense, and momentum unwinds across U.S. & EM.",
    },
}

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


def max_drawdown(returns: pd.Series) -> float:
    wealth = (1 + returns).cumprod()
    return (wealth / wealth.cummax() - 1).min()


def compute_stats(prices: pd.DataFrame, rf: float) -> pd.DataFrame:
    rets = prices.pct_change().dropna()
    n_years = (prices.index[-1] - prices.index[0]).days / 365.25

    total = prices.iloc[-1] / prices.iloc[0] - 1
    ann_ret = (1 + total) ** (1 / n_years) - 1
    ann_vol = rets.std() * np.sqrt(TRADING_DAYS)
    sharpe = (ann_ret - rf) / ann_vol
    mdd = rets.apply(max_drawdown)

    return pd.DataFrame(
        {
            "Return (period)": total,
            "Annualized Return": ann_ret,
            "Annualized Volatility": ann_vol,
            "Sharpe Ratio": sharpe,
            "Max Drawdown": mdd,
        }
    )


# ---------------- UI ----------------
st.title("ETF Analysis")

c1, c2, c3 = st.columns([1, 1, 1])
with c1:
    start = st.date_input(
        "Start date",
        value=dt.date.today() - dt.timedelta(days=365 * 2),
        max_value=dt.date.today(),
    )
with c2:
    end = st.date_input("End date", value=dt.date.today(), max_value=dt.date.today())
with c3:
    rf = st.number_input(
        "Risk-free rate (annual, %)", value=0.0, step=0.25, format="%.2f"
    ) / 100

today = dt.date.today()
preset_col, _ = st.columns([1, 3])  # ~25% width on desktop
with preset_col:
    preset = st.selectbox(
        "Preset window",
        options=["YTD", "1Y", "2Y", "5Y", "Custom"],
        index=2,
    )

if preset == "YTD":
    start = dt.date(today.year, 1, 1)
    end = today
elif preset == "1Y":
    start = today - dt.timedelta(days=365)
    end = today
elif preset == "2Y":
    start = today - dt.timedelta(days=365 * 2)
    end = today
elif preset == "5Y":
    start = today - dt.timedelta(days=365 * 5)
    end = today
else:
    c1, c2 = st.columns(2)
    with c1:
        start = st.date_input("Start date", value=today - dt.timedelta(days=365 * 2), max_value=today)
    with c2:
        end = st.date_input("End date", value=today, max_value=today)



selected = st.multiselect("ETFs", ETFS, default=DEFAULTS)

mode = st.selectbox("Date mode", options=["Lookback Preset", "Market Regime", "Custom"], index=0)

if mode == "Market Regime":
    regime_col, _ = st.columns([2, 2])
    with regime_col:
        regime = st.selectbox("Market regime", options=list(REGIMES.keys()))
    info = REGIMES[regime]
    start, end = info["start"], info["end"]
    st.caption(f"{start:%d %b %Y} → {end:%d %b %Y} · {info['detail']}")
elif mode == "Lookback Preset":
    preset_col, _ = st.columns([1, 3])
    with preset_col:
        preset = st.selectbox("Preset window", options=["YTD", "1Y", "2Y", "5Y"], index=2)
    if preset == "YTD":
        start, end = dt.date(today.year, 1, 1), today
    elif preset == "1Y":
        start, end = today - dt.timedelta(days=365), today
    elif preset == "2Y":
        start, end = today - dt.timedelta(days=365 * 2), today
    else:
        start, end = today - dt.timedelta(days=365 * 5), today
else:
    c1, c2 = st.columns(2)
    with c1:
        start = st.date_input("Start date", value=today - dt.timedelta(days=365 * 2), max_value=today)
    with c2:
        end = st.date_input("End date", value=today, max_value=today)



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

# Align on the common window so all ETFs share the same start (fair comparison)
prices = prices.dropna()
if len(prices) < 2:
    st.error("Not enough overlapping data for the selected ETFs and dates.")
    st.stop()

st.caption(
    f"Adjusted close prices · common window: "
    f"{prices.index[0]:%d %b %Y} → {prices.index[-1]:%d %b %Y} "
    f"({len(prices)} trading days)"
)

# ---------------- Cumulative returns chart ----------------
cum = prices / prices.iloc[0] - 1

fig = go.Figure()
for col in cum.columns:
    fig.add_trace(
        go.Scatter(
            x=cum.index,
            y=cum[col],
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
    xaxis=dict(showgrid=False, title=None),
    yaxis=dict(
        showgrid=True,
        gridcolor="rgba(128,128,128,0.15)",
        tickformat=".0%",
        title=None,
        zeroline=True,
        zerolinecolor="rgba(128,128,128,0.4)",
    ),
)
st.plotly_chart(fig, use_container_width=True)

# ---------------- Stats table ----------------
stats = compute_stats(prices, rf)

st.subheader("Performance summary")
st.dataframe(
    stats.style.format(
        {
            "Return (period)": "{:.1%}",
            "Annualized Return": "{:.1%}",
            "Annualized Volatility": "{:.1%}",
            "Sharpe Ratio": "{:.2f}",
            "Max Drawdown": "{:.1%}",
        }
    ),
    use_container_width=True,
)
