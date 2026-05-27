"""Streamlit dashboard: visualise Gold-layer technical indicators.

Run:
    streamlit run dashboard/app.py

The sidebar offers a "Demo mode" toggle so the dashboard works without a
populated data lake.  Disable it and point "Lake root" at your actual lake
directory to see live data.
"""

from __future__ import annotations

import datetime
from pathlib import Path

import plotly.graph_objects as go
import polars as pl
import streamlit as st

from stock_data_loader.lake.gold import read_gold

# ---------------------------------------------------------------------------
# Page config (must be first Streamlit call)
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Stock Technical Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Demo-data generator (no lake required)
# ---------------------------------------------------------------------------

_DEMO_SYMBOLS = ["AAPL", "MSFT", "TSLA"]
_DEMO_DAYS = 252


def _demo_gold() -> pl.DataFrame:
    """Synthetic Gold-layer DataFrame (seeded random walk)."""
    import random

    random.seed(42)
    base_date = datetime.date(2024, 1, 2)
    base_prices = {"AAPL": 185.0, "MSFT": 375.0, "TSLA": 250.0}

    parts: list[pl.DataFrame] = []
    for sym in _DEMO_SYMBOLS:
        price = base_prices[sym]
        rows = []
        for i in range(_DEMO_DAYS):
            price *= 1 + random.gauss(0.0003, 0.016)
            rows.append(
                {
                    "date": base_date + datetime.timedelta(days=i),
                    "symbol": sym,
                    "open": round(price * 0.993, 2),
                    "high": round(price * 1.010, 2),
                    "low": round(price * 0.988, 2),
                    "close": round(price, 2),
                    "volume": int(abs(random.gauss(5e7, 8e6))),
                }
            )
        df = pl.DataFrame(rows)

        # Returns
        df = df.with_columns(
            (pl.col("close") / pl.col("close").shift(1) - 1.0).alias("return_1d"),
            (pl.col("close") / pl.col("close").shift(5) - 1.0).alias("return_5d"),
            (pl.col("close") / pl.col("close").shift(20) - 1.0).alias("return_20d"),
        )
        # Moving averages
        df = df.with_columns(
            pl.col("close").rolling_mean(window_size=5, min_samples=1).alias("ma_5"),
            pl.col("close").rolling_mean(window_size=20, min_samples=1).alias("ma_20"),
            pl.col("close").rolling_mean(window_size=60, min_samples=1).alias("ma_60"),
        )
        # Volatility
        df = df.with_columns(
            (
                pl.col("return_1d").rolling_std(window_size=20, min_samples=2) * (252.0**0.5)
            ).alias("vol_20d"),
        )
        # RSI-14
        delta = df["close"].diff()
        gain = delta.clip(lower_bound=0.0)
        loss = (-delta).clip(lower_bound=0.0)
        avg_gain = gain.rolling_mean(window_size=14, min_samples=14)
        avg_loss = loss.rolling_mean(window_size=14, min_samples=14)
        rs = avg_gain / avg_loss
        df = df.with_columns((100.0 - 100.0 / (1.0 + rs)).alias("rsi_14"))
        # MACD (12, 26, 9)
        ema12 = df["close"].ewm_mean(span=12, adjust=False)
        ema26 = df["close"].ewm_mean(span=26, adjust=False)
        macd = ema12 - ema26
        signal = macd.ewm_mean(span=9, adjust=False)
        df = df.with_columns(macd.alias("macd"), signal.alias("macd_signal"))

        parts.append(df)

    return pl.concat(parts, how="diagonal_relaxed")


# ---------------------------------------------------------------------------
# Data loading (cached)
# ---------------------------------------------------------------------------


@st.cache_data(ttl=300)
def load_demo() -> pl.DataFrame:
    return _demo_gold()


@st.cache_data(ttl=300)
def load_lake(lake_root: str) -> pl.DataFrame:
    return read_gold(lake_root=lake_root)


# ---------------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------------

_MA_STYLE: list[tuple[str, str, str]] = [
    ("ma_5", "#ff7f0e", "dot"),
    ("ma_20", "#2ca02c", "dash"),
    ("ma_60", "#d62728", "longdash"),
]


def _price_chart(sym_df: pl.DataFrame, symbol: str) -> go.Figure:
    dates = sym_df["date"].to_list()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=sym_df["close"].to_list(),
            name="Close",
            line=dict(color="#1f77b4", width=2),
        )
    )
    for col, color, dash in _MA_STYLE:
        if col in sym_df.columns:
            label = col.upper().replace("_", "")  # "MA5" etc.
            fig.add_trace(
                go.Scatter(
                    x=dates,
                    y=sym_df[col].to_list(),
                    name=label,
                    line=dict(color=color, dash=dash, width=1.4),
                )
            )
    fig.update_layout(
        title=f"{symbol} — Price & Moving Averages",
        yaxis_title="Price (USD)",
        height=420,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=0, r=0, t=50, b=0),
        hovermode="x unified",
    )
    return fig


def _rsi_chart(sym_df: pl.DataFrame) -> go.Figure:
    dates = sym_df["date"].to_list()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=sym_df["rsi_14"].to_list(),
            name="RSI-14",
            line=dict(color="#9467bd", width=1.6),
            fill="tozeroy",
            fillcolor="rgba(148,103,189,0.08)",
        )
    )
    fig.add_hrect(y0=70, y1=100, fillcolor="rgba(255,0,0,0.05)", line_width=0)
    fig.add_hrect(y0=0, y1=30, fillcolor="rgba(0,200,0,0.05)", line_width=0)
    fig.add_hline(y=70, line_dash="dash", line_color="red", line_width=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", line_width=1)
    fig.add_hline(y=50, line_dash="dot", line_color="#aaa", line_width=1)
    fig.update_layout(
        title="RSI-14",
        yaxis=dict(range=[0, 100], title="RSI"),
        height=270,
        margin=dict(l=0, r=0, t=40, b=0),
        hovermode="x unified",
    )
    return fig


def _macd_chart(sym_df: pl.DataFrame) -> go.Figure:
    dates = sym_df["date"].to_list()
    macd_vals = sym_df["macd"].to_list()
    signal_vals = sym_df["macd_signal"].to_list()
    hist = [
        m - s if m is not None and s is not None else None
        for m, s in zip(macd_vals, signal_vals)
    ]
    bar_colors = ["#2ca02c" if h is not None and h >= 0 else "#d62728" for h in hist]

    fig = go.Figure()
    fig.add_trace(go.Bar(x=dates, y=hist, name="Histogram", marker_color=bar_colors))
    fig.add_trace(
        go.Scatter(
            x=dates, y=macd_vals, name="MACD", line=dict(color="#e377c2", width=1.6)
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dates,
            y=signal_vals,
            name="Signal",
            line=dict(color="#7f7f7f", dash="dash", width=1.4),
        )
    )
    fig.update_layout(
        title="MACD (12, 26, 9)",
        height=270,
        margin=dict(l=0, r=0, t=40, b=0),
        hovermode="x unified",
    )
    return fig


def _returns_chart(df: pl.DataFrame, symbols: list[str]) -> go.Figure:
    """Normalised cumulative return from start of selected period."""
    fig = go.Figure()
    for sym in symbols:
        sym_df = df.filter(pl.col("symbol") == sym).sort("date")
        if sym_df.is_empty():
            continue
        base = sym_df["close"][0]
        cum_ret = [(c / base - 1.0) * 100 for c in sym_df["close"].to_list()]
        fig.add_trace(
            go.Scatter(x=sym_df["date"].to_list(), y=cum_ret, name=sym, mode="lines")
        )
    fig.add_hline(y=0, line_dash="dash", line_color="#aaa", line_width=1)
    fig.update_layout(
        title="Cumulative Return from Period Start (%)",
        yaxis_title="Return (%)",
        height=320,
        margin=dict(l=0, r=0, t=50, b=0),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


# ---------------------------------------------------------------------------
# Main app
# ---------------------------------------------------------------------------


def _safe_fmt(val: float | None, fmt: str, suffix: str = "") -> str:
    return f"{val:{fmt}}{suffix}" if val is not None else "—"


def main() -> None:
    st.title("📈 Stock Technical Dashboard")

    # ── Sidebar ──────────────────────────────────────────────────────────────
    with st.sidebar:
        st.header("⚙️ Settings")
        demo_mode = st.checkbox("Demo mode (synthetic data)", value=True)
        lake_root = st.text_input(
            "Lake root directory", value="./lake", disabled=demo_mode
        )
        st.divider()

        # Load data early so we can populate selectors
        try:
            df: pl.DataFrame = load_demo() if demo_mode else load_lake(lake_root)
        except FileNotFoundError:
            st.error(
                f"No Gold layer found at `{lake_root}`.  \n"
                "Run the pipeline first or enable **Demo mode**."
            )
            st.stop()
            return  # unreachable but satisfies type checker

        all_symbols = sorted(df["symbol"].unique().to_list())
        selected = st.multiselect("Symbols", all_symbols, default=all_symbols[:3])

        min_d: datetime.date = df["date"].min()  # type: ignore[assignment]
        max_d: datetime.date = df["date"].max()  # type: ignore[assignment]
        date_range = st.date_input(
            "Date range",
            value=(min_d, max_d),
            min_value=min_d,
            max_value=max_d,
        )

        if demo_mode:
            st.info(
                "Demo mode is on — data is **synthetic**.  \n"
                "Uncheck to load from your real lake.",
                icon="ℹ️",
            )

    if not selected:
        st.info("Select at least one symbol in the sidebar.")
        st.stop()

    # Parse date range (Streamlit may return a tuple or a single date)
    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        start_d, end_d = date_range[0], date_range[1]
    else:
        start_d, end_d = min_d, max_d

    filtered = (
        df.filter(
            pl.col("symbol").is_in(selected)
            & (pl.col("date") >= start_d)
            & (pl.col("date") <= end_d)
        ).sort(["symbol", "date"])
    )

    if filtered.is_empty():
        st.warning("No data for selected symbols / date range.")
        st.stop()

    # ── Overview: cumulative returns ─────────────────────────────────────────
    st.plotly_chart(_returns_chart(filtered, selected), width="stretch")

    st.divider()

    # ── Per-symbol tabs ──────────────────────────────────────────────────────
    tabs = st.tabs(selected)
    for tab, symbol in zip(tabs, selected):
        with tab:
            sym_df = filtered.filter(pl.col("symbol") == symbol)
            if sym_df.is_empty():
                st.warning(f"No data for {symbol} in the selected range.")
                continue

            latest = sym_df.tail(1)

            price = latest["close"][0]
            ret1d = latest["return_1d"][0]
            ret5d = latest["return_5d"][0]
            vol = latest["vol_20d"][0]
            rsi_val = latest["rsi_14"][0]

            # Metric cards
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Last Close", f"${price:.2f}")
            c2.metric(
                "1-Day Return",
                _safe_fmt(ret1d, ".2%"),
                delta=f"{ret1d:.2%}" if ret1d is not None else None,
            )
            c3.metric("5-Day Return", _safe_fmt(ret5d, ".2%"))
            c4.metric("Annualised Vol", _safe_fmt(vol, ".1%"))

            rsi_label = _safe_fmt(rsi_val, ".1f")
            if rsi_val is not None:
                if rsi_val > 70:
                    rsi_label += " ⚠️"
                elif rsi_val < 30:
                    rsi_label += " 🟢"
            c5.metric("RSI-14", rsi_label)

            st.divider()

            # Price + MA chart (full width)
            st.plotly_chart(_price_chart(sym_df, symbol), width="stretch")

            # RSI | MACD side by side
            col_left, col_right = st.columns(2)
            with col_left:
                st.plotly_chart(_rsi_chart(sym_df), width="stretch")
            with col_right:
                st.plotly_chart(_macd_chart(sym_df), width="stretch")

            # Raw data table
            with st.expander("📋 Raw data table"):
                display_cols = [
                    c
                    for c in [
                        "date",
                        "close",
                        "ma_5",
                        "ma_20",
                        "ma_60",
                        "return_1d",
                        "return_5d",
                        "vol_20d",
                        "rsi_14",
                        "macd",
                        "macd_signal",
                    ]
                    if c in sym_df.columns
                ]
                st.dataframe(
                    sym_df.select(display_cols).to_pandas(),
                    width="stretch",
                    height=320,
                )


main()
