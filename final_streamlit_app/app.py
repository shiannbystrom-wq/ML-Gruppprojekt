"""Ethereum Accumulation Zones – Version 1.

Overview uses the full-history fit for VISUALIZATION ONLY.
Backtesting uses saved walk-forward results. Model Evaluation uses frozen
out-of-sample predictions for 2025-01-01 through 2026-10-31.
Future Projection reads a frozen 12-month continuation of the already-fitted
full-history model. No model fitting is performed when the app starts.
"""

from pathlib import Path
import math

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import streamlit as st

# Read the existing shared data (no duplicate file in the app folder).
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "processed" / "crypto_dataset.csv"
BANDS_PATH = Path(__file__).resolve().parent / "regression_bands.csv"

st.set_page_config(page_title="Ethereum Accumulation Zones", layout="wide")


def add_moving_averages(chart_data: pd.DataFrame) -> pd.DataFrame:
    """Calculate trend indicators from the FULL price history before filtering.

    For weekly measures, only completed Sunday-ending weeks are included.
    Weekly values are forward-filled to subsequent daily observations, so a
    Monday never uses information from the following Sunday.
    """
    daily = chart_data.sort_values("Date").set_index("Date").copy()

    # 200 calendar-day simple moving average of available daily ETH prices.
    daily["SMA_200D"] = daily["ETH_Price"].rolling(
        window=200, min_periods=200
    ).mean()

    # Crypto trades seven days a week: define weekly data ending on Sunday.
    # Use the last observed daily ETH price of each completed week.
    weekly_price = daily["ETH_Price"].resample("W-SUN").last()
    weekly_price = weekly_price.loc[weekly_price.index <= daily.index.max()]

    # The Bull Market Support Band uses TWO weekly indicators:
    # 20-week simple moving average and 21-week exponential moving average.
    weekly = pd.DataFrame(index=weekly_price.index)
    weekly["SMA_20W"] = weekly_price.rolling(
        window=20, min_periods=20
    ).mean()
    weekly["EMA_21W"] = weekly_price.ewm(
        span=21, adjust=False, min_periods=21
    ).mean()

    # Display the LAST completed week's readings until the next week ends.
    # Never interpolate from a future weekly value into an earlier date.
    daily[["SMA_20W", "EMA_21W"]] = weekly[
        ["SMA_20W", "EMA_21W"]
    ].reindex(daily.index, method="ffill")

    # A simple, explicitly defined BULLISH / BEARISH trend-regime proxy.
    # Using the past 30 daily closes on the same side of the 200-day SMA
    # reduces rapid changes from individual daily crossovers.
    # A regime changes on its CONFIRMATION date: no future prices are used.
    # This is a technical indicator, NOT a definitive historical bull/bear label.
    above = daily["ETH_Price"] > daily["SMA_200D"]
    below = daily["ETH_Price"] < daily["SMA_200D"]
    bullish_confirmed = above.rolling(30, min_periods=30).sum().eq(30)
    bearish_confirmed = below.rolling(30, min_periods=30).sum().eq(30)

    current_regime = "Unclassified"
    regimes = []
    for bull, bear in zip(bullish_confirmed, bearish_confirmed):
        if bull:
            current_regime = "Bullish"
        elif bear:
            current_regime = "Bearish"
        regimes.append(current_regime)
    daily["Market_Regime"] = regimes

    return daily.reset_index()


def load_chart_data(data_path: Path, bands_path: Path) -> pd.DataFrame:
    """Load source data and calculate indicators on each rerun.

    This small dataset is cheap to process. Avoid caching during development:
    when helper functions change, Streamlit may otherwise reuse a previous
    cached DataFrame that lacks newly calculated columns (e.g. Market_Regime).
    """
    price = pd.read_csv(data_path, parse_dates=["Date"])
    bands = pd.read_csv(bands_path, parse_dates=["Date"])

    # Verify that the input matches our fixed notebook dataset.
    if not {"Date", "ETH_Price", "BTC_Price"}.issubset(price.columns):
        raise ValueError("Price CSV is missing required columns.")
    if not {"Date", "Q1", "Q10", "Q25"}.issubset(bands.columns):
        raise ValueError("Regression bands CSV is missing required columns.")

    for label, frame in [("Price", price), ("Bands", bands)]:
        if frame["Date"].isna().any() or frame["Date"].duplicated().any():
            raise ValueError(f"{label} CSV contains invalid or duplicated dates.")

    price = price.sort_values("Date").reset_index(drop=True)
    bands = bands.sort_values("Date").reset_index(drop=True)

    # The locked fit and prices must describe exactly the same dates.
    if len(price) != len(bands) or not price["Date"].equals(bands["Date"]):
        raise ValueError(
            "Date ranges differ. Do not mix regression bands with a different dataset."
        )

    chart_data = price.merge(bands, on="Date", validate="one_to_one")
    numerical = ["ETH_Price", "BTC_Price", "Q1", "Q10", "Q25"]
    if chart_data[numerical].isna().any().any():
        raise ValueError("Missing price or quantile values.")
    if (chart_data[numerical] <= 0).any().any():
        raise ValueError("Price and model quantiles must be positive.")
    if not (
        (chart_data["Q1"] <= chart_data["Q10"])
        & (chart_data["Q10"] <= chart_data["Q25"])
    ).all():
        raise ValueError("Regression quantile bands must not cross.")

    chart_data = add_moving_averages(chart_data)
    # Fail early with a clear message if indicator construction ever changes.
    required_indicators = {"SMA_20W", "EMA_21W", "SMA_200D", "Market_Regime"}
    missing = required_indicators.difference(chart_data.columns)
    if missing:
        raise ValueError(f"Indicator calculation is missing columns: {sorted(missing)}")
    return chart_data


try:
    data = load_chart_data(DATA_PATH, BANDS_PATH)
except (FileNotFoundError, ValueError) as error:
    st.error(f"Kunde inte läsa data eller modellband: {error}")
    st.stop()

# Header and snapshot metadata: this is not a live price feed.
st.title("Ethereum Accumulation Zones")
st.caption("Coin Metrics · Fast historiskt dataset · Ingen liveuppdatering")
st.markdown(
    f"**Data:** {data['Date'].min():%Y-%m-%d} till "
    f"{data['Date'].max():%Y-%m-%d} · "
    f"**Senaste ETH-pris i datasetet:** ${data['ETH_Price'].iloc[-1]:,.2f}"
)

# Interactive sidebar: only one toggle controls the entire regression band.
st.sidebar.header("Chart Controls")
timeframe = st.sidebar.radio("Timeframe", ["All", "5Y", "3Y", "1Y"], horizontal=True)
show_band = st.sidebar.toggle("Ethereum Regression Band", value=True)

# Each trend indicator can be shown or hidden independently.
st.sidebar.markdown("**Moving Averages**")
show_sma20 = st.sidebar.toggle("20-week SMA", value=False)
show_ema21 = st.sidebar.toggle("21-week EMA", value=False)
show_sma200 = st.sidebar.toggle("200-day SMA", value=False)
st.sidebar.caption("20W SMA + 21W EMA = Bull Market Support Band")

# Optional: shade a reproducible TECHNICAL market regime, not handpicked cycles.
st.sidebar.markdown("**Market Regimes**")
show_regimes = st.sidebar.toggle("Bull / Bear market shading", value=False)
if show_regimes:
    st.sidebar.caption(
        "Definition: 30 consecutive daily ETH closes above the 200-day SMA "
        "= bullish; 30 below = bearish. Changes take effect on confirmation "
        "day. This is a rule-based trend classification, not an official "
        "historical bull/bear market chronology."
    )

log_scale = st.sidebar.toggle("Log price scale", value=True)

# Measure Tool uses Streamlit's native Plotly point selection. No extra package.
measure_mode = st.sidebar.toggle("Measure Tool (% change)", value=False)

# Keep clicks and their results between Streamlit reruns.
if "measure_points" not in st.session_state:
    st.session_state.measure_points = []
if "measure_last_signature" not in st.session_state:
    st.session_state.measure_last_signature = ()
if "measure_chart_generation" not in st.session_state:
    st.session_state.measure_chart_generation = 0
if "measure_timeframe" not in st.session_state:
    st.session_state.measure_timeframe = timeframe
if st.session_state.measure_timeframe != timeframe:
    # Selected point indexes change when the visible time window changes.
    st.session_state.measure_points = []
    st.session_state.measure_last_signature = ()
    st.session_state.measure_chart_generation += 1
    st.session_state.measure_timeframe = timeframe

if measure_mode:
    st.sidebar.caption(
        "Click directly on the ETH price line to select A, then B. "
        "Clicks in empty space or on other indicators are ignored."
    )
    if st.sidebar.button("Clear measurement", use_container_width=True):
        st.session_state.measure_points = []
        st.session_state.measure_last_signature = ()
        # A new key also resets the browser's saved point selection.
        st.session_state.measure_chart_generation += 1

visible = data
if timeframe != "All":
    years = int(timeframe[:-1])
    cutoff = data["Date"].max() - pd.DateOffset(years=years)
    visible = data.loc[data["Date"] >= cutoff]

# A historical measurement only makes sense while its dates are visible.
# Changing the timeframe clears measurements outside the selected window.
visible_dates = set(visible["Date"].dt.strftime("%Y-%m-%d"))
if any(point["date"] not in visible_dates for point in st.session_state.measure_points):
    st.session_state.measure_points = []
    st.session_state.measure_last_signature = ()
    st.session_state.measure_chart_generation += 1

# Keep the existing chart/Measure Tool intact in the first tab.
# Person 3 can present the *saved* notebook backtests in the second tab.
overview_tab, backtesting_tab, model_eval_tab, future_tab = st.tabs(
    ["Price & Indicators", "Backtesting", "Model Evaluation", "Future Projections"]
)

with overview_tab:
    st.subheader("Ethereum Price and Regression Band")
    if measure_mode:
        st.caption(
            "Measure Tool: click the ETH price line for A, then B. "
            "Clicks away from the price line do nothing. Zoom in for more precision."
        )
    if show_regimes:
        st.caption(
            "Background: green = bullish trend regime, red = bearish trend regime. "
            "The first period is unclassified until sufficient history exists. "
            "Rule: 30 consecutive daily closes above/below the 200-day SMA. "
            "These are indicator-defined regimes, not independently verified "
            "historical market cycles."
        )
    fig = go.Figure()

    if show_regimes:
        # Merge consecutive days of the same state into a SINGLE rectangle.
        # Date-only shapes use paper-height coordinates (y0=0..y1=1) and therefore
        # never affect the log/linear price-axis limits or the Measure Tool.
        changes = visible["Market_Regime"].ne(visible["Market_Regime"].shift())
        for _, segment in visible.groupby(changes.cumsum(), sort=False):
            regime = segment["Market_Regime"].iloc[0]
            if regime not in {"Bullish", "Bearish"}:
                continue
            color = (
                "rgba(34, 197, 94, 0.065)" if regime == "Bullish"
                else "rgba(244, 63, 94, 0.075)"
            )
            fig.add_vrect(
                x0=segment["Date"].iloc[0],
                x1=segment["Date"].iloc[-1] + pd.Timedelta(days=1),
                fillcolor=color,
                line_width=0,
                layer="below",
            )

    if show_band:
        # Bottom boundary first, then upper boundary with fill between them.
        fig.add_trace(
            go.Scatter(
                x=visible["Date"], y=visible["Q1"], mode="lines", name="Q1",
                line=dict(color="#22C55E", width=1.6),
                hovertemplate="%{x|%Y-%m-%d}<br>Q1: $%{y:,.2f}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=visible["Date"], y=visible["Q25"], mode="lines", name="Q25",
                line=dict(color="#16A34A", width=1.6),
                fill="tonexty", fillcolor="rgba(34, 197, 94, 0.20)",
                hovertemplate="%{x|%Y-%m-%d}<br>Q25: $%{y:,.2f}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=visible["Date"], y=visible["Q10"], mode="lines", name="Q10",
                line=dict(color="#86EFAC", width=1.5, dash="dot"),
                hovertemplate="%{x|%Y-%m-%d}<br>Q10: $%{y:,.2f}<extra></extra>",
            )
        )

    # Trend indicators are drawn on top of the shaded band and below ETH price.
    # Calculations use the full dataset; filtering is for DISPLAY only.
    trend_lines = [
        (show_sma20, "SMA_20W", "20-week SMA", "#F59E0B"),
        (show_ema21, "EMA_21W", "21-week EMA", "#38BDF8"),
        (show_sma200, "SMA_200D", "200-day SMA", "#C084FC"),
    ]
    for enabled, column, label, color in trend_lines:
        if enabled:
            fig.add_trace(
                go.Scatter(
                    x=visible["Date"],
                    y=visible[column],
                    mode="lines",
                    name=label,
                    line=dict(color=color, width=1.9),
                    connectgaps=False,
                    hovertemplate=(
                        "%{x|%Y-%m-%d}<br>" + label + ": $%{y:,.2f}"
                        "<extra></extra>"
                    ),
                )
            )

    # Place ETH line last so it stays clearly visible on top of the green zone.
    # Record its curve index so we ignore accidental clicks on other indicators.
    if show_band:
        customdata = visible[["Q1", "Q10", "Q25"]].to_numpy()
        eth_hover = (
            "%{x|%Y-%m-%d}<br>ETH: $%{y:,.2f}"
            "<br>Q1: $%{customdata[0]:,.2f}"
            "<br>Q10: $%{customdata[1]:,.2f}"
            "<br>Q25: $%{customdata[2]:,.2f}<extra></extra>"
        )
    else:
        customdata = None
        eth_hover = "%{x|%Y-%m-%d}<br>ETH: $%{y:,.2f}<extra></extra>"

    eth_curve_number = len(fig.data)
    fig.add_trace(
        go.Scatter(
            x=visible["Date"],
            y=visible["ETH_Price"],
            # Subtle 4px markers enable *ETH-only* native point selection.
            # Smaller targets reduce accidental hits when the chart is zoomed out.
            mode="lines+markers" if measure_mode else "lines",
            marker=dict(size=4, color="rgba(210,220,230,0.015)"),
            name="ETH Price",
            line=dict(color="#CED4DC", width=1.8),
            customdata=customdata,
            hovertemplate=eth_hover,
        )
    )

    # Measurement overlay – draw ONLY using Plotly data traces and a date-only
    # rectangle. On a logarithmic y-axis, raw dollar values in add_annotation() or
    # add_shape() can be interpreted as LOG10 coordinates and ruin auto-ranging.
    # Scatter x/y arrays always use the actual ETH USD values on both axis scales.
    points = st.session_state.measure_points
    if measure_mode and points:
        if len(points) == 2:
            start, end = points
            change_pct = (end["price"] / start["price"] - 1.0) * 100.0
            direction_color = "#4ADE80" if change_pct >= 0 else "#FB7185"

            # Shade the *time interval* between A and B, regardless of their order.
            # add_vrect is paper-height only and does not affect price-axis limits.
            first_date, last_date = sorted([start["date"], end["date"]])
            fig.add_vrect(
                x0=first_date, x1=last_date,
                fillcolor="rgba(148,163,184,0.10)",
                line_width=0, layer="below",
            )

            # Connecting line follows USD coordinates correctly on LOG and linear axes.
            fig.add_trace(
                go.Scatter(
                    x=[start["date"], end["date"]],
                    y=[start["price"], end["price"]],
                    mode="lines", name="Measurement A → B",
                    line=dict(color=direction_color, width=2, dash="dash"),
                    showlegend=False, hoverinfo="skip",
                )
            )

            # The percentage readout is anchored to the chart canvas itself,
            # NOT the log price axis – it cannot rescale or break the chart.
            fig.add_annotation(
                x=0.99, y=0.99, xref="paper", yref="paper",
                xanchor="right", yanchor="top", showarrow=False,
                text=f"<b>A → B: {change_pct:+.2f}%</b>",
                bgcolor="rgba(15,23,42,0.94)",
                bordercolor=direction_color, borderwidth=1,
                borderpad=7, font=dict(size=13, color=direction_color),
            )

        # A/B labels are scatter text in actual price coordinates, not annotations.
        for label, point in zip(("A", "B"), points):
            fig.add_trace(
                go.Scatter(
                    x=[point["date"]], y=[point["price"]],
                    mode="markers+text", name=f"Point {label}",
                    text=[label], textposition="top center",
                    textfont=dict(color="#FFFFFF", size=13),
                    marker=dict(
                        size=10, color="#111827", symbol="circle",
                        line=dict(width=2, color="#E2E8F0"),
                    ),
                    showlegend=False, hoverinfo="skip", cliponaxis=False,
                )
            )

    fig.update_layout(
        template="plotly_dark", height=610,
        margin=dict(l=22, r=18, t=16, b=22),
        hovermode="closest",
        # "event+select" enables click selection of price markers in Measure mode.
        clickmode="event+select" if measure_mode else "event",
        uirevision=f"price-chart-{timeframe}",  # Keep zoom on clicks, reset on timeframe change.
        legend=dict(orientation="h", y=1.04, yanchor="bottom", x=0),
        xaxis_title=None, yaxis_title="ETH Price (USD)",
    )

    # Compute stable y-axis limits solely from the displayed price/indicator data.
    # Measurement decorations NEVER influence the y-range.
    axis_columns = ["ETH_Price"]
    if show_band:
        axis_columns += ["Q1", "Q10", "Q25"]
    axis_columns += [column for enabled, column, _, _ in trend_lines if enabled]
    axis_values = pd.concat(
        [visible[column].dropna() for column in axis_columns], ignore_index=True
    )
    axis_values = axis_values[axis_values > 0]
    y_min, y_max = float(axis_values.min()), float(axis_values.max())

    if log_scale:
        # Plotly log-axis *ranges* are given as base-10 exponents.
        tickvals = [0.01, 0.1, 1, 10, 100, 1000, 10000, 100000]
        ticktext = ["$0.01", "$0.10", "$1", "$10", "$100", "$1k", "$10k", "$100k"]
        fig.update_yaxes(
            type="log",
            range=[math.log10(y_min) - 0.12, math.log10(y_max) + 0.12],
            tickmode="array", tickvals=tickvals, ticktext=ticktext,
        )
    else:
        pad = max((y_max - y_min) * 0.08, y_max * 0.02)
        fig.update_yaxes(
            type="linear", range=[max(0, y_min - pad), y_max + pad],
            tickprefix="$", tickformat=",.0f",
        )

    # Only the native chart-selection feature is needed; no custom JavaScript.
    if measure_mode:
        event = st.plotly_chart(
            fig, use_container_width=True,
            key=f"eth_measure_{st.session_state.measure_chart_generation}",
            on_select="rerun", selection_mode="points",
        )
        hits = event.selection.points
        # Curves for the regression bands and moving averages are not measurement targets.
        price_hits = [
            hit for hit in hits if hit.get("curve_number") == eth_curve_number
        ]
        hit_indices = []
        for hit in price_hits:
            raw_index = hit.get("point_index", hit.get("point_number"))
            try:
                idx = int(raw_index)
            except (ValueError, TypeError):
                continue
            if not 0 <= idx < len(visible):
                continue
            # An ETH-only hit must also match the price at the selected index.
            # Protects against stale or mismatched selection events on rerenders.
            try:
                hit_price = float(hit.get("y", float("nan")))
            except (ValueError, TypeError):
                continue
            true_price = float(visible.iloc[idx]["ETH_Price"])
            if not math.isclose(hit_price, true_price, rel_tol=0.001, abs_tol=0.01):
                continue
            hit_indices.append(idx)
        hit_indices = sorted(set(hit_indices))
        signature = tuple(hit_indices)
        if not signature and st.session_state.measure_last_signature:
            # Blank/background click: no measurement changes, but don't leave
            # a stale selection signature that can block the next valid click.
            st.session_state.measure_last_signature = ()

        # A changed selection means a new click. Support ordinary clicks as well as
        # Shift-click, where the second selection may retain the first point.
        if signature and signature != st.session_state.measure_last_signature:
            new_indices = sorted(set(signature) - set(st.session_state.measure_last_signature))
            clicked_idx = new_indices[-1] if new_indices else signature[-1]
            clicked = visible.iloc[clicked_idx]
            new_point = {
                "date": clicked["Date"].strftime("%Y-%m-%d"),
                "price": float(clicked["ETH_Price"]),
            }
            if len(st.session_state.measure_points) >= 2:
                st.session_state.measure_points = [new_point]
            elif not st.session_state.measure_points:
                st.session_state.measure_points = [new_point]
            elif new_point["date"] != st.session_state.measure_points[0]["date"]:
                st.session_state.measure_points.append(new_point)
            st.session_state.measure_last_signature = signature
            st.rerun()

        # Display a precise numerical reading beneath the graphic.
        if len(st.session_state.measure_points) == 2:
            a, b = st.session_state.measure_points
            percent = (b["price"] / a["price"] - 1) * 100
            duration = (pd.Timestamp(b["date"]) - pd.Timestamp(a["date"])).days
            col1, col2, col3 = st.columns(3)
            col1.metric("Price change (A → B)", f"{percent:+.2f}%")
            col2.metric("Point A", f"${a['price']:,.2f}", a["date"], delta_color="off")
            col3.metric("Point B", f"${b['price']:,.2f}", b["date"], delta_color="off")
            st.caption(f"Time difference: {duration:+,} days. Measured from the two selected historical ETH prices.")
        elif st.session_state.measure_points:
            a = st.session_state.measure_points[0]
            st.caption(f"A selected: {a['date']} · ${a['price']:,.2f}. Click another ETH price to choose B.")
        else:
            st.caption("Select your first ETH price point (A) directly on the chart.")
    else:
        st.plotly_chart(fig, use_container_width=True)

    st.info(
        "**Historical Full-History Fit:** Q1, Q10 och Q25 är anpassade på hela "
        "datasetet 2015–2026. Kurvorna visar inte vilka band som var tillgängliga "
        "vid respektive historiskt datum och får därför inte användas som "
        "historiska köpsignaler. Backtesting använder separata out-of-sample-band."
    )


# Backtesting: read ONLY the frozen notebook results. Do not train the model or
# use the full-history regression_bands.csv to generate historical buy signals.
BACKTEST_RESULTS_PATH = Path(__file__).resolve().parent / "backtesting_results.csv"
BACKTEST_YEARS_PATH = Path(__file__).resolve().parent / "backtesting_by_year.csv"


def load_backtest_summaries() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read the tables exported from the completed Jupyter notebook.

    Outputs were copied from notebook cells 102 (historical) and 108 (final)
    for the summaries, and cells 99/102 for the per-year view.
    """
    aggregate = pd.read_csv(BACKTEST_RESULTS_PATH)
    yearly = pd.read_csv(BACKTEST_YEARS_PATH)
    required = {"period", "sampling", "horizon_days", "zone", "count", "median_pct"}
    if not required.issubset(aggregate.columns):
        raise ValueError(f"Backtesting CSV saknar kolumner: {sorted(required-set(aggregate.columns))}")
    if not {"year", "sampling", "horizon_days", "zone", "count", "median_pct"}.issubset(yearly.columns):
        raise ValueError("Årsresultat-CSV saknar nödvändiga kolumner.")
    if aggregate.duplicated(subset=["period", "sampling", "horizon_days", "zone"]).any():
        raise ValueError("Backtestingresultaten innehåller dubbletter.")
    return aggregate, yearly


with backtesting_tab:
    st.subheader("Backtesting – fungerade ackumulationszonen?")
    st.caption(
        "Köp inom Q1–Q25 jämförs med köp över Q25. "
        "Köp under Q1 ingår inte i jämförelsen. "
        "Resultaten är hämtade från gruppens färdiga notebook – inga nya backtester körs."
    )

    try:
        bt, bt_years = load_backtest_summaries()
    except (FileNotFoundError, ValueError) as err:
        st.error(f"Kunde inte läsa sparade backtestingresultat: {err}")
        st.stop()

    # These controls change the view only, never the underlying results.
    period_label = st.radio(
        "Testperiod",
        ["Historisk backtesting · 2018–2024", "Sluttest · 2025–2026"],
        horizontal=True,
        key="backtest_period",
    )
    period_code = (
        "historical_2018_2024"
        if period_label.startswith("Historisk") else "final_2025_2026"
    )
    control1, control2 = st.columns(2)
    with control1:
        holding_days = st.radio("Innehavsperiod", [180, 365], horizontal=True, key="bt_days")
    with control2:
        frequency_label = st.radio("Köptillfällen", ["Dagligen", "Månadsvis"], horizontal=True, key="bt_sampling")
    sampling_code = "daily" if frequency_label == "Dagligen" else "monthly"

    subset = bt.loc[
        (bt["period"] == period_code)
        & (bt["sampling"] == sampling_code)
        & (bt["horizon_days"] == holding_days)
    ].set_index("zone")
    labels = ["Inom Q1–Q25", "Över Q25"]
    if not set(labels).issubset(subset.index):
        st.error("Det valda backtestet saknar jämförelsegrupper i resultatfilen.")
        st.stop()
    subset = subset.loc[labels]
    inside = float(subset.loc["Inom Q1–Q25", "median_pct"])
    above = float(subset.loc["Över Q25", "median_pct"])
    delta_pp = inside - above
    n_inside = int(subset.loc["Inom Q1–Q25", "count"])
    n_above = int(subset.loc["Över Q25", "count"])

    metric1, metric2, metric3 = st.columns(3)
    metric1.metric("Median · Inom Q1–Q25", f"{inside:+.2f}%")
    metric1.caption(f"{n_inside:,} köptillfällen")
    metric2.metric("Median · Över Q25", f"{above:+.2f}%")
    metric2.caption(f"{n_above:,} köptillfällen")
    metric3.metric("Skillnad i median", f"{delta_pp:+.2f} pp")

    # A single, presentation-friendly comparison plot.
    bar_colors = ["#4ADE80", "#94A3B8"]
    bar = go.Figure()
    bar.add_trace(go.Bar(
        x=labels, y=[inside, above], name="Medianavkastning",
        marker_color=bar_colors,
        customdata=[[n_inside], [n_above]],
        text=[f"{inside:+.2f}%", f"{above:+.2f}%"], textposition="outside",
        hovertemplate="%{x}<br>Median: %{y:+.2f}%<br>Antal köptillfällen: %{customdata[0]:,}<extra></extra>",
    ))
    low,high=min(inside,above,0), max(inside,above,0)
    margin=max((high-low)*0.22, 8)
    bar.update_layout(
        template="plotly_dark", height=350, showlegend=False,
        title=f"Medianavkastning efter {holding_days} dagar",
        margin=dict(l=25,r=25,t=50,b=30),
        yaxis=dict(title="Avkastning (%)", zeroline=True, zerolinecolor="#94A3B8", range=[low-margin,high+margin]),
        xaxis=dict(title=None),
    )
    st.plotly_chart(bar, use_container_width=True)

    if inside < 0 and above < 0:
        st.info(
            f"**Tolkning:** Båda grupperna hade negativ medianavkastning. "
            f"Köp inom Q1–Q25 hade en mindre nedgång ({inside:+.2f}%) "
            f"än köp över Q25 ({above:+.2f}%)."
        )
    elif delta_pp > 0:
        st.info(
            f"**Tolkning:** Köp inom Q1–Q25 hade {delta_pp:.2f} procentenheter "
            "högre medianavkastning i just detta urval. Det bevisar inte att "
            "zonen fungerar på framtida data."
        )
    else:
        st.info(
            f"**Tolkning:** Köp över Q25 hade {-delta_pp:.2f} procentenheter "
            "högre medianavkastning i detta urval. Resultaten varierar mellan perioder."
        )

    if period_code == "final_2025_2026":
        st.warning(
            "**Viktigt sluttest:** Modellen tränades på 2015–2024 och testades på 2025–2026. "
            "Q25 Coverage blev **88,19 %**, mot målet **25 %**. "
            "Avkastningsskillnaderna här innebär alltså inte att modellen generaliserar väl."
        )
        if sampling_code == "monthly":
            st.caption("Obs: Månadsurvalet i sluttestet är mycket litet – dra inga starka slutsatser.")
    else:
        with st.expander("Visa hur resultaten varierade mellan köpåren 2018–2024"):
            yearly_filtered = bt_years.loc[
                (bt_years["sampling"] == sampling_code)
                & (bt_years["horizon_days"] == holding_days)
            ]
            fig_years = go.Figure()
            for zone, color in [("Inom Q1–Q25", "#4ADE80"), ("Över Q25", "#94A3B8")]:
                ys = yearly_filtered.loc[yearly_filtered["zone"] == zone].sort_values("year")
                fig_years.add_trace(go.Bar(
                    x=ys["year"].astype(str), y=ys["median_pct"], name=zone,
                    marker_color=color,
                    customdata=ys[["count"]].to_numpy(),
                    hovertemplate="År: %{x}<br>Median: %{y:+.2f}%<br>Köp: %{customdata[0]:.0f}<extra></extra>",
                ))
            fig_years.update_layout(
                template="plotly_dark", barmode="group", height=350,
                margin=dict(l=20,r=15,t=20,b=30),
                xaxis_title="Köpår", yaxis_title="Medianavkastning (%)",
                legend=dict(orientation="h",y=1.13),
            )
            fig_years.add_hline(y=0, line_width=1, line_color="#94A3B8")
            st.plotly_chart(fig_years, use_container_width=True)
            st.caption(
                "Saknad stapel betyder att gruppen saknar köp med full framtida "
                "innehavsperiod. Vissa år har endast en grupp, vilket gör "
                "jämförelser svårare. Exempelvis presterade köp **över Q25** "
                "bättre under 2020 på 180 dagars horisont."
            )
            st.dataframe(
                yearly_filtered.pivot(index="year", columns="zone", values="median_pct")
                .rename_axis(None, axis=1).rename_axis("Köpår").round(2),
                use_container_width=True,
            )

    with st.expander("Hur beräknades resultaten? Begränsningar"):
        st.markdown(
            """
            - **Historisk backtesting (2018–2024):** Ett nytt regressionsband
              anpassades inför varje köpår med endast tidigare års data
              (*expanding-window / walk-forward*). Ingen full-history-fit
              användes som historisk köpsignal.
            - **Sluttest (2025–2026):** Modellen låstes efter träning på
              2015–2024. Köpzonerna och avkastningen utvärderades på testperioden.
            - **Ackumulationszon:** Q1 ≤ ETH-pris ≤ Q25. Köp under Q1 är en
              separat kategori och ingår inte i denna tvågruppsjämförelse.
            - **Avkastning:** (Pris efter 180/365 dagar ÷ köppris − 1) × 100.
              Endast köp med full uppföljningsperiod räknas.
            - **Dagligen:** Varje möjlig köpdag. **Månadsvis:** Första
              observerade dagen i varje månad.
            - **Begränsningar:** Dagliga innehavsperioder överlappar, så
              observationerna är inte oberoende. Urvalen skiljer sig mellan
              zoner och marknadscykler. Ingen skatt, avgift eller riskjustering
              har modellerats. Historisk medianavkastning är inte en förutsägelse.
            """
        )
    st.caption(
        "Källa: projektets låsta notebook · historiska resultat cell 102 · "
        "sluttest cell 108 · årliga jämförelser cell 99/102. "
        "Siffrorna återges med notebookens avrundning (två decimaler)."
    )


# Model Evaluation: a FROZEN export of cell 108's locked final-test model.
# The exported CSV was regenerated once from the EXACT final train/test
# split and model formula in the notebook, then compared to all stored metrics.
# Streamlit only reads these frozen values and NEVER refits the model.
FINAL_TEST_PATH = Path(__file__).resolve().parent / "model_final_test.csv"
EXPECTED_COVERAGE = {"Q1": 1.0, "Q10": 10.0, "Q25": 25.0}
NOTEBOOK_COVERAGE = {"Q1": 46.6368, "Q10": 78.6248, "Q25": 88.1913}
NOTEBOOK_PINBALL = {"Q1": 0.0545, "Q10": 0.1710, "Q25": 0.1838}


def load_final_test_predictions(path: Path, source: pd.DataFrame) -> pd.DataFrame:
    """Verify the frozen OOS predictions and prevent data/model mix-ups."""
    test = pd.read_csv(path, parse_dates=["Date"])
    required = {"Date", "ETH_Price", "Q1", "Q10", "Q25"}
    if not required.issubset(test.columns):
        raise ValueError(f"Sluttest-CSV saknar kolumner: {sorted(required - set(test.columns))}")
    if test["Date"].isna().any() or test["Date"].duplicated().any():
        raise ValueError("Sluttestets datum är ogiltiga eller förekommer flera gånger.")
    test = test.sort_values("Date").reset_index(drop=True)

    # Notebook's final held-out test ends 2026-10-31.
    # The full price dataset has one EXTRA observation on 2026-11-01.
    expected_dates = source.loc[
        (source["Date"] >= pd.Timestamp("2025-01-01")) &
        (source["Date"] < pd.Timestamp("2026-11-01")), "Date"
    ].reset_index(drop=True)
    if len(test) != 669 or not test["Date"].equals(expected_dates):
        raise ValueError("Sluttestet måste ha exakt notebookens 669 datum, 2025-01-01–2026-10-31.")
    if test[list(required - {"Date"})].isna().any().any():
        raise ValueError("Sluttestets pris- eller bandkolumner innehåller saknade värden.")
    if (test[["ETH_Price", "Q1", "Q10", "Q25"]] <= 0).any().any():
        raise ValueError("Priser och kvantilnivåer måste vara större än noll.")
    if not ((test["Q1"] <= test["Q10"]) & (test["Q10"] <= test["Q25"])).all():
        raise ValueError("Sluttestets kvantilband korsar varandra.")
    shared_price = source.set_index("Date").loc[test["Date"], "ETH_Price"].to_numpy()
    if not np.allclose(test["ETH_Price"].to_numpy(), shared_price, rtol=1e-9, atol=1e-7):
        raise ValueError("Sluttestets ETH-priser skiljer sig från den delade CSV-filen.")

    # Calculate metrics ONLY for verification; do not change model outputs.
    actual_log = np.log10(test["ETH_Price"].to_numpy())
    for quantile, target in EXPECTED_COVERAGE.items():
        predicted_log = np.log10(test[quantile].to_numpy())
        coverage = np.mean(actual_log < predicted_log) * 100
        err = actual_log - predicted_log
        loss = np.maximum((target / 100) * err, ((target / 100) - 1) * err).mean()
        if abs(coverage - NOTEBOOK_COVERAGE[quantile]) > 0.02:
            raise ValueError(f"{quantile}: Coverage stämmer inte med notebookens sluttest.")
        if abs(loss - NOTEBOOK_PINBALL[quantile]) > 0.00012:
            raise ValueError(f"{quantile}: Pinball Loss stämmer inte med notebookens sluttest.")
    return test


with model_eval_tab:
    st.subheader("Model Evaluation – hur väl generaliserade modellen?")
    st.caption(
        "Låst Non-Crossing Shared Curvature Quantile Regression (Q1, Q10, Q25). "
        "Träning: 2015–2024 · Tidigare osedd testdata: 2025-01-01–2026-10-31 "
        "(669 dagar). Inga modeller tränas om i appen."
    )
    try:
        final_eval = load_final_test_predictions(FINAL_TEST_PATH, data)
    except (FileNotFoundError, ValueError) as err:
        st.error(f"Kunde inte läsa verifierade sluttestresultat: {err}")
        st.stop()

    # A focused quantile selector is easier to demonstrate than many controls.
    selected_quantile = st.radio(
        "Välj kvantil att undersöka", ["Q25", "Q10", "Q1"],
        horizontal=True, key="eval_quantile"
    )
    expected = EXPECTED_COVERAGE[selected_quantile]
    observed = NOTEBOOK_COVERAGE[selected_quantile]
    n_below = int((final_eval["ETH_Price"] < final_eval[selected_quantile]).sum())

    metric_a, metric_b, metric_c = st.columns(3)
    metric_a.metric(f"Förväntad {selected_quantile} Coverage", f"{expected:.0f}%")
    metric_b.metric(f"Faktisk {selected_quantile} Coverage", f"{observed:.2f}%")
    metric_c.metric("Avvikelse", f"{observed - expected:+.2f} pp")
    st.caption(
        f"{n_below} av 669 testdagar låg ETH-priset under {selected_quantile}. "
        "Coverage = andel dagar då verkligt ETH-pris understiger modellens kvantilgräns."
    )

    st.markdown("**Förväntad jämfört med observerad Coverage**")
    chart_labels = ["Q1", "Q10", "Q25"]
    coverage_fig = go.Figure()
    coverage_fig.add_trace(go.Bar(
        x=chart_labels, y=[EXPECTED_COVERAGE[q] for q in chart_labels],
        name="Förväntad", marker_color="#94A3B8",
        text=["1%", "10%", "25%"], textposition="outside",
        hovertemplate="%{x}<br>Förväntad: %{y:.0f}%<extra></extra>",
    ))
    coverage_fig.add_trace(go.Bar(
        x=chart_labels, y=[NOTEBOOK_COVERAGE[q] for q in chart_labels],
        name="Observerad", marker_color="#F59E0B",
        text=[f"{NOTEBOOK_COVERAGE[q]:.2f}%" for q in chart_labels],
        textposition="outside",
        hovertemplate="%{x}<br>Observerad: %{y:.2f}%<extra></extra>",
    ))
    coverage_fig.update_layout(
        template="plotly_dark", barmode="group", height=335,
        margin=dict(l=20, r=20, t=20, b=20),
        legend=dict(orientation="h", y=1.13),
        yaxis=dict(title="Coverage (%)", range=[0, 105]),
        xaxis=dict(title=None),
    )
    st.plotly_chart(coverage_fig, use_container_width=True)

    st.markdown("**Faktiskt ETH-pris vs out-of-sample regressionsband**")
    eval_log_scale = st.toggle(
        "Logaritmisk prisskala (sluttest)", value=True, key="eval_log_scale"
    )
    oos_fig = go.Figure()
    oos_fig.add_trace(go.Scatter(
        x=final_eval["Date"], y=final_eval["Q1"],
        mode="lines", name="Q1", line=dict(color="#22C55E", width=1.6),
        hovertemplate="%{x|%Y-%m-%d}<br>Q1: $%{y:,.2f}<extra></extra>",
    ))
    oos_fig.add_trace(go.Scatter(
        x=final_eval["Date"], y=final_eval["Q25"],
        mode="lines", name="Q25", line=dict(color="#16A34A", width=1.8),
        fill="tonexty", fillcolor="rgba(34,197,94,0.18)",
        hovertemplate="%{x|%Y-%m-%d}<br>Q25: $%{y:,.2f}<extra></extra>",
    ))
    oos_fig.add_trace(go.Scatter(
        x=final_eval["Date"], y=final_eval["Q10"],
        mode="lines", name="Q10", line=dict(color="#86EFAC", width=1.6, dash="dot"),
        hovertemplate="%{x|%Y-%m-%d}<br>Q10: $%{y:,.2f}<extra></extra>",
    ))
    oos_fig.add_trace(go.Scatter(
        x=final_eval["Date"], y=final_eval["ETH_Price"],
        mode="lines", name="ETH Price", line=dict(color="#E2E8F0", width=2),
        customdata=final_eval[["Q1", "Q10", "Q25"]].to_numpy(),
        hovertemplate=(
            "%{x|%Y-%m-%d}<br>ETH: $%{y:,.2f}"
            "<br>Q1: $%{customdata[0]:,.2f}"
            "<br>Q10: $%{customdata[1]:,.2f}"
            "<br>Q25: $%{customdata[2]:,.2f}<extra></extra>"
        ),
    ))
    oos_fig.update_layout(
        template="plotly_dark", height=450,
        margin=dict(l=20, r=15, t=22, b=20),
        legend=dict(orientation="h", y=1.13),
        hovermode="x unified", xaxis=dict(title=None),
        yaxis=dict(title="ETH Price (USD)", type="log" if eval_log_scale else "linear")
    )
    st.plotly_chart(oos_fig, use_container_width=True)
    st.caption(
        "Dessa band beräknades från modellen tränad t.o.m. 2024. "
        "Till skillnad från Overview är detta ett verkligt out-of-sample-test. "
        "Observera att sluttestet stannar 31 oktober 2026, en dag före "
        "appens fullständiga prisdataset."
    )

    st.warning(
        "**Huvudslutsats:** Under sluttestet var ETH-priset under Q25 "
        "**88,19 %** av dagarna, trots att en kalibrerad Q25-kurva ska ligga "
        "över ungefär **25 %** av priserna. Modellen generaliserade därför "
        "svagt till 2025–2026. Bra historisk avkastning innebär inte "
        "att modellen ger tillförlitliga framtida köpsignaler."
    )

    with st.expander("Vad betyder Coverage och Pinball Loss? Visa alla resultat"):
        st.markdown(
            "**Coverage:** Andelen testdagar där faktiskt ETH-pris hamnar UNDER "
            "en viss kvantilkurva. För Q25 är målet cirka 25 %, inte 100 %. "
            "**Pinball Loss:** Modellens kvantilfel i log10-prisskala. "
            "Lägre värde innebär bättre passform för den kvantilen, men "
            "förlustvärden för olika kvantiler ska inte jämföras isolerat."
        )
        table = pd.DataFrame({
            "Kvantil": chart_labels,
            "Förväntad Coverage (%)": [EXPECTED_COVERAGE[q] for q in chart_labels],
            "Observerad Coverage (%)": [round(NOTEBOOK_COVERAGE[q], 2) for q in chart_labels],
            "Pinball Loss (log10)": [NOTEBOOK_PINBALL[q] for q in chart_labels]
        })
        st.dataframe(table, use_container_width=True, hide_index=True)

        # Prices can be categorized by the TEST bands without using future prices.
        below_q1 = int((final_eval["ETH_Price"] < final_eval["Q1"]).sum())
        inside = int(((final_eval["ETH_Price"] >= final_eval["Q1"]) &
                     (final_eval["ETH_Price"] <= final_eval["Q25"])).sum())
        above = int((final_eval["ETH_Price"] > final_eval["Q25"]).sum())
        st.caption(
            f"Antal dagar per zon under sluttestet: under Q1 = {below_q1}, "
            f"inom Q1–Q25 = {inside}, över Q25 = {above}. "
            "Detta är inte antalet oberoende investeringar."
        )
        st.markdown(
            "**Datadelning:** 2015–2022 träning, 2023–2024 validering; "
            "slutmodell tränad på 2015–2024 och testad 2025–oktober 2026. "
            "Model Evaluation testar kvantiltäckning och Pinball Loss. "
            "Backtesting-fliken utvärderar i stället framtida avkastning."
        )
    st.caption(
        "Källa: projektets notebook, cell 108–109. "
        "Bandkurvorna exporterades separat och verifierades mot notebookens "
        "sparade Coverage- och Pinball Loss-resultat."
    )


# ---------------------------------------------------------------------------
# Future Projections – mathematical continuation of the FROZEN model only.
# No ETH future prices are forecast and no training takes place in Streamlit.
# The projection export was generated by recovering the exact quadratic
# log-time curve from the notebook's frozen, already-fitted band values.
# ---------------------------------------------------------------------------
PROJECTION_PATH = Path(__file__).resolve().parent / "future_projection.csv"


def load_future_projection(path: Path, historical: pd.DataFrame) -> pd.DataFrame:
    """Check that future bands match the frozen history and never cross."""
    projection = pd.read_csv(path, parse_dates=["Date"])
    needed = {"Date", "Q1", "Q10", "Q25"}
    if not needed.issubset(projection):
        raise ValueError("Framtidsfilen saknar datum eller kvantilkolumner.")
    if projection["Date"].isna().any() or projection["Date"].duplicated().any():
        raise ValueError("Framtidsfilen har ogiltiga eller duplicerade datum.")
    projection = projection.sort_values("Date").reset_index(drop=True)
    if projection[["Q1", "Q10", "Q25"]].isna().any().any():
        raise ValueError("Framtidsbanden innehåller saknade värden.")
    if (projection[["Q1", "Q10", "Q25"]] <= 0).any().any():
        raise ValueError("Framtidsbanden måste vara positiva.")
    if not ((projection["Q1"] <= projection["Q10"]) &
            (projection["Q10"] <= projection["Q25"])).all():
        raise ValueError("Framtidsbanden korsar varandra; extrapoleringen kan inte visas.")

    last_date = historical["Date"].max()
    expected_dates = pd.date_range(last_date, last_date + pd.DateOffset(months=12), freq="D")
    if len(projection) != len(expected_dates) or not projection["Date"].equals(
        pd.Series(expected_dates, name="Date")
    ):
        raise ValueError("Framtidsfilen måste sträcka sig exakt 12 månader från datasetets slutdatum.")

    # The first 'future' observation anchors exactly on the LAST known date.
    last_history = historical.iloc[-1]
    anchor = projection.iloc[0]
    for q in ("Q1", "Q10", "Q25"):
        if not math.isclose(float(anchor[q]), float(last_history[q]), rel_tol=1e-8):
            raise ValueError(f"{q}: framtidsbandet startar inte på historikens sista nivå.")
    return projection


with future_tab:
    st.subheader("Future Projections – experimentella extrapoleringar")
    st.caption(
        "Matematisk fortsättning av den färdigtränade full-history-modellen "
        "(Q1, Q10 och Q25). Vi extrapolerar endast bandnivåer, "
        "inte Ethereums framtida marknadspris."
    )
    try:
        projection = load_future_projection(PROJECTION_PATH, data)
    except (FileNotFoundError, ValueError) as err:
        st.error(f"Kunde inte läsa framtidsprojektionen: {err}")
        st.stop()

    left, right = st.columns(2)
    with left:
        horizon = st.radio(
            "Prognoshorisont", ["6 månader", "12 månader"],
            index=1, horizontal=True, key="projection_horizon",
        )
    with right:
        context = st.radio(
            "Visa historik", ["3 år", "5 år", "All"],
            horizontal=True, key="projection_context",
        )

    final_real_date = data["Date"].max()
    months = 6 if horizon == "6 månader" else 12
    horizon_date = final_real_date + pd.DateOffset(months=months)
    future_window = projection.loc[projection["Date"] <= horizon_date].copy()
    assert len(future_window) >= 2

    if context == "All":
        historical_window = data.copy()
    else:
        back_years = 3 if context == "3 år" else 5
        historical_window = data.loc[
            data["Date"] >= final_real_date - pd.DateOffset(years=back_years)
        ].copy()

    st.markdown("**ETH-pris, historiska regressionsband och framtida band**")
    fig_future = go.Figure()

    # Historical region: historical ETH price and full-history-fit bands.
    fig_future.add_trace(go.Scatter(
        x=historical_window["Date"], y=historical_window["Q1"],
        mode="lines", name="Q1 – historisk anpassning",
        line=dict(color="#15803D", width=1.5),
        hoverinfo="skip",
    ))
    fig_future.add_trace(go.Scatter(
        x=historical_window["Date"], y=historical_window["Q25"],
        mode="lines", name="Q25 – historisk anpassning",
        line=dict(color="#15803D", width=1.5),
        fill="tonexty", fillcolor="rgba(34,197,94,0.12)",
        hoverinfo="skip",
    ))
    fig_future.add_trace(go.Scatter(
        x=historical_window["Date"], y=historical_window["Q10"],
        mode="lines", name="Q10 – historisk anpassning",
        line=dict(color="#86EFAC", width=1.3, dash="dot"),
        hoverinfo="skip",
    ))
    fig_future.add_trace(go.Scatter(
        x=historical_window["Date"], y=historical_window["ETH_Price"],
        mode="lines", name="ETH – verkligt pris",
        line=dict(color="#E2E8F0", width=1.9),
        customdata=historical_window[["Q1", "Q10", "Q25"]].to_numpy(),
        hovertemplate=(
            "<b>ETH-pris:</b> $%{y:,.2f}<br>"
            "<b>Zon (Q1–Q25):</b> $%{customdata[0]:,.2f} – $%{customdata[2]:,.2f}<br>"
            "<b>Q10 (mitten):</b> $%{customdata[1]:,.2f}"
            "<extra></extra>"
        ),
    ))

    # Extrapolated region: separate dashed traces – NO ETH future price trace.
    fig_future.add_trace(go.Scatter(
        x=future_window["Date"], y=future_window["Q1"],
        mode="lines", name="Q1 – extrapolering",
        line=dict(color="#4ADE80", width=2, dash="dash"),
        hoverinfo="skip",
    ))
    fig_future.add_trace(go.Scatter(
        x=future_window["Date"], y=future_window["Q25"],
        mode="lines", name="Q25 – extrapolering",
        line=dict(color="#4ADE80", width=2, dash="dash"),
        fill="tonexty", fillcolor="rgba(74,222,128,0.08)",
        hoverinfo="skip",
    ))
    fig_future.add_trace(go.Scatter(
        x=future_window["Date"], y=future_window["Q10"],
        mode="lines", name="Q10 – extrapolering",
        line=dict(color="#BBF7D0", width=1.8, dash="dot"),
        customdata=future_window[["Q1", "Q25"]].to_numpy(),
        hovertemplate=(
            "<b>Experimentell zon (Q1–Q25)</b><br>"
            "$%{customdata[0]:,.2f} – $%{customdata[1]:,.2f}<br>"
            "<b>Q10 (mitten):</b> $%{y:,.2f}"
            "<extra></extra>"
        ),
    ))

    # Date-only shading and dividing line cannot distort log-scale y axes.
    fig_future.add_vrect(
        x0=final_real_date, x1=horizon_date,
        fillcolor="rgba(148,163,184,0.06)", line_width=0, layer="below",
    )
    fig_future.add_shape(
        type="line", x0=final_real_date, x1=final_real_date,
        y0=0, y1=1, xref="x", yref="paper",
        line=dict(color="#CBD5E1", dash="dot", width=1.5),
    )

    future_log = st.toggle(
        "Logaritmisk prisskala (projektion)", value=True,
        key="future_log_scale",
    )
    fig_future.update_layout(
        template="plotly_dark", height=525, hovermode="x unified",
        hoverlabel=dict(bgcolor="#171C27", bordercolor="#64748B", font=dict(color="#F8FAFC", size=13), align="left"),
        margin=dict(l=18, r=15, t=18, b=25),
        legend=dict(orientation="h", y=1.13, x=0),
        xaxis=dict(title=None, range=[historical_window["Date"].min(), horizon_date]),
        yaxis=dict(title="ETH Price / Modelled band (USD)",
                   type="log" if future_log else "linear"),
    )
    st.plotly_chart(fig_future, use_container_width=True)
    st.caption(
        f"Den vertikala linjen markerar senaste faktiska prisdatumet "
        f"({final_real_date:%Y-%m-%d}). "
        "Solida linjer = historisk modellanpassning; streckade linjer "
        "= experimentell extrapolering. Inget framtida ETH-pris har beräknats."
    )

    selected = st.date_input(
        "Välj framtida datum för bandnivåerna",
        value=horizon_date.date(),
        min_value=(final_real_date + pd.Timedelta(days=1)).date(),
        max_value=horizon_date.date(),
        key=f"future_date_{months}",
    )
    row = projection.loc[projection["Date"] == pd.Timestamp(selected)]
    if row.empty:
        st.error("Det valda datumet saknas i de exporterade bandnivåerna.")
        st.stop()
    selected_values = row.iloc[0]

    a, b, c = st.columns(3)
    a.metric("Q1 · nedre gräns", f"${selected_values['Q1']:,.0f}")
    b.metric("Q10 · mellankurva", f"${selected_values['Q10']:,.0f}")
    c.metric("Q25 · övre gräns", f"${selected_values['Q25']:,.0f}")
    st.caption(
        f"Den matematiska ackumulationszonen den {selected:%Y-%m-%d} "
        f"är ${selected_values['Q1']:,.0f}–${selected_values['Q25']:,.0f}. "
        "Detta betyder inte att ETH väntas handlas inom intervallet."
    )
    st.warning(
        "**Viktig begränsning:** Under det oberoende sluttestet 2025–2026 "
        "uppnådde Q25 88,19 % Coverage i stället för förväntade 25 %. "
        "Därför är framtidsbanden **experimentella extrapoleringar**, "
        "inte kalibrerade sannolikhetsintervall, tillförlitliga köpsignaler "
        "eller förutsägelser av ETH-priset."
    )
    with st.expander("Hur beräknas framtidsbanden?"):
        st.markdown(
            "Modellen är samma **Non-Crossing Shared Curvature Quantile Regression** "
            "som används för den historiska översiktsgrafen. Den modellerar "
            "log10(ETH-pris) som en andragradsfunktion av logaritmerad tid "
            "med gemensam kurvatur för Q1, Q10 och Q25. Vi har matematiskt "
            "förlängt de redan färdiganpassade kurvorna till nya datum och sparat "
            "resultatet i `future_projection.csv`. **Ingen ny modell tränas i appen.** "
            "Bandens inbördes ordning är kontrollerad under de kommande 12 månaderna. "
            "Modellen har däremot inte sett några faktiska framtida priser."
        )
