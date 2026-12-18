"""Results & Models tab view component displaying verification scores and history.

Reads bundle data files:
- `ui_ready_bundle/scores_v2.json`
- `ui_ready_bundle/model_history.json`
Provides `render_results_controls()` and `render_results_tab()`.
Called by `app.py`.
"""

# ---- Imports ----
from typing import Any, Dict, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard.common.theme import show_plotly
from dashboard.common.data_loader import load_model_history, load_scores_v2
from dashboard.common.styles import CHART_HEIGHTS, card, chart_slot


# ---- Constants ----
VARS_INFO = (("Max temp", "tmax", "°C"), ("Min temp", "tmin", "°C"), ("Rainfall", "rain", "mm"))
# (legend name, key in scores file, bar colour); the 2026 split has no simple-trend scores
SCORE_SERIES = (("Same as yesterday", "persistence", "#9ca3af"), ("Simple trend", "linear", "#6baed6"), ("This forecast", "model", "#2b8cbe"))
SCORE_HELP = {
    "MAE": "Average size of the miss, smaller is better. The baseline is guessing the same as yesterday.",
    "RMSE": "Typical size of the miss, with big misses counting more. Smaller is better.",
    "bias": "Whether the forecast runs high (above 0) or low (below 0) on average. Closer to 0.00 is better.",
}
HISTORY_BASELINE = "Same as yesterday"
HISTORY_FINAL = "Final: eight U-Nets, rain-tolerant training"
MAE_HELP = "Average size of the miss (MAE) over the 2022-2025 test period. Smaller is better."


# ---- Helpers ----
def _measure_keys(measure: str) -> Tuple[str, str]:
    """Return the key in the scores file and the short label for a measure choice."""
    if "MAE" in measure:
        return "MAE", "MAE"
    if "RMSE" in measure:
        return "RMSE", "RMSE"
    return "bias", "Bias"


def _format_score(value: float, unit: str, is_bias: bool) -> str:
    """Format a score with its unit; bias keeps its sign."""
    return f"{value:+.2f} {unit}" if is_bias else f"{value:.2f} {unit}"


def _series_for(period: str) -> Tuple[Dict[str, Any], tuple]:
    """Return the scores for the chosen period and the series that exist for it."""
    scores = load_scores_v2()
    if "2022-2025" in period:
        return scores["test_2022_2025"], SCORE_SERIES
    return scores["hindcast_2026_jan_sep24"], tuple(s for s in SCORE_SERIES if s[1] != "linear")


# ---- Rendering ----
def _render_score_cards(split: Dict[str, Any], m_key: str, m_label: str) -> None:
    """Show one metric card per variable with the model's score."""
    is_bias = m_key == "bias"
    for idx, (column, (label, key, unit)) in enumerate(zip(st.columns(3, gap="small"), VARS_INFO)):
        with column:
            with card(f"score_{idx}"):
                m_val = split["model"][key][m_key]
                p_val = split["persistence"][key][m_key]
                kwargs = {"help": SCORE_HELP[m_key]}
                if m_key == "MAE":
                    kwargs["delta"] = f"{(p_val - m_val) / p_val * 100.0:.0f}% better than baseline"
                st.metric(label=f"{label} ({m_label})", value=_format_score(m_val, unit, is_bias), **kwargs)


def _scores_figure(split: Dict[str, Any], series: tuple, m_key: str, m_label: str, measure: str) -> go.Figure:
    """Build the grouped bar chart comparing the model with the simple baselines."""
    is_bias = m_key == "bias"
    var_labels = [label for label, _, _ in VARS_INFO]
    fig = go.Figure()
    for name, split_key, colour in series:
        values = [split[split_key][key][m_key] for _, key, _ in VARS_INFO]
        fig.add_trace(go.Bar(
            name=name,
            x=var_labels,
            y=values,
            marker_color=colour,
            text=[f"{v:+.2f}" if is_bias else f"{v:.2f}" for v in values],
            textposition="auto",
        ))
    bias_note = " (above 0 = forecast too high)" if is_bias else ""
    fig.update_layout(
        title=dict(text=f"{measure}{bias_note}", font=dict(size=13)),
        yaxis_title=f"{m_label} (smaller is better)" if not is_bias else "Bias (closer to 0 is better)",
        barmode="group",
        height=CHART_HEIGHTS["scores"],
        margin=dict(l=20, r=20, t=35, b=20),
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def _score_table(split: Dict[str, Any], series: tuple, m_key: str) -> pd.DataFrame:
    """Build the comparison table: one row per variable, one column per forecast."""
    is_bias = m_key == "bias"
    rows = []
    for label, key, unit in VARS_INFO:
        row = {"Variable": label}
        for name, split_key, _ in series:
            row[name] = _format_score(split[split_key][key][m_key], unit, is_bias)
        if m_key == "MAE":
            p_val, m_val = split["persistence"][key][m_key], split["model"][key][m_key]
            row["Improvement"] = f"{(p_val - m_val) / p_val * 100.0:.0f}% better"
        rows.append(row)
    return pd.DataFrame(rows)


def _render_scores_view(period: str, measure: str) -> None:
    """Show the score cards, the comparison chart and the folded-away table."""
    period_title = "2022–2025 Test Period" if "2022-2025" in period else "January to 24 September 2026 (Preliminary Hindcast)"
    st.caption(f"Verification window: **{period_title}** | Metric: **{measure}**")
    m_key, m_label = _measure_keys(measure)
    split, series = _series_for(period)

    _render_score_cards(split, m_key, m_label)
    st.markdown("")
    with card("scores_chart"):
        st.markdown(f"**Visual Breakdown ({m_label})**")
        with chart_slot("scores"):
            show_plotly(_scores_figure(split, series, m_key, m_label, measure))
    with st.expander(f"Comparison table ({m_label})"):
        st.dataframe(_score_table(split, series, m_key), width="stretch", hide_index=True)


def _render_improvement_view(variable: str) -> None:
    """Show how the error fell at each step of building the forecast."""
    history = load_model_history()
    step_names = list(history.keys())
    var_code = "tmax" if variable == "Max temp" else ("tmin" if variable == "Min temp" else "rain")
    unit = "°C" if var_code in ["tmax", "tmin"] else "mm"

    y_steps = step_names[::-1]  # the chart lists the first step at the bottom
    x_vals = [history[s][var_code] for s in y_steps]
    colors = ["#2b8cbe" if "Final" in s else ("#9ca3af" if HISTORY_BASELINE in s else "#6baed6") for s in y_steps]

    baseline_val = history[HISTORY_BASELINE][var_code]
    final_val = history[HISTORY_FINAL][var_code]
    overall_gain = ((baseline_val - final_val) / baseline_val) * 100.0 if baseline_val else 0.0

    with card("improve_stats"):
        col_start, col_final, col_steps = st.columns(3)
        with col_start:
            st.metric("Starting baseline error", f"{baseline_val:.3f} {unit}", help=MAE_HELP)
        with col_final:
            st.metric("Final ensemble error", f"{final_val:.3f} {unit}", delta=f"{overall_gain:.1f}% reduction", delta_color="inverse", help=MAE_HELP)
        with col_steps:
            st.metric("Architecture progression", f"{len(step_names)} iterations tested", help="How many versions of the forecast are compared in the chart below.")

    with card("improve_chart"):
        fig = go.Figure(go.Bar(
            x=x_vals,
            y=y_steps,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.3f} {unit}" for v in x_vals],
            textposition="auto",
        ))
        fig.update_layout(
            title=f"Error at each step of the build — {variable} (2022-2025 test period)",
            height=CHART_HEIGHTS["steps"],
            margin=dict(l=10, r=20, t=40, b=30),
            xaxis_title=f"Error (MAE, {unit}, smaller is better)",
            template="plotly_white",
        )
        with chart_slot("steps"):
            show_plotly(fig)


def render_results_controls() -> None:
    """Sidebar controls for the Results tab; the choices are read back from session state."""
    with card("results_controls"):
        st.subheader("Results")
        view = st.radio(
            "View",
            options=["Scores", "How it improved"],
            index=0,
            key="results_view_select",
            help="Scores: how accurate the forecast is now. How it improved: the error at each step of building it.",
        )
        if view == "Scores":
            st.selectbox(
                "Period",
                options=["2022-2025 test period", "January to 24 September 2026 (preliminary)"],
                index=0,
                help=(
                    "The networks were trained on 2000-2018 and chosen using 2019-2021; "
                    "2022 onward was held back to measure these scores. "
                    "2026 data is preliminary and may be revised; July's very heavy rain amounts in particular may be overstated."
                ),
                key="results_period_select",
            )
            st.selectbox(
                "Measure",
                options=[
                    "Average miss (MAE)",
                    "Big misses count more (RMSE)",
                    "Runs high or low (bias)",
                ],
                index=0,
                help=(
                    "MAE: the average size of the miss, smaller is better. "
                    "RMSE: like MAE but large misses count more. "
                    "Bias: above 0 means the forecast runs too high."
                ),
                key="results_measure_select",
            )
        elif view == "How it improved":
            st.radio(
                "Variable",
                options=["Max temp", "Min temp", "Rainfall"],
                index=0,
                key="results_var_radio",
                help="Which forecast to show the step-by-step error for.",
            )


def render_results_tab(
    view: str = "Scores",
    period: str = "2022-2025 test period",
    measure: str = "Average miss (MAE)",
    variable: str = "Max temp",
) -> None:
    """Render the Results & Models tab.

    Args:
        view: 'Scores' or 'How it improved'.
        period: '2022-2025 test period' or 'January to 24 September 2026 (preliminary)'.
        measure: 'Average miss (MAE)', 'Big misses count more (RMSE)' or 'Runs high or low (bias)'.
        variable: 'Max temp', 'Min temp' or 'Rainfall', for the improvement chart.
    """
    st.subheader("Final forecast: 8 networks averaged")
    st.caption("These figures are for the 8-ResUNet ensemble shown in the app.")
    if view == "Scores":
        _render_scores_view(period, measure)
    elif view == "How it improved":
        _render_improvement_view(variable)
    st.divider()
    st.caption("Compared with ERA5-Land weather data (about 11 km), not station records.")
