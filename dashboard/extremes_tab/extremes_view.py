"""Main view component for the Extreme Events tab.

Reads bundle data files indirectly via `extremes_logic`, `extremes_map`, and `data_loader`.
Provides `render_extreme_events_tab()`, `render_monthly_barchart()`, and `render_district_calendar_heatmap()`.
Called by `app.py`.
"""

# ---- Imports ----
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from streamlit_folium import st_folium

from dashboard.common.data_loader import load_geojson
from dashboard.common.district_logic import LAST_DATE
from dashboard.common.rain_toggle import render_rain_toggle
from dashboard.common.region_picker import ALL_REGION, render_region_picker
from dashboard.common.theme import show_plotly
from dashboard.common.styles import CHART_HEIGHTS, MAP_HEIGHT, card, chart_slot, map_slot
from dashboard.extremes_tab.extremes_logic import (
    EVENT_FIXED,
    EVENT_UNUSUAL,
    PARTIAL_YEAR,
    compute_event_matrix,
    find_longest_streak,
    get_extreme_events_data,
)
from dashboard.extremes_tab.extremes_map import build_extremes_folium_map


# ---- Constants ----
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
WEEKDAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
FEW_EVENT_DAYS = 10  # fewer event days than this is too few to say much about
NO_DATA_BAR_FRACTION = 0.15  # height of the hatched "no data" bars, as a share of the tallest bar


# ---- Rendering ----
def _monthly_counts(year: int, months_yr: np.ndarray, daily_events: np.ndarray) -> Tuple[List[int], List[bool]]:
    """Event days per month, and whether each month has data (2026 stops at LAST_DATE.month)."""
    counts, has_data = [], []
    last_month = LAST_DATE.month if year == PARTIAL_YEAR else 12
    for m in range(1, 13):
        if m > last_month:
            counts.append(0)
            has_data.append(False)
        else:
            counts.append(int(daily_events[months_yr == m].sum()))
            has_data.append(True)
    return counts, has_data


def _monthly_figure(year: int, months_yr: np.ndarray, daily_events: np.ndarray, area_title: str) -> go.Figure:
    """Bar chart of event days per month; months without data get a hatched placeholder bar."""
    counts, has_data = _monthly_counts(year, months_yr, daily_events)
    active_x = [MONTH_NAMES[i] for i in range(12) if has_data[i]]
    active_y = [counts[i] for i in range(12) if has_data[i]]
    has_missing_months = not all(has_data)

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=active_x,
        y=active_y,
        name="Event days",
        marker_color="#d95f02",
        hovertemplate="%{x}: %{y} days<extra></extra>",
    ))
    if has_missing_months:
        no_data_x = [MONTH_NAMES[i] for i in range(12) if not has_data[i]]
        no_data_y = [max(1, max(active_y, default=1) * NO_DATA_BAR_FRACTION)] * len(no_data_x)
        fig.add_trace(go.Bar(
            x=no_data_x,
            y=no_data_y,
            name="No data",
            marker=dict(
                color="#e5e7eb",
                pattern=dict(shape="/", fillmode="replace", fgcolor="#9ca3af"),
            ),
            hoverinfo="x+name",
        ))
    fig.update_layout(
        title=f"Monthly event days ({area_title}, {year})",
        height=CHART_HEIGHTS["monthly"],
        margin=dict(l=40, r=20, t=40, b=30),
        xaxis_title="Month",
        yaxis_title="Days",
        template="plotly_white",
        showlegend=has_missing_months,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def render_monthly_barchart(year: int, months_yr: np.ndarray, event_counts_daily: np.ndarray, area_title: str) -> None:
    """Render the monthly bar chart of event days, Jan to Dec."""
    with chart_slot("monthly"):
        show_plotly(_monthly_figure(year, months_yr, event_counts_daily, area_title))


def _calendar_figure(year: int, district_name: str, dates_yr: list, binary_event: np.ndarray, vals_yr: np.ndarray, var: str) -> go.Figure:
    """Weekly calendar heatmap: one square per day, one column per week, event days highlighted."""
    unit = "°C" if var == "tmax" else "mm"
    val_label = "Max temp" if var == "tmax" else "Rain"
    week = (np.arange(len(dates_yr)) + dates_yr[0].weekday()) // 7
    weekday = np.array([d.weekday() for d in dates_yr])
    hover_text = [
        f"{d:%d %b %Y}: {val_label} {v:.1f} {unit} ({'EVENT' if b else 'Normal'})"
        for d, b, v in zip(dates_yr, binary_event, vals_yr)
    ]

    fig = go.Figure(data=go.Heatmap(
        x=week,
        y=weekday,
        z=binary_event.astype(int),
        text=hover_text,
        hoverinfo="text",
        colorscale=[[0, "#f3f4f6"], [1, "#d95f02"]],
        showscale=False,
        xgap=2,
        ygap=2,
        zmin=0,
        zmax=1,
    ))
    fig.update_layout(
        title=f"Calendar view — {district_name.title()} ({year})",
        height=CHART_HEIGHTS["calendar"],
        margin=dict(l=40, r=20, t=40, b=20),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(
            showgrid=False,
            zeroline=False,
            tickmode="array",
            tickvals=list(range(7)),
            ticktext=WEEKDAY_NAMES,
            autorange="reversed",
        ),
        template="plotly_white",
    )
    return fig


def render_district_calendar_heatmap(
    year: int,
    district_name: str,
    dates_yr: list,
    binary_event: np.ndarray,
    vals_yr: np.ndarray,
    var: str,
) -> None:
    """Render a weekly calendar heatmap of one district's event days."""
    with chart_slot("calendar"):
        show_plotly(_calendar_figure(year, district_name, dates_yr, binary_event, vals_yr, var))


@dataclass
class EventView:
    """Everything the Extreme Events tab shows for one year, counting rule and event type."""

    year: int
    how_to_count: str
    event_label: str
    var: str
    partial_note: str
    dates: list
    months: np.ndarray
    districts: list
    taluka_meta: Any
    ev_ac: np.ndarray  # (days, districts) actual event days
    ev_fc: np.ndarray  # (days, districts) forecast event days
    val_ac: np.ndarray  # (days, districts) actual values
    val_fc: np.ndarray  # (days, districts) forecast values
    day_counts: np.ndarray  # event days per district
    taluka_day_counts: np.ndarray  # event days per taluka

    @property
    def unit(self) -> str:
        """Unit of the variable behind the event."""
        return "°C" if self.var == "tmax" else "mm"


def _render_sidebar_controls() -> Tuple[int, str, str, bool]:
    """Draw the sidebar controls and return (year, how to count, event type, bias-correct rain)."""
    end_label = f"{LAST_DATE:%d %B}"
    with st.sidebar:
        with card("events"):
            st.subheader("Extreme Events")
            year = st.selectbox(
                "Year",
                options=[2022, 2023, 2024, 2025, 2026],
                index=2,
                key="extreme_year",
                help=f"The year to count event days in. 2026 covers January to {end_label} only.",
            )
            how_to_count = st.selectbox(
                "How to count",
                options=["Fixed limits", "Unusual for this area"],
                index=0,
                key="extreme_how_to_count",
                help="Fixed limits: the same threshold everywhere. Unusual for this area: compared with what that area measured in 2022-2025.",
            )
            with st.popover("ⓘ Info"):
                st.write(
                    "Fixed limits were set for station records. This data runs about 1.5 C cooler for max "
                    "temperature and averages rain over 11 km areas, so very hot and heavy rain days can be undercounted."
                )
            events = EVENT_FIXED if how_to_count == "Fixed limits" else EVENT_UNUSUAL
            event_label = st.radio("Event type", options=[e[0] for e in events], key="extreme_event_type", help="The kind of extreme day to count.")
            apply_rain_scale = _render_rain_toggle(_event_variable(event_label))
        render_region_picker("extreme_loaded_district", "extreme_region_form")
    return year, how_to_count, event_label, apply_rain_scale


def _event_variable(event_label: str) -> str:
    """Return the variable ('tmax' or 'rain') behind an event type; unknown types count as tmax."""
    for label, var, _ in EVENT_FIXED + EVENT_UNUSUAL:
        if label == event_label:
            return var
    return "tmax"


def _render_rain_toggle(var: str) -> bool:
    """Show the rain correction toggle for rain events; otherwise reuse the stored choice."""
    if "rain_bias_corrected" not in st.session_state:
        st.session_state.rain_bias_corrected = True
    return render_rain_toggle() if var == "rain" else st.session_state.rain_bias_corrected


def _load_event_view(data: Dict[str, Any], year: int, how_to_count: str, event_label: str, apply_rain_scale: bool) -> EventView:
    """Count the event days for the chosen settings and bundle the results."""
    calc = compute_event_matrix(
        year=year,
        how_to_count=how_to_count,
        event_label=event_label,
        data=data,
        apply_rain_scale=apply_rain_scale,
    )
    end_dt = calc["dates_yr"][-1] if calc["dates_yr"] else LAST_DATE
    partial_note = f" (January to {end_dt:%d %B} only)" if (year == PARTIAL_YEAR and not (end_dt.month == 12 and end_dt.day == 31)) else ""
    return EventView(
        year=year,
        how_to_count=how_to_count,
        event_label=event_label,
        var=calc["var"],
        partial_note=partial_note,
        dates=calc["dates_yr"],
        months=calc["months_yr"],
        districts=data["districts"],
        taluka_meta=data["taluka_meta_df"],
        ev_ac=calc["dist_event_ac"],
        ev_fc=calc["dist_event_fc"],
        val_ac=calc["dist_ac_yr"],
        val_fc=calc["dist_fc_yr"],
        day_counts=calc["dist_day_counts"],
        taluka_day_counts=calc["taluka_day_counts"],
    )


def _summary_sentence(v: EventView) -> str:
    """Write the one-paragraph statewide summary shown above the map."""
    total_area_days = int(v.ev_ac.sum())
    rain_2026_note = " 2026 data is preliminary; some very heavy rain amounts may be overstated." if (v.year == PARTIAL_YEAR and v.var == "rain") else ""
    if total_area_days == 0:
        return f"No {v.event_label} were recorded in {v.year}{v.partial_note} at this level.{rain_2026_note}"
    if v.how_to_count == "Fixed limits" and total_area_days < FEW_EVENT_DAYS:
        return f"Only {total_area_days} such days were recorded in {v.year}{v.partial_note}; this level is rare in area averages.{rain_2026_note}"

    most_idx = int(np.argmax(v.day_counts))
    streaks = [find_longest_streak(v.ev_ac[:, j]) for j in range(len(v.districts))]
    streak_idx = int(np.argmax(streaks))
    return (
        f"In {v.year}{v.partial_note}, {total_area_days} area-days with {v.event_label} across Maharashtra. "
        f"Most affected: {v.districts[most_idx].title()} ({int(v.day_counts[most_idx])} days). "
        f"Longest run: {streaks[streak_idx]} days in a row in {v.districts[streak_idx].title()}.{rain_2026_note}"
    )


def _district_index(v: EventView, name: str) -> int:
    """Return the column of a district, or 0 if the name is unknown."""
    return v.districts.index(name) if name in v.districts else 0


def _map_counts(v: EventView, loaded: str) -> Dict[str, int]:
    """Event days per district (statewide view) or per taluka (district view) for the map."""
    if loaded == ALL_REGION:
        return {d: int(v.day_counts[i]) for i, d in enumerate(v.districts)}
    talukas = v.taluka_meta[v.taluka_meta["district"] == loaded]
    return {row["taluka"]: int(v.taluka_day_counts[idx]) for idx, row in talukas.iterrows()}


def _catch_counts(v: EventView, loaded: str) -> Dict[str, int]:
    """Count caught, missed and falsely alarmed days, plus a 'same as yesterday' guess for comparison."""
    if loaded == ALL_REGION:
        ev_ac, ev_fc = v.ev_ac, v.ev_fc
    else:
        d_idx = _district_index(v, loaded)
        ev_ac, ev_fc = v.ev_ac[:, d_idx:d_idx + 1], v.ev_fc[:, d_idx:d_idx + 1]
    yesterday_guess = np.zeros_like(ev_ac, dtype=bool)
    yesterday_guess[1:] = ev_ac[:-1]
    return {
        "caught": int(np.sum(ev_ac & ev_fc)),
        "missed": int(np.sum(ev_ac & (~ev_fc))),
        "false_alarms": int(np.sum((~ev_ac) & ev_fc)),
        "guess_caught": int(np.sum(ev_ac & yesterday_guess)),
        "guess_false_alarms": int(np.sum((~ev_ac) & yesterday_guess)),
    }


def _render_count_metrics(counts: Dict[str, int]) -> None:
    """Show the caught, missed and false alarm counts as three metrics."""
    col_caught, col_missed, col_false = st.columns(3)
    col_caught.metric("Caught", counts["caught"], help="Event days that happened and the forecast flagged. Statewide, each district counts separately.")
    col_missed.metric("Missed", counts["missed"], help="Event days that happened but the forecast did not flag.")
    col_false.metric("False alarms", counts["false_alarms"], help="Days the forecast flagged as events that did not happen.")


def _render_map(v: EventView, geojson: Dict[str, Any], loaded: str) -> None:
    """Draw the event-day map for the loaded region."""
    with map_slot("extreme"):
        with st.spinner("Drawing map..."):
            m = build_extremes_folium_map(
                counts_dict=_map_counts(v, loaded),
                districts_geojson=geojson,
                selected_district=loaded,
            )
        st_folium(m, width="stretch", height=MAP_HEIGHT, key="extreme_map", returned_objects=[])


def _render_charts(v: EventView, loaded: str) -> None:
    """Show the monthly bar chart and the district calendar side by side."""
    st.divider()
    col_monthly, col_calendar = st.columns(2)
    with col_monthly:
        if loaded == ALL_REGION:
            render_monthly_barchart(v.year, v.months, v.ev_ac.sum(axis=1), ALL_REGION)
        else:
            render_monthly_barchart(v.year, v.months, v.ev_ac[:, _district_index(v, loaded)], loaded.title())
    with col_calendar:
        if loaded == ALL_REGION:
            _render_calendar_picker(v)
        else:
            d_idx = _district_index(v, loaded)
            render_district_calendar_heatmap(v.year, loaded, v.dates, v.ev_ac[:, d_idx], v.val_ac[:, d_idx], v.var)


# Own fragment, so changing the district redraws only this calendar
@st.fragment
def _render_calendar_picker(v: EventView) -> None:
    """Let the user pick a district for the calendar; it starts on the most affected one."""
    most_idx = int(np.argmax(v.day_counts))
    cal_dist = st.selectbox(
        "District calendar",
        options=[d.title() for d in v.districts],
        index=most_idx,
        key="extreme_cal_dist_select",
        help="The district whose event days are marked on the calendar.",
    )
    c_idx = v.districts.index(cal_dist.upper()) if cal_dist.upper() in v.districts else most_idx
    render_district_calendar_heatmap(v.year, cal_dist, v.dates, v.ev_ac[:, c_idx], v.val_ac[:, c_idx], v.var)


def _render_catch_text(v: EventView, counts: Dict[str, int]) -> None:
    """Explain in words how many event days the forecast caught, next to a 'same as yesterday' guess."""
    caught, false_alarms = counts["caught"], counts["false_alarms"]
    total = caught + counts["missed"]
    if total == 0:
        st.write(f"There were no {v.event_label} to catch in {v.year}{v.partial_note}.")
    elif total < FEW_EVENT_DAYS:
        st.write(
            f"Too few {v.event_label} to judge how well the forecast caught them{v.partial_note}. "
            f"The forecast flagged {caught} caught and {false_alarms} false alarms."
        )
        st.write(f"Too few {v.event_label} to judge how well a 'same as yesterday' guess would have done{v.partial_note}.")
    else:
        st.write(
            f"Of {total} {v.event_label}{v.partial_note}, the forecast flagged {caught} "
            f"({caught / total * 100.0:.0f}%). It also flagged {false_alarms} days that did not happen."
        )
        st.write(
            f"A simple 'same as yesterday' guess would have flagged {counts['guess_caught']} of them "
            f"({counts['guess_caught'] / total * 100.0:.0f}%) but raised {counts['guess_false_alarms']} false alarms."
        )


def _add_timeline_markers(fig: go.Figure, v: EventView, mask: np.ndarray, idx: int, name: str, label: str, marker: Dict[str, Any]) -> None:
    """Add one trace of event markers (one dot per day in `mask`) to the timeline."""
    if not np.any(mask):
        return
    unit = v.unit
    fig.add_trace(go.Scatter(
        x=[v.dates[i] for i in np.where(mask)[0]],
        y=[1] * int(mask.sum()),
        mode="markers",
        name=name,
        marker=marker,
        customdata=np.column_stack([v.val_fc[:, idx][mask], v.val_ac[:, idx][mask]]),
        hovertemplate="<b>%{x|%d %b %Y}</b><br>Forecast: %{customdata[0]:.1f} " + unit + "<br>Actual: %{customdata[1]:.1f} " + unit + f"<extra>{label}</extra>",
    ))


def _timeline_figure(v: EventView, area_name: str, idx: int) -> go.Figure:
    """Build the caught / missed / false alarm timeline for one district."""
    ac_ev, fc_ev = v.ev_ac[:, idx], v.ev_fc[:, idx]
    caught, missed, false_alarm = ac_ev & fc_ev, ac_ev & (~fc_ev), (~ac_ev) & fc_ev
    fig = go.Figure()
    _add_timeline_markers(fig, v, caught, idx, "Caught (actual & forecast)", "Caught",
                          dict(symbol="star", size=13, color="#2ca02c", line=dict(width=1.5, color="#1b631b")))
    _add_timeline_markers(fig, v, missed, idx, "Missed (actual only)", "Missed",
                          dict(symbol="circle", size=10, color="#d95f02"))
    _add_timeline_markers(fig, v, false_alarm, idx, "False alarm (forecast only)", "False alarm",
                          dict(symbol="circle-open", size=10, color="#1f77b4", line=dict(width=2, color="#1f77b4")))
    if not (np.any(caught) or np.any(missed) or np.any(false_alarm)):
        # An empty year still needs a line so the axis shows
        fig.add_trace(go.Scatter(
            x=[v.dates[0], v.dates[-1]],
            y=[1, 1],
            mode="lines",
            line=dict(dash="dot", color="#d1d5db"),
            hoverinfo="skip",
            showlegend=False,
        ))
    fig.update_layout(
        title=f"Event timeline — {area_name} ({v.year})",
        height=CHART_HEIGHTS["timeline"],
        margin=dict(l=40, r=20, t=35, b=25),
        yaxis=dict(showticklabels=False, showgrid=False, zeroline=False, range=[0.5, 1.5]),
        xaxis=dict(showgrid=True, zeroline=False),
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="closest",
    )
    return fig


# Own fragment, so changing the timeline area does not rebuild the map
@st.fragment
def _render_timeline(v: EventView, loaded: str) -> None:
    """Show the timeline for the loaded district, or let the user pick one when viewing the whole state."""
    if loaded == ALL_REGION:
        default_idx = int(np.argmax(v.day_counts))
        area_name = st.selectbox(
            "Area timeline",
            options=[d.title() for d in v.districts],
            index=default_idx,
            key="extreme_verification_timeline_select",
            help="The district to show caught, missed and false alarm days for.",
        )
        idx = v.districts.index(area_name.upper()) if area_name.upper() in v.districts else default_idx
    else:
        idx = _district_index(v, loaded)
        area_name = loaded.title()
    with chart_slot("timeline"):
        show_plotly(_timeline_figure(v, area_name, idx))


@st.fragment
def _render_map_and_charts(v: EventView, geojson: Dict[str, Any], summary_sentence: str) -> None:
    """Counts first, then the map, the charts and the folded-away detail."""
    loaded = st.session_state.extreme_loaded_district
    counts = _catch_counts(v, loaded)
    _render_count_metrics(counts)
    st.info(summary_sentence)
    _render_map(v, geojson, loaded)
    _render_charts(v, loaded)
    with st.expander("Did the forecast catch these days?"):
        _render_catch_text(v, counts)
        _render_timeline(v, loaded)
        st.caption("Based on the forecast made from the day before; judged against ERA5-Land values, not station records.")


def render_extreme_events_tab(apply_rain_scale: Optional[bool] = None) -> None:
    """Render the Extreme Events tab. The sidebar toggle decides rain correction, so the argument is unused."""
    geojson = load_geojson()
    with st.spinner("Loading extreme events..."):
        data = get_extreme_events_data()
    year, how_to_count, event_label, apply_rain_scale = _render_sidebar_controls()
    view = _load_event_view(data, year, how_to_count, event_label, apply_rain_scale)
    _render_map_and_charts(view, geojson, _summary_sentence(view))
