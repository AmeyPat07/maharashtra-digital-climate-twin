"""Global custom CSS injection for the dashboard application.

Reads no bundle data files directly.
Provides `CHART_HEIGHTS`, `map_slot()` and `chart_slot()`, which keep a fixed space for maps and
charts so the page does not jump while they load, and `inject_custom_css()`, which injects the styling
in the Cozy look (typography, header chrome, sidebar, buttons, map containers, dialogs).
All colours come from CSS variables set from `theme.py`, so the whole look can be edited in one place.
Called by `app.py` at the very beginning of UI rendering.
"""

# ---- Imports ----
import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from dashboard.common.theme import COLOURS

# ---- Constants ----
MAP_HEIGHT = 720
# Pixel height of each chart. The same number sizes the chart and the space kept for it.
CHART_HEIGHTS = {
    "forecast": 340,
    "monthly": 260,
    "calendar": 200,
    "timeline": 160,
    "scores": 280,
    "steps": 340,
}


# ---- Rendering ----
BASE_CSS = """
/* ── Global base font bump & root cream background ── */
html, body, .stApp, [class*="css"] {
    font-size: 17px !important;
    background-color: var(--bg) !important;
}

/* ── Page chrome & Hide Deploy button ── */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
.stDeployButton, [data-testid="stAppDeployButton"] {
    display: none !important;
}

/* Ensure the native header and toolbar are positioned cleanly without blocking content,
   while keeping the expand/collapse sidebar button fully visible and clickable */
[data-testid="stHeader"] {
    background: transparent !important;
    z-index: 1000001 !important;
    pointer-events: none !important;
}
[data-testid="stHeader"] button, [data-testid="stHeader"] a {
    pointer-events: auto !important;
}
[data-testid="stToolbar"] {
    background: transparent !important;
    pointer-events: none !important;
}
[data-testid="stToolbar"] button {
    pointer-events: auto !important;
}
[data-testid="stExpandSidebarButton"], [data-testid="stSidebarCollapseButton"] {
    visibility: visible !important;
    display: inline-flex !important;
    background: var(--bg) !important;
    border: 1.5px solid var(--ink) !important;
    border-radius: var(--radius) !important;
    box-shadow: 0 2px 6px rgba(0,0,0,0.15) !important;
    color: var(--ink) !important;
    pointer-events: auto !important;
}
[data-testid="stHeader"] button {
    background: var(--bg) !important;
    border: 1px solid var(--line) !important;
    border-radius: var(--radius) !important;
    box-shadow: 0 2px 6px rgba(0,0,0,0.1) !important;
}

.block-container {
    /* Push content right to the top to sit flush with browser chrome.
       The mode bar will sit here. */
    padding-top: 12px !important;
    padding-bottom: 24px !important;
    padding-left: 24px !important;
    padding-right: 24px !important;
    max-width: 100% !important;
}

/* ── Mode Switcher Buttons ── */
/* Target the container by its key while raising its z-index
   above the transparent full-width header so it remains clickable */
[class*="st-key-mode_switcher"] {
    margin-left: 40px !important;
    position: relative;
    z-index: 1000005 !important;
}

button[kind="primary"] {
    background: var(--btn-face) !important;
    color: var(--on-accent) !important;
    border: 2px solid var(--btn-face) !important;
    border-radius: var(--radius) !important;
    font-weight: 700 !important;
}
button[kind="secondary"] {
    background: var(--bg) !important;
    color: var(--ink) !important;
    border: 2px solid var(--btn-line) !important;
    border-radius: var(--radius) !important;
    box-shadow: var(--shadow) !important;
}

/* ── Raised buttons ──
   A darker bottom edge gives a soft 3D look. Hover lifts the button; pressing moves it down
   and shrinks the edge. Colours come from the variables, so contrast is set there. */
.stApp [data-testid^="stBaseButton-"]:not([data-testid="stBaseButton-header"]):not([data-testid="stBaseButton-headerNoPadding"]):not([data-testid="stBaseButton-minimal"]) {
    box-shadow: 0 4px 0 var(--btn-edge), 0 6px 10px rgba(0, 0, 0, 0.12) !important;
    transform: translateY(0);
    transition: transform 0.12s ease, box-shadow 0.12s ease, filter 0.12s ease;
}
.stApp [data-testid^="stBaseButton-"]:not([data-testid="stBaseButton-header"]):not([data-testid="stBaseButton-headerNoPadding"]):not([data-testid="stBaseButton-minimal"]):hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 0 var(--btn-edge), 0 9px 14px rgba(0, 0, 0, 0.16) !important;
    filter: brightness(1.02);
}
.stApp [data-testid^="stBaseButton-"]:not([data-testid="stBaseButton-header"]):not([data-testid="stBaseButton-headerNoPadding"]):not([data-testid="stBaseButton-minimal"]):active {
    transform: translateY(3px);
    box-shadow: 0 1px 0 var(--btn-edge), 0 2px 4px rgba(0, 0, 0, 0.12) !important;
}
/* Filled buttons keep their face colour on hover so the text contrast stays at its checked value */
.stApp [data-testid="stBaseButton-primary"]:hover, .stApp [data-testid="stBaseButton-primaryFormSubmit"]:hover { filter: none !important; }
.stApp button:focus-visible, .stApp summary:focus-visible, .stApp [role="radio"]:focus-visible {
    outline: 3px solid var(--focus) !important;
    outline-offset: 3px !important;
}
@media (prefers-reduced-motion: reduce) {
    .stApp [data-testid^="stBaseButton-"] { transition: none !important; }
    .stApp [data-testid^="stBaseButton-"]:hover, .stApp [data-testid^="stBaseButton-"]:active { transform: none !important; }
}

/* ── Map card ─────────────────────────────────────────────────────────────
   The card wraps the map iframe. Its height comes from the iframe, so the map, its rounded corners
   and the attribution always end inside the border. --map-h fits the map to the window:
   window height minus the space the mode bar, metrics and card padding use.
─────────────────────────────────────────────────────────────────────────── */
:root {
    --map-above: 250px;
    --map-h: clamp(360px, calc(100vh - var(--map-above)), 1100px);
}
div:has(> iframe), .map-card-placeholder {
    background: var(--bg) !important;
    border: 2px solid var(--ink) !important;
    border-radius: var(--map-radius) !important;
    padding: 8px !important;
    box-shadow: 0 4px 16px rgba(0, 0, 0, 0.15) !important;
    box-sizing: border-box !important;
    margin-top: 4px !important;
    height: auto !important;
    overflow: hidden !important;
    width: 100% !important;
    z-index: 10;
}
div:has(> iframe) > iframe {
    display: block !important;
    border-radius: calc(var(--map-radius) - 6px) !important;
    height: var(--map-h) !important;
    width: 100% !important;
}

/* ── Compact summary rows ── */
[data-testid="stMain"] [data-testid="stVerticalBlock"] { gap: 0.55rem; }
[data-testid="stMain"] [data-testid="stMetric"] { padding: 0; }
[data-testid="stMain"] [data-testid="stMetricLabel"] { font-size: 0.85rem; }
[data-testid="stMain"] [data-testid="stMetricValue"] { font-size: 1.7rem; line-height: 1.15; }
[data-testid="stMain"] [data-testid="stAlertContainer"] { padding: 0.45rem 0.8rem; }
[data-testid="stMain"] [data-testid="stCaptionContainer"] { line-height: 1.3; }

/* ── Narrow screens: three metrics per row and two mode buttons per row, so the map starts higher ── */
@media (max-width: 640px) {
    [data-testid="stMain"] [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(3)):not(:has(> [data-testid="stColumn"]:nth-child(4))) > [data-testid="stColumn"] {
        min-width: calc(33% - 0.6rem) !important;
        flex: 1 1 calc(33% - 0.6rem) !important;
    }
    [data-testid="stMain"] [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"]:nth-child(4)) > [data-testid="stColumn"] {
        min-width: calc(50% - 0.6rem) !important;
        flex: 1 1 calc(50% - 0.6rem) !important;
    }
    [data-testid="stMain"] [data-testid="stMetricValue"] { font-size: 1.35rem; }
    :root { --map-above: 310px; }
    [class*="st-key-map_slot_extreme"] { --map-h: clamp(360px, calc(100vh - 380px), 1100px); }
    .block-container { padding-left: 12px !important; padding-right: 12px !important; }
    [class*="st-key-mode_switcher"] { margin-left: 0 !important; }
}

/* ── Reserved space ── */
/* Map card height plus padding, border and margin, so nothing moves when the map appears */
[class*="st-key-map_slot_"] {
    position: relative;
    min-height: calc(var(--map-h) + 24px);
}
/* Extreme Events has an extra banner above the map */
[class*="st-key-map_slot_extreme"] { --map-h: clamp(360px, calc(100vh - 300px), 1100px); }

/* Float spinners over the reserved space so they do not push the map or chart down */
[class*="st-key-chart_slot_"] {
    position: relative;
}
[class*="st-key-map_slot_"] [data-testid="stElementContainer"]:has([data-testid="stSpinner"]),
[class*="st-key-chart_slot_"] [data-testid="stElementContainer"]:has([data-testid="stSpinner"]) {
    position: absolute !important;
    top: 20px;
    left: 70px;
    width: auto !important;
    z-index: 20;
}

/* ── Softer reruns ── */
/* Streamlit fades old content while it recalculates; keep it almost fully visible instead */
[data-testid="stElementContainer"][data-stale="true"] {
    opacity: 0.92 !important;
    transition: opacity 0.2s ease-in !important;
}

/* Ring spinner centred over a map or chart while Streamlit marks it stale (rerunning).
   Limited to the map and chart slots: on small widgets it would sit on top of their text.
   It is a pseudo-element, so it adds no layout, and it ignores clicks. */
:is([class*="st-key-map_slot_"], [class*="st-key-chart_slot_"])
    [data-testid="stElementContainer"][data-stale="true"]:not(:has([data-testid="stSpinner"]))::after {
    content: "";
    position: absolute;
    top: 50%;
    left: 50%;
    width: 30px;
    height: 30px;
    margin: -15px 0 0 -15px;
    box-sizing: border-box;
    border: 4px solid var(--ring);
    border-top-color: var(--ink);
    border-radius: 50%;
    /* Cream disc behind the ring so it stays visible over map colours */
    background: var(--bg);
    box-shadow: 0 0 0 7px var(--bg), 0 2px 8px rgba(0, 0, 0, 0.3);
    animation: twin-ring-spin 0.8s linear infinite;
    pointer-events: none;
    z-index: 30;
}
@keyframes twin-ring-spin {
    to { transform: rotate(360deg); }
}
@media (prefers-reduced-motion: reduce) {
    :is([class*="st-key-map_slot_"], [class*="st-key-chart_slot_"])
        [data-testid="stElementContainer"][data-stale="true"]:not(:has([data-testid="stSpinner"]))::after {
        animation: none;
    }
}

/* ── One box for messages ──
   Streamlit draws an outer wrapper and an inner tinted box; keep only the inner one. */
[data-testid="stAlert"] { background: transparent !important; padding: 0 !important; border-radius: 0 !important; }
[data-testid="stAlertContainer"] { border-radius: var(--input-radius) !important; }
/* The date line sits in a single pill the same height as the inputs */
[data-testid="stSidebar"] [data-testid="stAlertContainer"] {
    box-sizing: border-box;
    min-height: 43px;
    display: flex;
    align-items: center;
    padding: 0.3rem 0.8rem;
}

/* ── Compact sidebar ── */
[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding: 1rem 0.6rem 0.5rem; }
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.4rem; }
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] { min-height: 0; margin-bottom: 0; }
[data-testid="stSidebar"] [data-testid="stRadio"] [role="radiogroup"] { gap: 0.1rem; }

[data-testid="stSidebar"] [data-testid="stForm"] { border: 0; padding: 0; }
[data-testid="stSidebar"] [data-testid="stExpander"] summary { padding: 0.4rem 0.75rem; }
[class*="st-key-card_"] { padding: 0.6rem 0.8rem !important; }

/* ── Sidebar Cards ── */
[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] {
    border: 1px solid var(--line) !important;
    border-radius: var(--card-radius) !important;
    background: var(--card) !important;
    padding: 0px !important;
    margin-bottom: 12px !important;
}

/* ── Reset margin for stVerticalBlock inside the wrapper so padding looks even ── */
[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] > div {
    padding: 12px !important;
}

/* ── Custom Dialog Styling ── */
div[data-testid="stDialog"] > div {
    max-width: min(1100px, 90vw) !important;
    width: min(1100px, 90vw) !important;
    max-height: 85vh !important;
    overflow-y: auto !important;
}
"""

# Widgets that Streamlit colours itself, recoloured from the CSS variables.
WIDGET_CSS = """
.stApp { color: var(--ink); }
[data-testid="stSidebar"], [data-testid="stSidebar"] > div:first-child { background: var(--panel) !important; }
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6, .stApp p, .stApp li, .stApp label,
[data-testid="stMarkdownContainer"], [data-testid="stMetricValue"], [data-testid="stMetricLabel"],
[data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p, [data-testid="stExpander"] summary,
[data-testid="stExpander"] summary p, [data-testid="stRadio"] label p, [data-testid="stToggle"] label p {
    color: var(--ink) !important;
}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--muted) !important; }
button[kind="primary"] p, button[kind="primary"] span { color: var(--on-accent) !important; }
button[kind="secondary"] p, button[kind="secondary"] span { color: var(--ink) !important; }
[data-testid="stSidebarCollapseButton"] *, [data-testid="stExpandSidebarButton"] *, [data-testid="stHeader"] button * {
    color: var(--ink) !important;
}
hr { border-color: var(--line) !important; }

/* Form submit buttons (Load) and help icons */
[data-testid="stBaseButton-primaryFormSubmit"] {
    background: var(--btn-face) !important;
    border: 2px solid var(--btn-face) !important;
    border-radius: var(--radius) !important;
    font-weight: 700 !important;
}
.stApp [data-testid="stBaseButton-primaryFormSubmit"] * { color: var(--on-accent) !important; }
[data-testid="stTooltipIcon"] button, [data-testid="stTooltipIcon"] svg { color: var(--muted) !important; stroke: var(--muted) !important; }
[data-testid="stMetricDelta"] svg { fill: currentColor !important; color: inherit !important; }

/* Inputs, menus and pop-ups. Dropdowns, the date box and the Region box share one radius. */
[data-testid="stSelectbox"] [role="group"], [data-testid="stDateInputField"], [data-testid="stDateInput"] [role="group"] {
    border-radius: var(--input-radius) !important;
}
[data-baseweb="popover"] > div, [data-baseweb="menu"] { border-radius: var(--input-radius) !important; }
[data-testid="stSelectbox"] [role="group"], [data-testid="stDateInputField"], [data-testid="stDateInput"] [role="group"] {
    background-color: var(--input) !important;
    border-color: var(--line) !important;
}
[data-testid="stSelectbox"] input, [data-testid="stDateInput"] input, [data-testid="stDateInputField"] * {
    color: var(--ink) !important;
    background-color: transparent !important;
    -webkit-text-fill-color: var(--ink) !important;
}
[data-testid="stSelectbox"] [role="group"] svg, [data-testid="stDateInput"] [role="group"] svg { color: var(--ink) !important; fill: var(--ink) !important; }
[data-baseweb="popover"] > div, [data-baseweb="menu"], [data-baseweb="calendar"],
[data-testid="stPopoverBody"], [role="listbox"], [data-testid="stSelectboxVirtualDropdown"] {
    background: var(--card) !important;
    color: var(--ink) !important;
}
[role="listbox"] *, [role="option"], [data-baseweb="popover"] li, [data-baseweb="popover"] li *, [data-baseweb="calendar"] *,
[data-testid="stPopoverBody"] * { color: var(--ink) !important; }
[data-baseweb="calendar"] * { background-color: transparent !important; }
[role="option"][data-focused="true"], [role="option"][aria-selected="true"], [data-baseweb="popover"] li:hover {
    background: var(--panel) !important;
}
[data-testid="stTooltipContent"], [data-baseweb="tooltip"] [role="tooltip"] > div {
    background: var(--card) !important;
    color: var(--ink) !important;
    border: 1px solid var(--line);
}
[data-testid="stTooltipContent"] * { color: var(--ink) !important; }

/* Cards, messages and dialogs */
[class*="st-key-card_"] { background: var(--card) !important; border-color: var(--line) !important; border-radius: var(--card-radius) !important; }
[data-testid="stExpander"] details { background: var(--card) !important; border-color: var(--line) !important; border-radius: var(--card-radius) !important; }
[data-testid="stAlertContainer"] { background: var(--info-bg) !important; }
[data-testid="stAlert"] * { color: var(--info-ink) !important; }
div[data-testid="stDialog"] > div { background: var(--bg) !important; border-radius: var(--card-radius) !important; }
[data-testid="stMetric"] { color: var(--ink); }
[class*="st-key-card_"], [data-testid="stExpander"] details { box-shadow: var(--shadow); }

/* Toggle switches */
[data-testid="stCheckbox"] label > div:first-of-type { background-color: var(--line) !important; }
[data-testid="stCheckbox"] label > div:first-of-type > div { background-color: var(--ink) !important; }
[data-testid="stCheckbox"][data-selected="true"] label > div:first-of-type { background-color: var(--accent) !important; }
[data-testid="stCheckbox"][data-selected="true"] label > div:first-of-type > div { background-color: var(--on-accent) !important; }

/* Radio buttons use the accent colour */
[data-testid="stRadioOption"] > div > div:first-child {
    background-color: var(--card) !important;
    border: 2px solid var(--ink) !important;
    box-sizing: border-box;
}
[data-testid="stRadioOption"][data-selected="true"] > div > div:first-child {
    background-color: var(--accent) !important;
    border-color: var(--accent) !important;
}
[data-testid="stRadioOption"][data-selected="true"] > div > div:first-child > div { background-color: var(--on-accent) !important; }
"""

# Small hand-drawn heading marks (inline SVG, original artwork), one colour each
def _mark(shape: str, colour: str) -> str:
    """Return a small inline SVG (as a CSS url) for a heading mark."""
    c = colour.replace("#", "%23")
    shapes = {
        "leaf": f"%3Cpath d='M3 21C3 11 9 4 21 3c0 11-7 18-18 18z' fill='{c}'/%3E"
                "%3Cpath d='M4 20L15 9' stroke='%23FFFCF0' stroke-width='1.6' fill='none' stroke-linecap='round'/%3E",
        "sun": f"%3Ccircle cx='12' cy='12' r='5' fill='{c}'/%3E%3Cg stroke='{c}' stroke-width='2' stroke-linecap='round'%3E"
               "%3Cpath d='M12 2v3M12 19v3M2 12h3M19 12h3M4.9 4.9l2.1 2.1M17 17l2.1 2.1M4.9 19.1L7 17M17 7l2.1-2.1'/%3E%3C/g%3E",
    }
    return f"url(\"data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24'%3E{shapes[shape]}%3C/svg%3E\")"


LEAF_COLOUR = "#4C8C4A"
SUN_COLOUR = "#F2B84B"
FONT = "'Nunito', ui-rounded, 'Hiragino Maru Gothic ProN', 'Quicksand', 'Segoe UI', system-ui, sans-serif"
FONT_IMPORT = '@import url("https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800&display=swap");'
FONT_AND_SHAPES_CSS = """
.stApp *:not([data-testid="stIconMaterial"]):not(code):not(pre),
[data-baseweb="popover"] *:not([data-testid="stIconMaterial"]), [role="listbox"] *, [data-testid="stSelectboxVirtualDropdown"] * { font-family: %(font)s !important; }
button { border-radius: 999px !important; }
[data-testid="stMetricValue"] { color: var(--accent) !important; font-weight: 800; }
[data-testid="stSelectbox"] input { font-size: 0.92em; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1::before,
[data-testid="stHeading"] h2::before, [data-testid="stHeading"] h3::before {
    content: "";
    display: inline-block;
    width: 1em;
    height: 1em;
    margin-right: 0.35em;
    vertical-align: -0.12em;
    background: %(h1)s no-repeat center / contain;
}
[data-testid="stHeading"] h2::before, [data-testid="stHeading"] h3::before { background-image: %(h2)s; }
"""


def _soft_css() -> str:
    """Return the rounded-font and heading-mark rules."""
    return FONT_AND_SHAPES_CSS % {"font": FONT, "h1": _mark("leaf", LEAF_COLOUR), "h2": _mark("sun", SUN_COLOUR)}


# ---- Rendering ----
def card(name: str) -> DeltaGenerator:
    """Return a bordered container; the key gives the CSS a class to recolour it."""
    return st.container(border=True, key=f"card_{name}")


def map_slot(name: str) -> DeltaGenerator:
    """Return a container that keeps the full map space free while the map loads."""
    return st.container(key=f"map_slot_{name}")


def chart_slot(name: str) -> DeltaGenerator:
    """Return a container that keeps the chart's space free while the chart loads."""
    return st.container(key=f"chart_slot_{name}")


def _chart_slot_css() -> str:
    """Build one min-height rule per chart from CHART_HEIGHTS."""
    return "\n".join(
        f".st-key-chart_slot_{name} {{ min-height: {px}px; }}" for name, px in CHART_HEIGHTS.items()
    )


def theme_variables() -> str:
    """Return the :root block that defines the colours as CSS variables."""
    c = COLOURS
    pairs = {
        "bg": c["bg"], "panel": c["panel"], "card": c["card"], "ink": c["ink"], "muted": c["muted"],
        "line": c["line"], "accent": c["accent"], "on-accent": c["on_accent"], "input": c["input"],
        "info-bg": c["info_bg"], "info-ink": c["info_ink"], "track": c["track"], "radius": c["radius"],
        "input-radius": c["input_radius"], "card-radius": c["card_radius"], "map-radius": c["map_radius"],
        "shadow": c["shadow"], "btn-line": c["btn_line"], "ring": c["ring"], "btn-edge": c["btn_edge"],
        "btn-face": c["btn_face"], "focus": c["focus"],
    }
    return ":root {\n" + "\n".join(f"    --{key}: {value};" for key, value in pairs.items()) + "\n}\n"


def theme_css() -> str:
    """Return the full stylesheet: font import, variables, layout rules, widget colours, then rounded extras."""
    parts = [FONT_IMPORT, theme_variables(), BASE_CSS, _chart_slot_css(), WIDGET_CSS, _soft_css()]
    return "\n".join(parts)


def inject_custom_css() -> None:
    """Inject the global stylesheet."""
    st.markdown(f"<style>\n{theme_css()}\n</style>", unsafe_allow_html=True)

