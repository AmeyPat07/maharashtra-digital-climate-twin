"""Opening scene shown once per session: a rising sun, drifting clouds, rain and a growing sprout.

Reads no bundle data files.
Provides `show_intro_once()` and `mark_app_ready()`.
Called by `app.py`.
Pure CSS and inline SVG, no scripts. Two stacked layers give "at least 4 s, and until the page is ready":
the scene fades at a fixed time, and a plain veil behind it stays until `mark_app_ready()` adds a marker.
"""

# ---- Imports ----
import streamlit as st

# ---- Constants ----
SCENE_SECONDS = 4.0  # how long the scene plays before it starts to fade
FADE_SECONDS = 0.5
REDUCED_SECONDS = 0.6  # shorter hold when the visitor prefers less motion
TITLE = "Maharashtra Climate Twin"
TAGLINE = "Simulating Maharashtra's climate, district by district"

INTRO_CSS = """
<style>
/* The scene and its helper elements never take space in the page flow */
[data-testid="stElementContainer"]:has(.intro-overlay), [data-testid="stLayoutWrapper"]:has(> .st-key-intro_skip) { position: absolute !important; width: 0; height: 0; margin: 0; padding: 0; }
[data-testid="stElementContainer"]:has(.intro-marker) { display: none !important; }

.intro-overlay, .intro-veil {
    position: fixed;
    inset: 0;
    background: var(--bg);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    gap: 0.4rem;
    padding: 1rem;
    box-sizing: border-box;
}
.intro-veil { z-index: 2147483000; }
.intro-overlay {
    z-index: 2147483001;
    animation: intro-fade @@fade@@s ease @@scene@@s forwards;
}
.stApp:has(.intro-marker) .intro-veil { display: none; }

.intro-scene { width: min(86vw, 620px); height: auto; clip-path: inset(0 round 28px); margin-bottom: 0.6rem; }
.stApp .intro-overlay .intro-title, .stApp .intro-veil .intro-title {
    font-family: 'Nunito', ui-rounded, 'Segoe UI', system-ui, sans-serif;
    font-size: clamp(1.7rem, 6vw, 2.8rem) !important;
    font-weight: 800;
    line-height: 1.15;
    color: var(--ink) !important;
    margin: 0;
    animation: intro-rise 0.9s ease 2.2s both;
}
.stApp .intro-overlay .intro-tagline, .stApp .intro-veil .intro-tagline {
    font-family: 'Nunito', ui-rounded, 'Segoe UI', system-ui, sans-serif;
    font-size: clamp(0.95rem, 3vw, 1.15rem) !important;
    color: var(--muted) !important;
    margin: 0;
    animation: intro-rise 0.9s ease 2.8s both;
}
/* The veil is the finished picture, standing still, so the scene fades into it without a visible change */
.intro-veil * { animation: none !important; }
.intro-veil .intro-stem { stroke-dashoffset: 0; }
.intro-veil .intro-leaf { transform: scale(1); }

/* Everything in the picture starts hidden or low and settles into place */
.intro-sun { animation: intro-sunrise 2.4s cubic-bezier(.25,.6,.25,1) both; }
.intro-rays { transform-box: fill-box; transform-origin: center; animation: intro-spin 20s linear infinite; }
.intro-cloud { animation: intro-fadein 1.2s ease both, intro-drift 8s ease-in-out infinite alternate; }
.intro-cloud.c2 { animation-delay: 0.4s, 0.4s; }
.intro-cloud.c3 { animation-delay: 0.8s, 0.8s; }
.intro-drop { opacity: 0; animation: intro-rain 1.1s ease-in 2 both; }
.intro-drop.d1 { animation-delay: 1.2s; }
.intro-drop.d2 { animation-delay: 1.6s; }
.intro-drop.d3 { animation-delay: 1.8s; }
.intro-drop.d4 { animation-delay: 1.4s; }
.intro-stem { stroke-dasharray: 60; stroke-dashoffset: 60; animation: intro-grow 1.6s ease-out 1.8s forwards; }
.intro-leaf { transform-box: fill-box; transform-origin: 100% 100%; transform: scale(0); animation: intro-leaf 0.7s cubic-bezier(.3,1.4,.5,1) 3.0s forwards; }
.intro-leaf.right { transform-origin: 0 100%; animation-delay: 3.3s; }

@keyframes intro-sunrise { from { transform: translateY(150px); opacity: 0; } to { transform: translateY(0); opacity: 1; } }
@keyframes intro-spin { to { transform: rotate(360deg); } }
@keyframes intro-fadein { from { opacity: 0; } to { opacity: 1; } }
@keyframes intro-drift { from { transform: translateX(-14px); } to { transform: translateX(14px); } }
@keyframes intro-rain { 0% { opacity: 0; transform: translateY(0); } 15% { opacity: 0.9; } 100% { opacity: 0; transform: translateY(125px); } }
@keyframes intro-grow { to { stroke-dashoffset: 0; } }
@keyframes intro-leaf { to { transform: scale(1); } }
@keyframes intro-rise { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: translateY(0); } }
@keyframes intro-fade { to { opacity: 0; visibility: hidden; pointer-events: none; } }
@keyframes intro-gone { to { visibility: hidden; pointer-events: none; } }

/* Skip: one invisible button over the whole screen (click anywhere), with a small "Skip" label at the bottom */
.st-key-intro_skip {
    position: fixed !important;
    inset: 0;
    z-index: 2147483002;
    animation: intro-gone 0s linear @@gone@@s forwards;
}
.st-key-intro_skip [data-testid="stElementContainer"], .st-key-intro_skip [data-testid="stButton"] { height: 100%; width: 100%; margin: 0; }
.stApp .st-key-intro_skip button[data-testid^="stBaseButton-"] {
    width: 100%; height: 100%;
    background: transparent !important;
    border: 0 !important;
    border-radius: 0 !important;
    box-shadow: none !important;
    transform: none !important;
    filter: none !important;
    align-items: flex-end;
    justify-content: center;
    padding-bottom: 1.4rem;
    cursor: pointer;
}
.stApp .st-key-intro_skip button p { font-size: 0.95rem; color: var(--muted) !important; letter-spacing: 0.04em; }

/* Less motion: a still title, and a shorter hold */
@media (prefers-reduced-motion: reduce) {
    .intro-scene { display: none; }
    .intro-overlay { animation-delay: @@reduced@@s; }
    .st-key-intro_skip { animation-delay: @@reduced_gone@@s; }
    .stApp .intro-title, .stApp .intro-tagline { animation: none; }
}
</style>
"""
for _name, _value in {
    "fade": FADE_SECONDS,
    "scene": SCENE_SECONDS,
    "gone": SCENE_SECONDS + FADE_SECONDS,
    "reduced_gone": REDUCED_SECONDS + FADE_SECONDS,
    "reduced": REDUCED_SECONDS,
}.items():
    INTRO_CSS = INTRO_CSS.replace(f"@@{_name}@@", str(_value))

# Original artwork, drawn here: hills, sun, clouds, raindrops and a sprout, in the Cozy colours
SCENE_SVG = """
<svg class="intro-scene" viewBox="0 0 800 420" role="img" aria-label="A sun rises over green hills while a cloud rains on a small sprout">
  <g class="intro-sun">
    <circle cx="600" cy="200" r="72" fill="#F2B84B" opacity="0.22"/>
    <g class="intro-rays" stroke="#F2B84B" stroke-width="7" stroke-linecap="round">
      <path d="M600 138v-18M600 262v18M538 200h-18M662 200h18M556 156l-13-13M644 244l13 13M556 244l-13 13M644 156l13-13"/>
    </g>
    <circle cx="600" cy="200" r="40" fill="#F2B84B"/>
  </g>
  <g class="intro-cloud c1"><g fill="#FFFCF0" stroke="#E4DDC2" stroke-width="3">
    <circle cx="140" cy="86" r="20"/><circle cx="172" cy="76" r="26"/><circle cx="204" cy="88" r="20"/><rect x="140" y="86" width="64" height="20" rx="10" stroke="none"/>
  </g></g>
  <g class="intro-cloud c2"><g fill="#FFFCF0" stroke="#E4DDC2" stroke-width="3">
    <circle cx="610" cy="84" r="16"/><circle cx="636" cy="76" r="21"/><circle cx="660" cy="86" r="16"/><rect x="610" y="84" width="50" height="16" rx="8" stroke="none"/>
  </g></g>
  <g class="intro-cloud c3"><g fill="#FFFCF0" stroke="#E4DDC2" stroke-width="3">
    <circle cx="280" cy="128" r="26"/><circle cx="322" cy="112" r="34"/><circle cx="368" cy="128" r="26"/><rect x="280" y="128" width="88" height="26" rx="13" stroke="none"/>
  </g></g>
  <path d="M0 300 Q200 235 400 290 T800 270 V420 H0Z" fill="#CFE5C2"/>
  <path d="M0 350 Q250 300 520 345 T800 335 V420 H0Z" fill="#9CC98F"/>
  <path d="M0 392 Q300 360 800 385 V420 H0Z" fill="#6FA66A"/>
  <g fill="#6BA7C9">
    <path class="intro-drop d1" d="M300 170c0 0-6 9-6 13a6 6 0 0012 0c0-4-6-13-6-13z"/>
    <path class="intro-drop d4" d="M322 176c0 0-6 9-6 13a6 6 0 0012 0c0-4-6-13-6-13z"/>
    <path class="intro-drop d2" d="M344 170c0 0-6 9-6 13a6 6 0 0012 0c0-4-6-13-6-13z"/>
    <path class="intro-drop d3" d="M366 176c0 0-6 9-6 13a6 6 0 0012 0c0-4-6-13-6-13z"/>
  </g>
  <path class="intro-stem" d="M333 340C333 322 335 308 333 284" fill="none" stroke="#43813F" stroke-width="6" stroke-linecap="round"/>
  <path class="intro-leaf left" d="M333 302C312 304 296 292 292 276C314 274 330 284 333 302Z" fill="#43813F"/>
  <path class="intro-leaf right" d="M333 296C354 298 370 286 374 270C352 268 336 278 333 296Z" fill="#6FA66A"/>
</svg>
"""

INTRO_HTML = INTRO_CSS + f"""
<div class="intro-veil">{SCENE_SVG}<p class="intro-title">{TITLE}</p><p class="intro-tagline">{TAGLINE}</p></div>
"""
READY_HTML = '<div class="intro-marker"></div>'


# ---- Rendering ----
def show_intro_once() -> None:
    """Show the opening scene the first time the page loads in a session; any click skips it."""
    if st.session_state.get("intro_shown", False):
        return
    st.session_state.intro_shown = True
    st.session_state.intro_pending = True
    st.markdown(INTRO_HTML, unsafe_allow_html=True)
    with st.container(key="intro_skip"):
        # Pressing the button only reruns the script; the scene is not drawn again, so it disappears
        st.button("Skip", key="intro_skip_button")


def mark_app_ready() -> None:
    """Tell the scene the page has finished drawing, so the veil behind it can go."""
    if st.session_state.pop("intro_pending", False):
        st.markdown(READY_HTML, unsafe_allow_html=True)

