"""Help tooltip text used in more than one place.

Reads no bundle data files directly.
Provides `RAIN_SCALE_HELP`.
Called by `app.py` and `extremes_view.py`.
"""

# ---- Constants ----
RAIN_SCALE_HELP = (
    "Multiplies forecast rain by a fixed factor, because the raw forecast gives too little rain in total. "
    "Totals get closer, but single days can be a little less accurate. Measured rain is not changed."
)
