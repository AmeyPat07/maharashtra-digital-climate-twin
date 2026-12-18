import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))  # allow running this file directly
import subprocess, sys

cmd = f"{sys.executable} -m tools.regression_check 2>/dev/null"
out = subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout
lines = [l for l in out.splitlines() if not l.startswith("district_summary:") and not l.startswith("taluka_summary:") and not l.startswith("extremes_data:") and not l.startswith("chart_series:") and not l.startswith("--- Timings ---")]
curr = "\n".join(lines).strip()

base = open(__import__("pathlib").Path(__file__).with_name("regression_baseline.txt")).read().strip()
if curr == base:
    print("✓ REGRESSION CHECK PASSED EXACTLY!")
    sys.exit(0)
else:
    print("✗ REGRESSION MISMATCH!")
    import difflib
    print("\n".join(difflib.unified_diff(base.splitlines(), curr.splitlines())))
    sys.exit(1)
