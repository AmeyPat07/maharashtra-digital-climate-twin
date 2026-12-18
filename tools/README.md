# Tools

Run from the repository root.

| Command | Purpose |
|---|---|
| `python -m tools.verify_regression` | Check that the dashboard's numbers are unchanged after an edit (compares with `regression_baseline.txt`) |
| `python -m tools.regression_check` | Print the numbers that the check compares |
| `python -m tools.build_boundary_assets` | Rebuild the grid-cell GeoJSON, masks and district/taluka overlap tables from the boundary files |

These need the data bundle in `ui_ready_bundle/`.
