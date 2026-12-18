# Tests

```bash
python -m tests.test_bundle_smoke
```

Loads the data bundle, converts dates, aggregates districts and compares the live model with the stored forecast, without starting Streamlit.
Run from the repository root; the bundle must be in `ui_ready_bundle/`.
