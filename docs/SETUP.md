# Setup

## Requirements

* Python 3.14 (the version the project was developed and tested on). Check with `python3 --version`.
* git, pip.
* The data bundle `ui_ready_bundle/` (see [DATA.md](DATA.md)).
* No GPU needed: the 8 ResUNets run in about 0.2 s on CPU.

## Install

```bash
git clone https://github.com/Kylekad26/Maharashtra-Digital-Climate-Twin.git
cd Maharashtra-Digital-Climate-Twin
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # small CPU build
pip install -r requirements.txt
```

## Add the bundle

Download `ui_ready_bundle.zip` from the [latest release](https://github.com/Kylekad26/Maharashtra-Digital-Climate-Twin/releases/latest)
and unzip it in the project root (Linux/macOS: `curl -L -o ui_ready_bundle.zip https://github.com/Kylekad26/Maharashtra-Digital-Climate-Twin/releases/latest/download/ui_ready_bundle.zip && unzip ui_ready_bundle.zip`).
You should end up with:

```
ui_ready_bundle/model.pt
ui_ready_bundle/model_inference.py
ui_ready_bundle/data/forecast.npy
```

No bundle, or want to build your own? See the [rebuild guide](REBUILD.md).

## Run

```bash
streamlit run app.py
```

Open http://localhost:8501.

## Offline check

```bash
python -m tests.test_bundle_smoke
python -m tools.verify_regression
```

Verifies that the bundle loads and districts aggregate correctly without starting Streamlit.

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: ui_ready_bundle` | The bundle folder is missing or not in the project root (see the release link above) |
| `FileNotFoundError` for `.npy` | Bundle incomplete; re-download |
| Port 8501 in use | `streamlit run app.py --server.port 8502` |
| Map does not render | `pip install -U streamlit-folium folium` |
| Torch install is very large | Install the CPU wheel from pytorch.org |
