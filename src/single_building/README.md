# Original building analysis

English · [简体中文](README.zh-CN.md) · [Project overview](../../README.md)

From the repository root, run `uv run python main.py original` for the full analysis or select steps with a command such as `uv run python main.py fragility risk`.

| Step | Script | Purpose |
| --- | --- | --- |
| `wall` | `wall_response_analysis.py` | Check the south and west walls independently of the building analysis. |
| `pushover` | `ifc_pushover_analysis.py` | Run gravity and modal analyses, then monotonic and cyclic pushover analyses in X and Y. |
| `calibrate` | `hysteretic_calibration.py` | Calibrate backbone and hysteretic parameters in both directions and derive the DS1–DS4 thresholds. |
| `ida` | `ifc_ida_analysis.py` | Run bidirectional incremental dynamic analysis (IDA) using records selected at 0.4 s. Standalone plots use the `building_original_` prefix. |
| `collapse` | `ifc_collapse_analysis.py` | Fit the collapse fragility curve. |
| `fragility` | `damage_fragility_analysis.py` | Fit fragility curves for each damage state. |
| `risk` | `seismic_risk_analysis.py` | Calculate the mean annual frequency of exceeding each damage state. |

The first calibration requires monotonic and cyclic results in both directions. Enable the corresponding `RUN_MONOTONIC_PUSHOVER_*` and `RUN_CYCLIC_PUSHOVER_*` switches in the pushover script. Set `FORCE_RECOMPUTE=False` to resume IDA.

Results go to `results/single_building/bim/` and plots to `figures/single_building/`. The [retrofit module](../retrofit/README.md) generates the manuscript figures comparing IDA curves and story responses.
