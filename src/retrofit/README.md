# Retrofit assessment

English · [简体中文](README.zh-CN.md) · [Project overview](../../README.md)

Run `uv run python main.py retrofit` from the repository root. The comparisons require [original building results](../single_building/README.md). Once incremental dynamic analysis (IDA) results are available for both models, run `uv run python main.py rc-risk` to compare risk.

| Step | Script | Purpose |
| --- | --- | --- |
| `rc-pushover` | `ifc_retrofit_analysis.py` | Identify retrofit walls in the IFC file, model them with SFI-MVLEM-3D elements, run pushover analyses, and check wall capacities. |
| `rc-dynamic` | `ifc_retrofit_dynamic_analysis.py` | Compare story responses at the 475-year hazard level in six panels with a shared legend. |
| `rc-ida` | `ifc_retrofit_ida_analysis.py` | Run IDA using records selected at 0.3 s and compare X and Y response curves with a shared legend. |
| `rc-risk` | `ifc_retrofit_risk_analysis.py` | Compare fragility parameters and mean annual exceedance frequencies under the combined hazard model. |

Check `FORCE_RECOMPUTE_X` and `FORCE_RECOMPUTE_Y` before running pushover analyses. Set `FORCE_RECOMPUTE=False` to resume IDA.

The first three scripts support `PLOT_ONLY=True`. To regenerate both sets of dynamic comparison figures from saved results, enable this option in the `rc-dynamic` and `rc-ida` scripts, then run `uv run python main.py rc-dynamic rc-ida`.

Results go to `results/single_building/bim/ifc_retrofit_*/` and plots to `figures/single_building/`. Only PDFs referenced in the manuscript are copied to its figure directory.
