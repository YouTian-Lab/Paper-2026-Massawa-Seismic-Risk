# Seismic performance and retrofit assessment of a historic masonry building in Massawa

English · [简体中文](README.zh-CN.md)

This project extracts walls, openings, and floor slabs from an IFC file to build a three-dimensional macroelement model in OpenSees. It compares the original and retrofitted buildings in terms of seismic response, fragility, and the mean annual frequency of exceeding each damage state.

## Setup

Use uv and Python 3.12 on Windows AMD64 or Linux x86_64. Run the following command from the repository root to install the locked dependencies, including the custom OpenSeesPy wheel for your platform from `vendor/`.

```powershell
uv sync --locked
```

## Analysis inputs

The repository includes the IFC model with the retrofit wall locations. Obtain the ground motions, selection metadata, and hazard data from authorized sources and store them locally.

| Input | Expected files | Path settings |
| --- | --- | --- |
| Building geometry (included) | `Massawa Brick Masonry Building.ifc` | `DEFAULT_IFC_PATH` in `ifc_auto_builder.py` |
| Original building, 0.4 s selection | 30 mainshock pairs and `Record_MassawaTA04Info.mat` | `RECORD_DIR` in `ifc_ida_analysis.py` |
| Retrofitted building, 0.3 s selection | 30 mainshock pairs and `Record_MassawaInfo.mat` | `RECORD_DIR` in `ifc_retrofit_dynamic_analysis.py` |
| Hazard curves and uniform hazard spectra | `Massawa_CY14_BSSA_Akkar_Normal_Vs300.mat` | `ORIGINAL_PSHA_MAT` in `seismic_risk_analysis.py` and `PSHA_MAT` in `ifc_retrofit_dynamic_analysis.py` |

Keep each pair's `MS_H1_*.dat` and `MS_H2_*.dat` files with the matching metadata. Both record directories also accept `Info.mat`. The two hazard settings can point to the same file.

## Running the analyses

Run commands from the repository root. List all steps or preview the full workflow without starting an analysis.

```powershell
uv run --locked python main.py
uv run --locked python main.py all --dry-run
```

Use `original` for the [original building](src/single_building/README.md), `retrofit` for the [retrofit assessment](src/retrofit/README.md), or `all` to run both in sequence. You can also select individual steps.

```powershell
uv run --locked python main.py original
uv run --locked python main.py retrofit
uv run --locked python main.py fragility risk rc-risk
```

The runner executes each selected step once in workflow order and stops on the first error. If you skip earlier steps, their results must already be available.

Each script controls its own loading directions, recomputation, and plotting options. Check the pushover switches before the first run and the forced recomputation settings before reusing results.

## Data and outputs

| Directory | Contents |
| --- | --- |
| `data/` | IFC files, ground motions, hazard data, and other inputs |
| `results/single_building/bim/` | Results and checkpoints for both models. Retrofit directories start with `ifc_retrofit_`. |
| `results/single_building/manual_opensees/` | Manual model results |
| `results/single_building/validation/` | Validation results |
| `figures/single_building/` | Analysis PDFs, with SVG and PNG files in `exports/` |
| `figures/validation/`, `figures/maps/`, `figures/illustrations/` | Validation plots, maps, and illustrations |
| `docs/` | Material parameter sources, validation records, and analysis notes |

The scripts copy only PDFs referenced in `manuscript.tex` to the manuscript figure directory. Keep Illustrator source files and their linked assets in their original locations.

The model uses N, mm, metric tons, and seconds. Stress is in MPa, and gravitational acceleration is 9810 mm/s².

## Tests

```powershell
uv run --locked --extra dev python -m pytest tests -q
```

## Citation and license

Use [CITATION.cff](CITATION.cff) to cite the software. For a published release, cite the DOI of the version used in your analysis.

The original project code is licensed under the [GNU General Public License, version 3 only](LICENSE) (`GPL-3.0-only`). This grant excludes third-party software, input data, figures, and manuscript materials. Bundled packages remain subject to their respective licenses.
