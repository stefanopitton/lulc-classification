# Sentinel-2 LULC Classification with U-Net — Project Specification v2

## Status and Working Agreement

**Current priority: finish the end-to-end pipeline first.** Get from patches to
a trained U-Net, a full-AOI prediction raster, and a metrics report. Only then
add the data-quality statistics (Phase 8) and the remaining MLOps layers (Phase
9). No later-phase work starts while Phase 6 or 7 is unfinished.

| Phase                     | State       | Output                                                 |
| ------------------------- | ----------- | ------------------------------------------------------ |
| 0 AOI selection           | done        | `docs/00-aoi-selection.md` — Andalusia selected        |
| 1 Scaffolding             | done        | `config/*.toml`, `src/config/`, `Makefile`             |
| 2 Sentinel-2 download     | done        | `data/raw/` (16 GB)                                    |
| 3 Composites + WorldCover | done        | 4 seasonal GeoTIFFs, `worldcover_classes.tif`          |
| 4 Patches + spatial split | done        | 201/36/35 patches, `normalization_params.json`         |
| 5 RF baseline             | **dropped** | see Phase 5                                            |
| **6 U-Net training**      | **current** | `outputs/models/`, `outputs/geotiffs/`                 |
| 7 Evaluation              | next        | `outputs/metrics/`, `outputs/figures/`                 |
| 8 README                  | after 7     | figures embedded, discussion section                   |
| 9 Data-quality statistics | later       | `src/validation/`, `scripts/07_assess_data_quality.py` |
| 10 MLOps completion       | later       | Hydra migration of 00–04, DVC pipeline                 |

### Immediate blockers

1. ~~`main` is red.~~ **Resolved** in `8a050e7` — 206 tests pass.
1. ~~`src/training/augmentation.py` is incomplete.~~ **Resolved by decision:**
   radiometric jitter is *not* used. See the as-built note in Phase 6.3 for the
   evidence. Residue to clean: `_uniform()` is now dead code and should be
   deleted, as should the `.clamp(0.0, 1.0)` in `__call__` — flips and rotations
   do not change values, and `apply_normalization` already guarantees the range.
1. **No tests** for `src/data/dataset.py` or `src/training/augmentation.py`.
   This is the last open item before Phase 6 modelling work.
1. ~~`src/data/tmp.py` is leftover scratch.~~ **Deleted.**

______________________________________________________________________

## Scope Philosophy

This project is built in tiers. **Tier 1 is the complete project.** It produces
a portfolio piece that stands on its own: a trained U-Net, rigorous spatial
validation, and a polished README with honest discussion. Tiers 2 and 3 are
enhancements decided *after* Tier 1 is finished and working.

| Tier                | Deliverables                                                                                  | Added Value                           |
| ------------------- | --------------------------------------------------------------------------------------------- | ------------------------------------- |
| **1 (core)**        | Seasonal composite, U-Net, WorldCover test-set validation, README with results and discussion | Complete, presentable portfolio piece |
| **2 (strong)**      | CORINE independent validation, WorldCover disagreement analysis with manual spot-checks       | Demonstrates scientific maturity      |
| **3 (exceptional)** | LUCAS field point validation, Streamlit dashboard, per-pixel exploration                      | Approaching publishable quality       |

**Rule:** no Tier 2 work begins until Tier 1 is committed, documented, and the
README contains embedded figures and a discussion section.

______________________________________________________________________

## Tier 1 — Full Specification

______________________________________________________________________

### Phase 0: Study Area Selection (Day 1)

**Objective:** Choose the AOI *based on data*, not assumptions.

**Action:** Run a lightweight Sentinel-2 scene count query for all three
candidate areas before writing any pipeline code. The query checks: how many L2A
scenes with \<30% cloud cover exist for calendar year 2021 (to match WorldCover
2021)?

**Candidate AOIs (each ~50×50 km bounding box):**

| Area                        | Bounding Box (EPSG:4326) | Expected Classes                                              | Risk                                 |
| --------------------------- | ------------------------ | ------------------------------------------------------------- | ------------------------------------ |
| Bavaria (Munich + foreland) | [11.0, 47.8, 11.7, 48.3] | Forest, cropland, grassland, built-up, water                  | Alpine clouds                        |
| Po Valley (Brescia area)    | [10.0, 45.2, 10.7, 45.7] | Cropland, built-up, water, forest, wetland                    | Haze/smog                            |
| Andalusia (Córdoba area)    | [-5.0, 37.6, -4.3, 38.1] | Cropland, shrubland, bare soil, built-up, water, olive groves | Dry = less cloud, but fewer classes? |

**Decision criteria (in order):**

1. Number of usable scenes ≥ 30 across the year (enough for robust seasonal
   composites)
1. At least 5 distinct land cover classes with meaningful pixel counts in
   WorldCover
1. If roughly tied, prefer Bavaria (employer relevance)

**Output of Phase 0:** A short markdown note in `docs/00-aoi-selection.md`
recording the scene counts, the decision, and the reasoning. This becomes part
of the README later.

> **Outcome — Andalusia selected.** The candidates actually evaluated were
> Andalusia `[-6.0805, 37.2323]`, Brandenburg `[13.4402, 52.7654]` and Lombardy
> `[10.0509, 45.6435]`, each as a 50 km box around the centre point, filtered at
> **10 %** cloud cover rather than the 30 % planned here. Selected AOI:
> `andalusia`, bbox `[-6.3626, 37.0062, -5.7984, 37.4584]`, single tile
> `MGRS-30STG`, **EPSG:32630**. The "prefer Bavaria for employer relevance"
> tie-break was not exercised — the decision was made on scene availability.
> Live values are in `config/analysis.toml` under `[aoi]`; see
> `docs/00-aoi-selection.md`.

**Technical details for the query:**

- Use `pystac-client` against the Copernicus STAC endpoint:
  `https://catalogue.dataspace.copernicus.eu/stac`
- Collection: `sentinel-2-l2a`
- Filter: `eo:cloud_cover < 30`, datetime range `2021-01-01/2021-12-31`
- Count results per month to verify seasonal coverage (need scenes in all four
  seasons)

______________________________________________________________________

### Phase 1: Project Scaffolding (Day 1–2)

**Objective:** Set up the repository structure, configuration system, and
development environment so every subsequent phase writes code into a clean,
consistent framework.

#### 1.1 Directory Structure

> **As built.** The tree below is the actual layout; it diverged from the
> original plan in four ways worth knowing: configuration is **TOML**, not YAML;
> the config loader is a **package** (`src/config/`), not a module; there are
> two extra packages (`src/reporter/`, `src/viz/`) plus module-level helpers
> (`io.py`, `geometry.py`, `constants.py`, `logger.py`); and the torch Dataset
> lives in `src/data/dataset.py`, not `patch_dataset.py`. Entries marked
> *(todo)* do not exist yet.
>
> ```
> config/
>   analysis.toml            # aoi, stac, msi, composites, indices, worldcover, patches
>   reporter.toml            # run-report writer config
>   viz.toml                 # figure styling
> src/
>   config/                  # frozen dataclasses + TOML loaders
>   constants.py             # SEASONS_ORDER, SEASON_MONTHS, band naming
>   io.py                    # every path constant in the project
>   geometry.py              # BoundingBox
>   logger.py                # setup_logging() — Rich handler on the root logger
>   data/
>     sentinel2.py worldcover.py labels.py patches.py rasterio.py utils.py
>     dataset.py             # LULCPatchDataset (torch)
>   preprocessing/
>     masking.py indices.py composites.py normalization.py
>   training/
>     augmentation.py
>     losses.py trainer.py   # (todo)
>   models/unet.py           # (todo)
>   validation/metrics.py    # (todo)
>   reporter/                # structured run reports -> data/reports/
>   viz/                     # colors, image helpers
> scripts/
>   00_select_aoi.py  01_download_sentinel2.py  02_create_seasonal_composite.py
>   03_download_world_cover.py  04_extract_patches.py
>   05_train_unet.py  06_evaluate.py   # (todo)
> ```

The original planned tree is kept below for reference, since the phase
descriptions that follow still refer to its file names:

```
lulc-sentinel2-unet/
├── README.md
├── CLAUDE.md
├── config/
│   ├── config.yaml              # Paths, AOI bbox, year, band lists
│   ├── class_mappings.yaml      # WorldCover code → class name + merged scheme
│   └── training_config.yaml     # Hyperparameters
├── environment.yml
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── config.py                # Config loader (reads YAML, validates, exposes as dataclass)
│   ├── data/
│   │   ├── __init__.py
│   │   ├── sentinel2.py
│   │   ├── worldcover.py
│   │   └── patch_dataset.py
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── cloud_mask.py
│   │   ├── indices.py
│   │   └── composites.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── unet.py
│   │   └── baseline_rf.py
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py
│   │   ├── losses.py
│   │   └── augmentation.py
│   └── validation/
│       ├── __init__.py
│       ├── metrics.py
│       └── evaluate.py
├── scripts/
│   ├── 00_select_aoi.py         # Phase 0 scene-count query
│   ├── 01_download_s2.py        # Phase 2 data download
│   ├── 02_build_composite.py    # Phase 3 composite construction
│   ├── 03_download_worldcover.py
│   ├── 04_extract_patches.py    # Phase 4 patch extraction + split
│   ├── 05_train_rf.py           # Phase 5 RF baseline (dropped)
│   ├── 06_train_unet.py         # Phase 6 U-Net training
│   └── 07_evaluate.py           # Phase 7 validation
├── tests/
│   ├── test_indices.py
│   ├── test_unet.py
│   ├── test_metrics.py
│   └── test_patch_dataset.py
├── data/                        # .gitignore'd — all data lives here
│   ├── raw/
│   ├── processed/
│   ├── labels/
│   └── patches/
├── outputs/
│   ├── models/
│   ├── figures/
│   ├── geotiffs/
│   └── metrics/
├── docs/
│   ├── aoi_selection.md
│   └── figures/                 # Figures embedded in README
└── .gitignore
```

**Why `scripts/` instead of notebooks for Tier 1:** Scripts are reproducible
from the command line (`python scripts/01_download_s2.py`), version-control
cleanly, and show a reviewer that the pipeline runs end-to-end without manual
intervention. Notebooks come in Tier 2+ for exploratory analysis.

#### 1.2 Configuration System

> **As built.** Configuration is TOML, split into `config/analysis.toml` (the
> pipeline: `[aoi]`, `[stac]`, `[msi]`, `[composites]`, `[indices]`,
> `[worldcover]`, `[patches]`), `config/reporter.toml` and `config/viz.toml`.
> Class mappings live in `[worldcover.class_mapping]` /
> `[worldcover.class_names]` rather than a separate file. The band section is
> `[msi] band_order` plus `[msi.bands]`, and `[indices.bands]` refers to bands
> by name — see Phase 2.2, since that layout is load-bearing for the whole
> channel dimension. Training hyperparameters are **not yet written** — they
> arrive with Phase 6 as Hydra structured configs (see Phase 6 and the Stack
> Decisions section). The YAML below records the original intent; treat
> `config/analysis.toml` as the source of truth for anything already
> implemented.

```yaml
# Study area
aoi:
  name: "bavaria_munich"           # Filled after Phase 0
  bbox: [11.0, 47.8, 11.7, 48.3]  # [west, south, east, north] in EPSG:4326
  epsg: 32632                       # UTM zone for the AOI (32632 for Bavaria)
  year: 2021                        # Must match WorldCover version

# Sentinel-2
sentinel2:
  collection: "sentinel-2-l2a"
  max_cloud_cover: 30               # Percent, scene-level filter
  bands_10m: ["B02", "B03", "B04", "B08"]
  bands_20m: ["B05", "B06", "B07", "B8A", "B11", "B12"]
  scl_band: "SCL"
  # SCL values to mask (cloud, cloud shadow, cirrus, snow, saturated/defective)
  scl_mask_values: [0, 1, 3, 8, 9, 10, 11]

# Compositing
composites:
  strategy: "seasonal"             # "seasonal" (Tier 1) or "full_stats" (Tier 2+)
  seasons:
    DJF: ["2021-12-01", "2022-02-28"]  # Winter (use Dec from prior year)
    MAM: ["2021-03-01", "2021-05-31"]  # Spring
    JJA: ["2021-06-01", "2021-08-31"]  # Summer
    SON: ["2021-09-01", "2021-11-30"]  # Autumn
  statistic: "median"              # Per-season aggregation
  indices: ["NDVI", "NDBI", "NDWI"]  # Computed per season

# Patches
patches:
  size: 256                        # Pixels (2.56 km at 10m)
  overlap: 0                       # No overlap for Tier 1
  split:
    method: "spatial_blocks"
    train_fraction: 0.70
    val_fraction: 0.15
    test_fraction: 0.15
    buffer_m: 1000                 # 1 km buffer strip between blocks

# Paths
paths:
  raw_data: "data/raw"
  processed_data: "data/processed"
  labels: "data/labels"
  patches: "data/patches"
  models: "outputs/models"
  figures: "outputs/figures"
  geotiffs: "outputs/geotiffs"
  metrics: "outputs/metrics"
```

`config/class_mappings.yaml`:

```yaml
# WorldCover original codes → simplified scheme
# Fill after inspecting class distribution in Phase 3
worldcover_mapping:
  10: { name: "Tree Cover", merged_id: 0, color: "#006400" }
  20: { name: "Shrubland", merged_id: 1, color: "#FFBB22" }
  30: { name: "Grassland", merged_id: 2, color: "#FFFF4C" }
  40: { name: "Cropland", merged_id: 3, color: "#F096FF" }
  50: { name: "Built-up", merged_id: 4, color: "#FA0000" }
  60: { name: "Bare/Sparse Vegetation", merged_id: 5, color: "#B4B4B4" }
  80: { name: "Permanent Water", merged_id: 6, color: "#0064C8" }
  # Classes below: merge or drop based on pixel count in AOI
  70: { name: "Snow/Ice", merged_id: null, action: "drop_if_rare" }
  90: { name: "Herbaceous Wetland", merged_id: null, action: "merge_into_grassland_if_rare" }
  95: { name: "Mangroves", merged_id: null, action: "absent_in_europe" }
  100: { name: "Moss/Lichen", merged_id: null, action: "drop_if_rare" }

# After inspection, finalize:
final_classes: null  # Set in Phase 3 after class distribution analysis
```

`config/training_config.yaml`:

```yaml
model:
  architecture: "unet"
  encoder_channels: [64, 128, 256, 512]
  use_smp: false                   # If true, use segmentation-models-pytorch

training:
  loss: "weighted_ce"              # "weighted_ce" or "focal"
  optimizer: "adamw"
  learning_rate: 0.001
  weight_decay: 0.0001
  scheduler: "one_cycle"
  batch_size: 8                    # Reduce to 4 if OOM
  max_epochs: 100
  early_stopping_patience: 15
  early_stopping_metric: "val_miou"
  mixed_precision: true            # Set false if CPU-only

augmentation:
  horizontal_flip: true
  vertical_flip: true
  random_rotate_90: true
  brightness_jitter: 0.05
  contrast_jitter: 0.05

baseline_rf:
  n_estimators: 200
  max_depth: 20
  n_samples: 100000                # Stratified subsample for training
  n_jobs: -1

reproducibility:
  seed: 42

hardware:
  device: "auto"                   # "auto", "cuda", "cpu"
```

#### 1.3 Config Loader

`src/config.py` — a single function that loads, merges, and validates all config
files:

```python
"""
Central configuration loader.

Usage:
    from lulc.config import load_config
    cfg = load_config()
    print(cfg.aoi.bbox)
"""
```

> **As built.** `src/config/` is a package, not a module, and the entry point is
> `load_config(GLOBAL_CONFIG)` with `GLOBAL_CONFIG` imported from `src/io.py`.
> Each section is a **frozen dataclass** that validates in `__post_init__` and
> raises on bad values — see `PatchesConfig` in `src/config/dataset.py` for the
> pattern to copy. `load_reporter_config()` and the viz config follow the same
> shape.

- Load all three YAML files into a nested namespace (use `types.SimpleNamespace`
  or a `@dataclass` tree)
- Validate: bbox has 4 floats, class mappings have no duplicate merged_ids,
  paths exist or are created
- Expose `cfg.aoi.bbox`, `cfg.sentinel2.bands_10m`,
  `cfg.training.learning_rate`, etc.
- All scripts begin with `cfg = load_config()` — nothing is hardcoded anywhere

#### 1.4 Environment

> **As built.** Dependencies are managed with **`uv`** and declared in
> `pyproject.toml` (no conda, no `requirements.txt`); Python **>= 3.14**, torch
> 2.13. Tasks go through the `Makefile`: `make install`, `make format`,
> `make unit-tests`, `make run-script file=<name>`, `make kernel`,
> `make start-notebook`. Lint/format is `ruff` (rules `D` with the numpy
> docstring convention, plus `I`), with `pre-commit` also running `mdformat` and
> `taplo`. Notebooks are jupytext-paired `.py`/`.ipynb`. Hardware in use: Apple
> M2 Pro, 32 GB, MPS available.

`environment.yml` core dependencies:

```yaml
name: lulc
channels:
  - conda-forge
dependencies:
  - python=3.11
  - numpy
  - pandas
  - xarray
  - rioxarray
  - rasterio
  - geopandas
  - shapely
  - pyproj
  - pystac-client
  - planetary-computer
  - torch>=2.0
  - torchvision
  - scikit-learn
  - scipy
  - matplotlib
  - seaborn
  - h5py
  - pyyaml
  - tqdm
  - tensorboard
  - ruff
  - black
  - isort
  - pytest
```

#### 1.5 Deliverables for Phase 1

- [ ] `git init`, first commit with directory structure and `.gitignore`
- [ ] All three config YAML files with placeholder values
- [ ] `src/config.py` working — unit test: `load_config()` returns expected
  structure
- [ ] `environment.yml` and `requirements.txt`
- [ ] `CLAUDE.md` with project context for Claude Code

#### 1.6 Conventions (follow these in every new file)

**Config.** Nothing that belongs in config is hardcoded, and no code reads a
TOML file directly outside `src/config/`. Scripts start with
`cfg = load_config(GLOBAL_CONFIG)`. Coercions that exist only because TOML keys
are strings belong in the **loader**, not in a `__post_init__` — that is what
lets the config dataclasses stay frozen.

**Channel positions are never written down.** No literal channel index appears
in code or config. `[msi] band_order` is the single source of truth; anything
positional derives from it through `MSIConfig.channel_index()`. If you find
yourself typing a number to reach a band, the answer is a name. See the as-built
note in Phase 2.2 for why — the previous layout restated the same positions in
three places and had no way to notice when they disagreed.

**Paths.** Every path is a constant in `src/io.py`. Do not build paths inline.

**Logging.** Entry-point scripts call `setup_logging()` once, then
`logging.getLogger(__name__ if __name__ != "__main__" else Path(__file__).stem)`.
Library modules under `src/` only call `logging.getLogger(__name__)` and must
**never** call `setup_logging()` — a library that reconfigures root logging on
import hijacks the handlers of whatever imports it, pytest included.

**Reporting.** Scripts that produce numbers write them through `Reporter`
(`src/reporter/`) into `data/reports/`, not only to the log.

**Tests.** One test module per source module, classes grouping related cases,
`np.testing.assert_allclose` for floats, known-answer cases over snapshots. Make
fixture shapes **asymmetric** — a `(2, 3, 4)` array catches broadcasting bugs
that `(2, 2, 2)` silently hides. This is not hypothetical: it already happened
in `apply_normalization`, where 1-D per-band statistics broadcast against the
width axis instead of the channel axis and the square fixture concealed it.

**Style.** `ruff` clean before commit (`make format`), numpy docstrings on
public modules, classes and functions. Comments explain *why*, not *what*.

**Docs.** Each phase gets a numbered note in `docs/`, written as decisions are
made. These notes are the raw material for the README — writing them late means
writing them wrong.

______________________________________________________________________

### Phase 2: Sentinel-2 Data Acquisition (Day 2–4)

**Objective:** Download all usable Sentinel-2 L2A scenes for the AOI and year.
End state: a directory of GeoTIFF files, one per scene, with 10 spectral bands
resampled to 10m.

#### 2.1 Scene Search

`src/data/sentinel2.py` — function `search_scenes()`:

- **Input:** bbox (list[float]), year (int), max_cloud_cover (int)
- **Output:** list of STAC items with metadata (date, cloud cover, asset URLs)
- **API:** `pystac-client` connecting to
  `https://catalogue.dataspace.copernicus.eu/stac`
- **Fallback API:** If CDSE is unreliable, use
  `https://planetarycomputer.microsoft.com/api/stac/v1` with
  `planetary-computer` for token signing. Both serve the same Sentinel-2 L2A
  data. Document which one you used and why.
- Log: number of scenes found, date range, cloud cover distribution

#### 2.2 Scene Download

`src/data/sentinel2.py` — function `download_scene()`:

- **Input:** one STAC item, output directory, list of band names
- **Output:** one multi-band GeoTIFF per scene, saved as
  `data/raw/S2_{date}_{tile}.tif`
- **Process for each scene:**
  1. Download each band asset (B02, B03, B04, B08 at 10m; B05-B07, B8A, B11, B12
     at 20m; SCL at 20m)
  1. Resample all 20m bands to 10m using bilinear interpolation
     (`rasterio.warp.reproject` with `Resampling.bilinear`)
  1. Resample SCL to 10m using **nearest neighbor** (it's categorical — bilinear
     would corrupt class labels)
  1. Stack all bands into a single GeoTIFF: shape [11 bands × H × W] with band
     descriptions in metadata
  1. Verify CRS is UTM (EPSG from config), reproject if needed
  1. Save with LZW compression to manage disk space
- **Band order convention (document in config):**
  ```
  Index 0:  B02 (Blue)
  Index 1:  B03 (Green)
  Index 2:  B04 (Red)
  Index 3:  B05 (Red Edge 1)
  Index 4:  B06 (Red Edge 2)
  Index 5:  B07 (Red Edge 3)
  Index 6:  B08 (NIR)
  Index 7:  B8A (Narrow NIR)
  Index 8:  B11 (SWIR1)
  Index 9:  B12 (SWIR2)
  Index 10: SCL
  ```

> **As built — the order above is what ships, and it is now declared rather than
> emergent.** `[msi] band_order` in `config/analysis.toml` lists the bands in
> provider-agnostic names, ascending wavelength, and a band's **position in that
> list is its channel index** in every raster the pipeline writes:
>
> ```
> 0 blue       1 green       2 red        3 red_edge1  4 red_edge2  5 red_edge3
> 6 nir        7 narrow_nir  8 swir1      9 swir2     10 scl
> ```
>
> SCL is consumed during masking rather than carried through, so the seasonal
> composites hold 13 bands — the ten spectral channels above, then the indices:
>
> ```
> 0 blue       1 green       2 red        3 red_edge1  4 red_edge2  5 red_edge3
> 6 nir        7 narrow_nir  8 swir1      9 swir2
> 10 NDVI     11 NDBI       12 NDWI
> ```
>
> **Everything positional is derived from `band_order`,** which is the point of
> the design:
>
> - `MSIConfig.scl_band_index` is `channel_index("scl")`. There is no
>   `scl_band_index` config key to keep in sync, and no hardcoded `return 10`.
> - `[indices.bands]` names the bands each index consumes rather than their
>   positions — `ndbi = { swir = "swir1", nir = "nir" }`. `load_config` resolves
>   those names through `band_order` via `IndicesConfig.from_band_names`, so a
>   channel reshuffle moves the indices with it instead of silently computing
>   NDBI from the wrong band.
> - `constants.seasonal_band_names` filters `band_order` rather than
>   string-matching `"scl"` in asset names.
> - `MSIConfig.get_bands_list()` returns provider assets **ordered by
>   `band_order`**, so the download script writes channels in the declared
>   order.
>
> `[msi.bands]` maps provider asset name to canonical name, grouped by native
> resolution, and is the only place a provider-specific identifier such as
> `B8A_20m` appears. Swapping to a different STAC catalogue — or to Landsat — is
> therefore a config change, not a code change.
>
> `MSIConfig.__post_init__` requires `band_order` and the `[msi.bands]` values
> to describe exactly the same set, so a band declared but never mapped (or the
> reverse) fails at load with both differences named.
>
> **Changing `band_order` invalidates stored data.** Every raster under
> `data/raw`, `data/processed` and `data/patches` is indexed by channel
> position, as is `normalization_params.json`. A reorder requires regenerating
> all of them. `tests/test_config.py` pins the order as a tripwire so the change
> cannot pass unnoticed.
>
> **Historical note, because it explains the earlier layout.** Until August 2026
> the order was not declared at all: `get_bands_list()` returned
> `sorted(asset_names)`, and alphabetical sorting puts `B8A` *after* `B11`/`B12`
> because `8` sorts after `1`. That produced
> `nir 6, swir1 7, swir2 8, narrow_nir 9` — an accident of string collation that
> the config then had to restate by hand as `[indices.bands_to_channels]`
> integers and a hardcoded SCL index. The current layout matches the spec above;
> the data was regenerated when it changed.

#### 2.3 Practical Considerations

- **Disk budget:** ~50 scenes × 11 bands × 5000×5000 pixels × 2 bytes (uint16) ≈
  25 GB raw. With compression, expect ~10–15 GB. If this is too large, crop each
  scene to the exact AOI bbox during download.
- **Rate limiting:** CDSE has download quotas. Add retry logic with exponential
  backoff. Log failures.
- **Checkpointing:** Before downloading, check if the output file already
  exists. Skip if it does. This makes the script re-runnable after
  interruptions.
- **Validation:** After downloading all scenes, run a quick check: open each
  file, verify shape matches expectation, verify no all-zero bands, log any
  anomalies.

#### 2.4 Deliverables for Phase 2

- [ ] `scripts/01_download_s2.py` runs end-to-end, downloads all scenes
- [ ] `data/raw/` contains one multi-band GeoTIFF per scene
- [ ] Log file records: scenes found, scenes downloaded, any failures, total
  disk usage
- [ ] One quick visual sanity check: open a summer scene, plot RGB
  (B04/B03/B02), confirm it looks like the AOI

______________________________________________________________________

### Phase 3: Cloud Masking, Indices, and Composite Construction (Day 4–7)

**Objective:** Process all downloaded scenes into a single multi-channel
seasonal composite GeoTIFF. This is the feature stack that feeds both the Random
Forest and the U-Net.

#### 3.1 Cloud Masking

`src/preprocessing/cloud_mask.py` — function `apply_cloud_mask()`:

- **Input:** one scene as xarray DataArray [bands × H × W], SCL band index
- **Output:** same DataArray with cloudy/shadowed/snowy pixels set to NaN
- **Logic:** For each pixel, if SCL value is in `cfg.sentinel2.scl_mask_values`,
  set ALL spectral bands to NaN for that pixel. The SCL band itself is then
  dropped from the output.
- **Result per scene:** [10 bands × H × W] with NaN where clouds/shadows/snow
  were detected
- **Log:** percentage of pixels masked per scene (if >80% masked, flag the scene
  as nearly unusable)

#### 3.2 Spectral Indices

`src/preprocessing/indices.py` — one function per index:

```python
def compute_ndvi(nir: xr.DataArray, red: xr.DataArray) -> xr.DataArray:
    """NDVI = (NIR - Red) / (NIR + Red). Band: B08, B04."""


def compute_ndbi(swir1: xr.DataArray, nir: xr.DataArray) -> xr.DataArray:
    """NDBI = (SWIR1 - NIR) / (SWIR1 + NIR). Band: B11, B08."""


def compute_ndwi(green: xr.DataArray, nir: xr.DataArray) -> xr.DataArray:
    """NDWI = (Green - NIR) / (Green + NIR). Band: B03, B08."""
```

- Handle division by zero: where denominator is 0, set index to 0 (or NaN)
- Output range: [-1, 1] for normalized indices
- **Unit tests (`tests/test_indices.py`):** Verify on synthetic arrays:
  - Pixel with NIR=0.5, Red=0.1 → NDVI = 0.667
  - Pixel with NIR=Red=0 → NDVI = 0 (not NaN or Inf)
  - Pixel with NaN input → NaN output

After computing indices for each scene, append them as additional bands: \[10
spectral + 3 indices = 13 bands per scene\].

#### 3.3 Seasonal Composite

`src/preprocessing/composites.py` — function `build_seasonal_composite()`:

- **Input:** list of per-scene DataArrays (cloud-masked, with indices), season
  date ranges from config
- **Output:** single composite DataArray [52 channels × H × W]

**Process:**

1. **Group scenes by season:** Assign each scene to DJF / MAM / JJA / SON based
   on its acquisition date
1. **Per season, per pixel:** compute the **median** across all scenes in that
   season (NaN-aware — `np.nanmedian`). The median is robust to residual cloud
   contamination that the SCL mask missed.
1. **Result per season:** [13 bands × H × W] (10 spectral + 3 indices)
1. **Stack all seasons:** [4 seasons × 13 bands = 52 channels × H × W]
1. **Band naming convention:**
   ```
   DJF_B02, DJF_B03, ..., DJF_NDVI, DJF_NDBI, DJF_NDWI,
   MAM_B02, MAM_B03, ..., MAM_NDVI, MAM_NDBI, MAM_NDWI,
   JJA_B02, JJA_B03, ..., JJA_NDVI, JJA_NDBI, JJA_NDWI,
   SON_B02, SON_B03, ..., SON_NDVI, SON_NDBI, SON_NDWI
   ```

**Handling missing data:**

- If a season has 0 cloud-free observations for a pixel, the median is NaN.
  These pixels must be handled downstream:
  - Option A: Fill NaN with the annual median for that band (conservative)
  - Option B: Leave NaN and exclude those pixels from training
  - Choose Option A for Tier 1 (simpler). Document the choice.

**Normalization:**

- After compositing, normalize each band to [0, 1] using per-band min-max
  scaling computed on the **training region only** (not the full AOI — prevents
  data leakage from the test region).
- Save the normalization parameters (min, max per band) to
  `data/processed/normalization_params.json` for use at inference time.

**Output:** Save as `data/processed/composite_52ch.tif` — a single GeoTIFF with
52 bands, LZW compressed, with CRS and transform metadata.

> **As built — four files, and percentile scaling.** The composite is **not** a
> single 52-band raster. It is four per-season GeoTIFFs at
> `data/processed/seasonal/{DJF,MAM,JJA,SON}_SEASONAL.tif`, each **13 x 5120 x
> 5120** at 10 m, EPSG:32630, internally tiled at 1024. The 52 channels exist
> only once patches are cut, stacked over
> `SEASONS_ORDER = [DJF, MAM, JJA, SON]`.
>
> Normalization is **percentile clipping, not min-max**: clip to [p1, p99],
> scale to [0, 1], then fill any residual NaN with the normalized per-band
> median. Reflectance is right-skewed with bright outliers, so min-max would let
> a single specular pixel compress the whole band; the median fill is used
> because 0 is a legitimate reflectance value and would read as "very dark"
> rather than "unknown". Statistics come from **training patches only** and live
> in `data/patches/normalization_params.json`
> (`low`/`high`/`median`/`mean`/`std`, 52 entries each). Implementation:
> `src/preprocessing/normalization.py`.
>
> Patches are stored **raw**; normalization is applied on read in the Dataset.
> That costs a little CPU per `__getitem__` and buys the ability to change the
> scheme without re-extracting 3.5 GB.

#### 3.4 WorldCover Download and Class Remapping

`src/data/worldcover.py`:

- Download ESA WorldCover 2021 tiles covering the AOI from
  `https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/`
- The filename pattern is
  `ESA_WorldCover_10m_2021_v200_{N/S}{lat}_{E/W}{lon}_Map.tif`
- Mosaic tiles if the AOI spans multiple tiles
- Crop to exact AOI extent, reproject to match the composite CRS and grid
  (nearest-neighbor resampling — categorical data)
- Verify pixel-to-pixel alignment with the composite (same shape, same
  transform)

**Class distribution analysis (critical step):**

- Count pixels per WorldCover class in the AOI
- Log the distribution as a table:
  ```
  Class 10 (Tree Cover):   8,234,561 pixels (32.9%)
  Class 40 (Cropland):     6,112,340 pixels (24.4%)
  Class 30 (Grassland):    5,001,220 pixels (20.0%)
  ...
  Class 90 (Wetland):          3,412 pixels (0.01%)
  ```
- **Decision rule for merging/dropping:** if a class has \<0.5% of total pixels,
  either merge it into a spectrally similar class or drop it. Document every
  decision in `config/class_mappings.yaml` and `docs/aoi_selection.md`.
- Apply the remapping: replace WorldCover codes with your final class IDs (0, 1,
  2, ..., N-1)
- Save as `data/labels/worldcover_remapped.tif` — single-band uint8 GeoTIFF

> **As built — 8 classes, two-stage remap.** The label raster is
> `data/labels/worldcover_classes.tif` (uint8, 5120 x 5120, aligned to the
> composites). It holds the intermediate scheme from
> `[worldcover.class_mapping]` (WorldCover 10 -> 1, 20 -> 2, …), where values
> 1–9 are present and 7 (snow/ice) is absent. Patch extraction then builds a
> **runtime LUT** (`src/data/labels.py: build_remap_lookup_table`) collapsing
> those to a contiguous **0–7**, with `IGNORE_IDX = 255` for nodata — derived
> from the data rather than hardcoded, so an absent class cannot silently shift
> the ids. The LUT is persisted in `data/patches/patches_metadata.json`.
>
> | id  | name                   | train % | val % | test % |
> | --- | ---------------------- | ------- | ----- | ------ |
> | 0   | Tree Cover             | 17.1    | 9.9   | 12.4   |
> | 1   | Shrubland              | 3.4     | 2.2   | 1.4    |
> | 2   | Grassland              | 23.4    | 25.2  | 12.9   |
> | 3   | Cropland               | 40.3    | 50.7  | 38.4   |
> | 4   | Built-up               | 6.1     | 1.0   | 9.6    |
> | 5   | Bare/Sparse vegetation | 3.2     | 2.2   | 5.0    |
> | 6   | Permanent water bodies | 1.6     | 0.6   | 5.5    |
> | 7   | Herbaceous wetland     | 5.0     | 8.2   | 14.8   |
>
> The distributions differ substantially between splits — Built-up is 6.1 % of
> train but 1.0 % of val and 9.6 % of test. Rare-class validation metrics are
> therefore noisy, and **per-class IoU must always be logged next to per-class
> pixel support**, or a rare-class coin flip will be read as a real improvement.
> Quantifying this shift is Phase 9 work.

#### 3.5 Deliverables for Phase 3

- [ ] `data/processed/composite_52ch.tif` exists, correct shape, all bands named
- [ ] `data/labels/worldcover_remapped.tif` exists, aligned to composite
- [ ] `data/processed/normalization_params.json` saved
- [ ] `config/class_mappings.yaml` finalized with documented merge/drop
  decisions
- [ ] Visual sanity checks saved to `outputs/figures/`:
  - RGB composite (summer season, B04/B03/B02) — does it look right?
  - NDVI composite (summer) — green where expected?
  - WorldCover remapped — classes where expected?
  - Class distribution bar chart

______________________________________________________________________

### Phase 4: Patch Extraction and Spatial Split (Day 7–9)

**Objective:** Tile the composite and labels into 256×256 patches, divide into
train/val/test sets using spatial blocks with buffer strips, and create a
PyTorch Dataset.

#### 4.1 Spatial Block Assignment

`scripts/04_extract_patches.py` — the most methodologically important step:

**Strategy:** Divide the AOI into a grid of large blocks (e.g., 5×5 blocks, each
~10×10 km). Assign each block to train, val, or test. Then extract 256×256
patches from within each block.

**Process:**

1. Divide the AOI into a grid of rectangular blocks. Block size should be much
   larger than patch size (at least 4× in each dimension → blocks of ~1024+
   pixels per side, i.e., ~10 km)
1. Assign blocks to sets: ~70% train, ~15% val, ~15% test. Use a deterministic
   assignment based on block index and random seed (e.g., hash-based)
1. **Buffer enforcement:** For each pair of adjacent blocks assigned to
   different sets, shrink both blocks inward by `buffer_m / 2` (500m each side →
   1 km total gap). Pixels in the buffer zone are excluded from all sets.
1. Within each assigned block, extract non-overlapping 256×256 patches. Discard
   patches where >50% of pixels are NaN (edge effects) or where the label is
   \>90% a single class (optional — reduces training on uninformative homogeneous
   patches, but document if you do this).

**Why this matters (document in README):** Random pixel splits inflate accuracy
because neighboring pixels are spatially autocorrelated — a pixel at location
(x, y) is highly predictive of the pixel at (x+1, y). Spatial block splits force
the model to generalize across geography, which is the actual task in
operational LULC mapping. Studies (Kattenborn et al. 2022, Ploton et al. 2020)
show that random splits can overstate accuracy by 10-30%.

#### 4.2 Patch Storage

Save patches as individual NumPy files for simplicity and lazy loading:

```
data/patches/
├── train/
│   ├── patch_0000_input.npy    # Shape: [52, 256, 256], float32
│   ├── patch_0000_label.npy    # Shape: [256, 256], uint8
│   ├── patch_0001_input.npy
│   ├── patch_0001_label.npy
│   └── ...
├── val/
│   └── ...
└── test/
    └── ...
```

**Why .npy over HDF5:** Simpler to implement, no library version issues, easy to
inspect individually. HDF5 is better for huge datasets (100k+ patches), but Tier
1 will have ~500-2000 patches.

> **As built.** Files are named `patch_XXXX_feature.npy` /
> `patch_XXXX_label.npy` (**not** `_input`), features are `[52, 256, 256]`
> float32 **raw** (not normalized), labels `[256, 256]` uint8 with ids 0–7.
>
> Geometry is exact: 5120 / 1024 = **5x5 blocks**, 1024 / 256 = 4x4 patches per
> block, so a **20x20 patch grid** and 400 candidates. Blocks are assigned to
> splits by shuffling a fixed label list with a seeded RNG; the buffer is
> applied on the **patch grid** using **Chebyshev distance** with radius 1 — a
> patch is dropped if any of its 8 neighbours belongs to a different split. That
> guarantees a real gap of >= 256 px = **2.56 km** between splits, comfortably
> above the 1 km configured in `[patches] buffer`, and keeps every surviving
> patch on the global 256 grid.
>
> `[patches] seed = 55` was chosen by evaluating 200 candidate seeds and keeping
> one where every class appears in every split. Yield: **201 train / 36 val / 35
> test** of 400 candidates.
>
> Companion files: `data/patches/patches_metadata.json` (LUT, class names,
> per-split per-class counts, block grid, keep mask) and
> `data/patches/normalization_params.json`.
>
> Note the training set is small — **201 patches**. Augmentation and class
> weighting matter more here than architecture tuning, and any hyperparameter
> sweep will be reading noise as often as signal.

#### 4.3 PyTorch Dataset

> **As built.** The class lives in `src/data/dataset.py` (not
> `patch_dataset.py`). It globs `*_feature.npy`, **sorts** them so an index
> means the same patch across runs, derives each label path from its feature
> path so a missing file raises at construction instead of silently misaligning
> pairs, applies `apply_normalization` on read, and returns float32
> `[52, 256, 256]` / int64 `[256, 256]`. Verified against real data: all three
> splits load and batch through a `num_workers=2` DataLoader.

`src/data/patch_dataset.py`:

```python
class LULCPatchDataset(torch.utils.data.Dataset):
    """
    Loads pre-extracted patches from disk.

    Args:
        patch_dir: Path to train/, val/, or test/ directory
        transform: Optional augmentation transforms (training only)

    Returns:
        input_tensor: [C, H, W] float32
        label_tensor: [H, W] int64
    """
```

- `__len__`: count of `*_input.npy` files in directory
- `__getitem__`: load input and label .npy files, convert to torch tensors,
  apply transforms if provided
- Label dtype must be `torch.long` (int64) for CrossEntropyLoss
- Input dtype: `torch.float32`

**Unit tests (`tests/test_patch_dataset.py`):**

- Load one patch: verify input shape is [52, 256, 256]
- Verify label shape is [256, 256]
- Verify label values are in range [0, N_classes-1]
- Verify dataset length matches file count

#### 4.4 Split Visualization

Generate and save `outputs/figures/spatial_split_map.png`:

- A map of the AOI showing train blocks (green), val blocks (yellow), test
  blocks (red), buffer strips (gray)
- Overlay on a light basemap or the RGB composite
- This figure goes directly into the README

#### 4.5 Deliverables for Phase 4

- [ ] `data/patches/{train,val,test}/` populated with .npy files
- [ ] Log: number of patches per set, total pixel count per class per set
- [ ] `outputs/figures/spatial_split_map.png`
- [ ] Dataset class passes all unit tests
- [ ] Class distribution per split logged (verify no severe class absence in any
  split)

______________________________________________________________________

### Phase 5: Random Forest Baseline (Day 9–11) — DROPPED

> **Decision: this phase is not being implemented.** The project goes straight
> from patches to the U-Net. There is no `05_train_rf.py`, and the scripts shift
> down accordingly: **`05_train_unet.py`** (Phase 6) and **`06_evaluate.py`**
> (Phase 7).
>
> What this costs, stated honestly because it belongs in the README: there is
> now no "no spatial context" reference point, so any claim that the U-Net
> benefits from spatial context is an assertion rather than a measurement, and
> there is no fallback result if U-Net training goes badly. Feature importances
> — which would have shown which seasons and bands carry the signal — are also
> gone. Adding the baseline back later is cheap (the flattened-pixel path is a
> few dozen lines over the existing Dataset) and remains the obvious first
> extension if the comparison is wanted.
>
> The specification below is kept for that eventuality.

**Objective:** Train a pixel-wise Random Forest classifier on the same features.
This establishes a "no spatial context" baseline and gives you a result to
present even if U-Net training encounters issues.

#### 5.1 Data Preparation

`src/models/baseline_rf.py`:

- Load training patches, flatten to pixel vectors: from \[N_patches × 52 × 256 ×
  256\] to [N_pixels × 52]
- This is too many pixels to train on (millions). Subsample:
  - Draw `n_samples` (default 100k) pixels using **stratified random sampling**
    — sample proportionally to class frequency, but with a minimum of 500 pixels
    per class
  - Record the subsampling in the log
- Do the same for validation set (but use all pixels for validation metrics, not
  a subsample)

#### 5.2 Training

- `sklearn.ensemble.RandomForestClassifier(n_estimators=200, max_depth=20, n_jobs=-1, random_state=42)`
- Training time: 2–10 minutes on CPU for 100k samples, 52 features
- Save the trained model with `joblib.dump` to
  `outputs/models/rf_baseline.joblib`

#### 5.3 Evaluation

- Predict on ALL pixels in the test set (not subsampled)
- Compute all metrics (see Phase 7 for details): OA, per-class
  precision/recall/F1, confusion matrix, mIoU, Kappa
- Save metrics to `outputs/metrics/rf_baseline_metrics.json`
- Save confusion matrix figure to `outputs/figures/rf_confusion_matrix.png`

#### 5.4 Feature Importance

- Extract `rf.feature_importances_` — shape [52]
- Plot as a bar chart with band names on x-axis
- This gives interpretability: which seasons and which spectral bands matter
  most?
- Save to `outputs/figures/rf_feature_importance.png`
- **Insight to document in README:** If summer NDVI and winter NDVI are both top
  features, this confirms that phenological trajectory is discriminative. If
  SWIR bands rank high, it confirms soil/moisture discrimination matters.

#### 5.5 Deliverables for Phase 5

- [ ] `outputs/models/rf_baseline.joblib`
- [ ] `outputs/metrics/rf_baseline_metrics.json`
- [ ] `outputs/figures/rf_confusion_matrix.png`
- [ ] `outputs/figures/rf_feature_importance.png`
- [ ] RF OA and mIoU recorded — this is the number U-Net must beat

______________________________________________________________________

### Phase 6: U-Net Training (Day 11–16) — CURRENT

**Objective:** Implement and train a U-Net to convergence, producing a LULC
prediction map at 10m resolution.

> **Concrete parameters for this codebase.** Input **52 channels**, output **8
> classes**, `ignore_index = 255`. Script is `scripts/05_train_unet.py`.
> **Option A (custom U-Net) is chosen** — writing the architecture out is part
> of the deliverable. Modules to create: `src/models/unet.py`,
> `src/training/losses.py`, `src/training/trainer.py`,
> `src/validation/metrics.py`, each with tests.
>
> **Class weights** come from `class_counts_per_split["train"]` in
> `data/patches/patches_metadata.json` — no separate computation.
>
> **Hardware reality (Apple M2 Pro / MPS):** mixed precision and `torch.compile`
> are **off**. Both are standard practice, but MPS support for them is not
> reliable enough to trust a multi-hour run. Keep them as config flags
> defaulting to false with the reason in a comment — an explicit note reads
> better than a silent omission, and this belongs in the README's limitations.
>
> **Logging is MLflow + TensorBoard, not TensorBoard alone.** TensorBoard for
> in-run curves, LR, and prediction image panels; MLflow (local `mlruns/` +
> sqlite) as the cross-run ledger and model registry. Runs go to
> `outputs/logs/<timestamp>_<run_name>/`.
>
> **Run metadata is captured from the first run, not retrofitted:** git SHA and
> dirty flag, resolved config, dataset fingerprint, package versions, hardware,
> epoch wall-time and throughput. Runs recorded without these cannot be
> reconstructed later.
>
> **Additional standard practice to include:** full seeding (torch, numpy,
> random, plus seeded `worker_init_fn` and generator), gradient clipping at
> max-norm 1.0 with the norm logged, `best.pth` **and** `last.pth` each carrying
> epoch / model / optimizer / scheduler / RNG state / config snapshot so
> `--resume` genuinely works, and deterministic validation (no augmentation, no
> shuffle, fixed order).
>
> **Smoke test before the real run:** overfit 4 patches for ~50 epochs and check
> mIoU approaches 1.0. If it does not, the pipeline is wrong, not the model.

#### 6.1 Architecture

`src/models/unet.py`:

**Option A — Custom implementation (recommended for demonstrating
understanding):**

```
Encoder:
  Block 1: Conv3×3(in=52, out=64) → BN → ReLU → Conv3×3(64,64) → BN → ReLU → MaxPool2×2
  Block 2: Conv3×3(64,128) → BN → ReLU → Conv3×3(128,128) → BN → ReLU → MaxPool2×2
  Block 3: Conv3×3(128,256) → BN → ReLU → Conv3×3(256,256) → BN → ReLU → MaxPool2×2
  Block 4: Conv3×3(256,512) → BN → ReLU → Conv3×3(512,512) → BN → ReLU → MaxPool2×2

Bottleneck:
  Conv3×3(512,1024) → BN → ReLU → Conv3×3(1024,1024) → BN → ReLU

Decoder:
  Block 4: ConvTranspose2×2(1024,512) → cat(skip4) → Conv3×3(1024,512) → BN → ReLU → Conv3×3(512,512) → BN → ReLU
  Block 3: ConvTranspose2×2(512,256) → cat(skip3) → Conv3×3(512,256) → BN → ReLU → Conv3×3(256,256) → BN → ReLU
  Block 2: ConvTranspose2×2(256,128) → cat(skip2) → Conv3×3(256,128) → BN → ReLU → Conv3×3(128,128) → BN → ReLU
  Block 1: ConvTranspose2×2(128,64) → cat(skip1) → Conv3×3(128,64) → BN → ReLU → Conv3×3(64,64) → BN → ReLU

Head: Conv1×1(64, N_classes)  # Raw logits — no softmax (handled by loss function)
```

- All Conv3×3 use `padding=1` to preserve spatial dimensions
- Total parameters: ~31M (document this:
  `sum(p.numel() for p in model.parameters())`)
- Use `padding_mode='zeros'` (default)

**Option B — `segmentation-models-pytorch`:**

```python
import segmentation_models_pytorch as smp

model = smp.Unet(
    encoder_name="resnet34",
    encoder_weights=None,  # No pretrained — 52-channel input
    in_channels=52,
    classes=N_classes,
)
```

Document which option you chose and why. Option A shows you understand the
architecture; Option B shows you can use established libraries. Either is fine
for a portfolio.

**Unit tests (`tests/test_unet.py`):**

- Random input [batch=2, channels=52, H=256, W=256] → output shape \[2,
  N_classes, 256, 256\]
- Gradient flows: `loss.backward()` doesn't raise errors
- Parameter count matches expectation

#### 6.2 Loss Functions

`src/training/losses.py`:

**Weighted Cross-Entropy:**

- Compute class weights from training set class distribution:
  ```python
  # Inverse frequency weighting
  counts = [count_per_class]  # From patch extraction log
  weights = 1.0 / np.array(counts)
  weights = weights / weights.sum() * len(counts)  # Normalize
  ```
- `torch.nn.CrossEntropyLoss(weight=class_weights_tensor)`

**Focal Loss (alternative):**

```python
class FocalLoss(nn.Module):
    def __init__(self, alpha, gamma=2.0):
        # alpha: class weights, gamma: focusing parameter
```

- Focal loss down-weights easy examples, focusing training on hard-to-classify
  pixels
- For Tier 1, use weighted CE. Note in README that focal loss is an alternative
  worth exploring.

#### 6.3 Augmentation

`src/training/augmentation.py`:

Apply to input AND label simultaneously (they must transform identically):

```python
class PatchAugmentation:
    """Applies random augmentations to input-label pairs.

    All transforms are spatial (applied identically to input and label)
    or spectral (applied only to input).
    """

    def __call__(self, input_tensor, label_tensor):
        # Spatial transforms (applied to both):
        # - Random horizontal flip (p=0.5)
        # - Random vertical flip (p=0.5)
        # - Random 90° rotation (0°, 90°, 180°, 270° with equal probability)

        # Spectral transforms (applied to input only):
        # --- SUPERSEDED: not implemented. See the as-built note below. ---
        # - Random brightness: multiply all bands by uniform(0.95, 1.05)
        # - Random contrast: per-band, scale deviation from mean by uniform(0.95, 1.05)

        return augmented_input, augmented_label
```

**Why NO elastic deformation, shear, or scale augmentation:** Satellite images
have fixed geometry determined by the orbit and sensor. A 10m pixel is always
10m. Geometric distortions would create unrealistic training samples. Document
this reasoning.

> **As built — geometric only. Radiometric jitter is deliberately excluded.**
>
> `src/training/augmentation.py` holds a frozen `AugmentationConfig` —
> deliberately a plain dataclass, since that is exactly what Hydra structured
> configs consume — and `PatchAugmentation`, which takes an optional
> `torch.Generator` so tests can reproduce a sequence while production relies on
> per-worker seeding. The implemented transforms are the dihedral group only:
> horizontal flip, vertical flip, rotate-90.
>
> **An earlier revision of this file argued for per-band contrast jitter, on the
> grounds that a global factor is "nearly a no-op" after normalization. That
> reasoning was backwards and is retracted.** Three reasons, strongest last:
>
> 1. **Published ablations point the other way.** Burgert, Hackel, Rota & Demir
>    (WACV 2026) compare a standard ColorJitter pipeline against a
>    geometric-only pipeline on multispectral RS imagery across six downstream
>    tasks: geometric-only wins by **up to 15 %** (k-NN) and **3–5 %** (linear
>    probe), and their ablation states that *"all channel augmentation
>    techniques except light Contrast or Sharpness adjustments decrease
>    downstream performance"*. The mechanism is that colour-space augmentations
>    disrupt the spectral information separating semantically similar classes —
>    exactly the Shrubland/Grassland/Cropland distinctions this AOI depends on.
> 1. **There is a physical-consistency criterion, and brightness fails it.**
>    Hackel et al., *Estimating Physical Information Consistency of Channel Data
>    Augmentation for Remote Sensing Images* (arXiv:2403.14547), score an
>    augmentation by whether the pixel-signature deviation it induces stays
>    inside the *natural temporal variation* of that pixel. Contrast, blur,
>    noise, posterize, sharpness and solarize stay inside; **brightness at
>    magnitude ≥ 6 and grayscale break out of it** — and augmentations that
>    exceed the threshold do not improve performance.
> 1. **This channel layout makes per-band jitter produce impossible samples.**
>    Each season is 10 reflectance channels (0–9) **plus NDVI/NDBI/NDWI at
>    10/11/12**; over 4 seasons the index channels sit at 10,11,12, 23,24,25,
>    36,37,38, 49,50,51. Independent per-band factors scale channel 6 (nir),
>    channel 2 (red) *and* channel 10 (NDVI) by different amounts, after which
>    **channel 10 is no longer the NDVI of channels 6 and 2**. That is not a
>    perturbation of reality; it is an internal contradiction inside one
>    training sample.
>
> Note the corollary, since it is the part that was misread: normalized
> differences are **invariant to a shared multiplicative gain** — that is
> precisely why NDVI is robust to illumination, sensor calibration and
> atmospheric attenuation. A global gain leaving the index channels untouched is
> therefore the *physically correct* behaviour, not a defect to engineer around.
> If radiometric augmentation is ever revisited, that is the only defensible
> form: one factor across the 40 reflectance channels, index channels untouched,
> off by default.
>
> **Honest limits of this evidence:** both papers study self-supervised
> pretraining evaluated by classification probing, not supervised segmentation,
> and Burgert et al. report the gap becomes *marginal under full fine-tuning* —
> which is nearer to this setting. So the claim is not "jitter is catastrophic".
> It is **no demonstrated upside, a documented downside risk, and a concrete
> physical inconsistency in this specific stack.** With 201 training patches a
> local ablation would be noise-limited anyway.
>
> **The stronger lever for this dataset**, if more augmentation is wanted: a
> Sentinel-2 3D-CNN LULC study found that augmenting *all* classes decreased
> performance while augmenting only under-represented classes helped. Given the
> Built-up (6.1 % train / 1.0 % val) and Shrubland (3.4 %) imbalance, rare-class
> oversampling beats radiometric jitter.
>
> The test that matters most: build features whose channel 0 *is* the label,
> then assert `features[0] == labels` after augmentation. A mismatched `dims`
> between the feature flip and the label flip trains against silently corrupted
> targets and surfaces only as mediocre mIoU.

#### 6.4 Training Loop

`src/training/trainer.py`:

```python
class Trainer:
    """Handles the training loop, logging, and checkpointing.

    Args:
        model: U-Net model
        train_loader: DataLoader for training patches
        val_loader: DataLoader for validation patches
        cfg: training config namespace
    """

    def train(self):
        for epoch in range(self.cfg.max_epochs):
            # --- Training ---
            train_loss = self._train_one_epoch()

            # --- Validation ---
            val_loss, val_miou, val_per_class_iou = self._validate()

            # --- Logging ---
            self._log_metrics(epoch, train_loss, val_loss, val_miou, val_per_class_iou)

            # --- Checkpointing ---
            if val_miou > self.best_miou:
                self.best_miou = val_miou
                self._save_checkpoint("best_model.pth")
                self.patience_counter = 0
            else:
                self.patience_counter += 1

            # --- Early stopping ---
            if self.patience_counter >= self.cfg.early_stopping_patience:
                logger.info(f"Early stopping at epoch {epoch}")
                break
```

**Key details:**

- **Optimizer:**
  `torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)`
- **Scheduler:**
  `torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=cfg.learning_rate, total_steps=total_batches)`
- **Mixed precision:** `torch.cuda.amp.GradScaler` + `torch.cuda.amp.autocast()`
  if GPU available
- **Logging:** TensorBoard. Log per-epoch: train_loss, val_loss, val_miou,
  learning_rate. Every 10 epochs: sample prediction image (RGB | ground truth |
  prediction side-by-side)
- **Checkpoint contents:**
  ```python
  {
      "epoch": epoch,
      "model_state_dict": model.state_dict(),
      "optimizer_state_dict": optimizer.state_dict(),
      "best_miou": best_miou,
      "config": cfg_dict,
  }
  ```

**CPU fallback configuration:**

- If no GPU: set `mixed_precision: false`, consider reducing patch size to
  128×128, reduce batch size to 4
- Document actual training time: "Trained on [hardware] for [N] epochs in [X]
  hours"

#### 6.5 Inference / Prediction Map

After training, produce the full LULC prediction map:

1. Load the best checkpoint
1. Tile the entire AOI composite into overlapping patches (use 50% overlap at
   inference to reduce edge artifacts)
1. For each patch: forward pass → softmax → argmax → predicted class per pixel
1. For overlapping regions: average the softmax probabilities before argmax
   (this smooths tile boundary artifacts)
1. Reassemble into a full-AOI prediction raster
1. Save as `outputs/geotiffs/prediction_unet.tif` — single-band uint8 GeoTIFF
   with the same CRS/transform as the composite

#### 6.6 Deliverables for Phase 6

- [ ] `outputs/models/best_model.pth` — best U-Net checkpoint
- [ ] `outputs/geotiffs/prediction_unet.tif` — full-AOI prediction map
- [ ] TensorBoard logs in `outputs/logs/`
- [ ] Training metadata logged: final epoch, best val mIoU, training time,
  hardware used
- [ ] Visual: prediction map plotted with class colors, saved to
  `outputs/figures/prediction_map.png`

______________________________________________________________________

### Phase 7: Validation and Metrics (Day 16–19)

**Objective:** Compute comprehensive metrics on the held-out spatial test set,
produce publication-quality figures, and perform basic error analysis.

> **Adjustments.** The script is `scripts/06_evaluate.py`. Everything comparing
> U-Net against Random Forest — the side-by-side IoU chart, the two-column
> accuracy table, the RF row in the prediction close-ups — has no second model
> to compare against and should be dropped or replaced. Useful substitutes:
> per-class IoU against per-class **pixel support**, and prediction close-ups
> showing ground truth versus prediction only.
>
> Treat test metrics as an **upper bound** on generalization until Phase 9
> measures whether the 2.56 km gap actually decorrelates the splits, and
> remember the label ceiling: WorldCover's own reported accuracy is roughly 75
> %, so a score approaching that says as much about the reference data as about
> the model.

#### 7.1 Metrics Suite

`src/validation/metrics.py` — all metrics computed from a confusion matrix:

```python
def compute_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, n_classes: int
) -> np.ndarray:
    """Full N×N confusion matrix. Rows = true, columns = predicted."""


def overall_accuracy(cm: np.ndarray) -> float:
    """Sum of diagonal / total."""


def per_class_precision(cm: np.ndarray) -> np.ndarray:
    """User's accuracy. Column-wise: cm[i,i] / sum(cm[:,i])."""


def per_class_recall(cm: np.ndarray) -> np.ndarray:
    """Producer's accuracy. Row-wise: cm[i,i] / sum(cm[i,:])."""


def per_class_f1(precision: np.ndarray, recall: np.ndarray) -> np.ndarray:
    """Harmonic mean of precision and recall."""


def per_class_iou(cm: np.ndarray) -> np.ndarray:
    """IoU per class: cm[i,i] / (sum(row_i) + sum(col_i) - cm[i,i])."""


def mean_iou(per_class_iou: np.ndarray) -> float:
    """Mean of per-class IoU (excluding classes with 0 pixels if needed)."""


def cohens_kappa(cm: np.ndarray) -> float:
    """Agreement adjusted for chance."""
```

**Unit tests (`tests/test_metrics.py`):**

- Perfect prediction → OA=1.0, all IoU=1.0, Kappa=1.0
- All predictions = class 0 → OA = class 0 frequency, IoU for class 0 > 0, IoU
  for other classes = 0
- Known confusion matrix from a textbook → verify Kappa matches

#### 7.2 Test Set Evaluation

`scripts/07_evaluate.py`:

1. Load test patches, run U-Net inference (no augmentation)
1. Collect all pixel-level predictions and ground truth
1. Compute full metrics suite
1. Repeat for RF baseline (load `rf_baseline.joblib`, predict on flattened test
   pixels)
1. Save results to `outputs/metrics/`:
   - `unet_test_metrics.json` — all scalar metrics
   - `rf_test_metrics.json` — same format for RF
   - `unet_confusion_matrix.npy` — raw matrix
   - `rf_confusion_matrix.npy`

#### 7.3 Figures

Generate and save to `outputs/figures/`:

1. **Confusion matrix heatmaps** (one for U-Net, one for RF):

   - Normalized (percentages), with raw counts annotated
   - Class names on axes, not numeric IDs
   - Colormap: Blues (light = low, dark = high)
   - Saved as `unet_confusion_matrix.png`, `rf_confusion_matrix.png`

1. **Per-class IoU bar chart**:

   - Side-by-side bars: U-Net vs RF for each class
   - Horizontal reference line at mIoU for each model
   - Saved as `iou_comparison.png`

1. **Accuracy summary table** (as a figure or markdown table for README):

   ```
   | Metric        | Random Forest | U-Net   |
   |---------------|---------------|---------|
   | Overall Acc.  | 0.XX          | 0.XX    |
   | Mean IoU      | 0.XX          | 0.XX    |
   | Cohen's Kappa | 0.XX          | 0.XX    |
   ```

1. **Prediction close-ups** — 3-4 example patches from the test set showing:

   - Row 1: RGB composite (true color)
   - Row 2: WorldCover ground truth
   - Row 3: U-Net prediction
   - Row 4: RF prediction
   - Choose examples that show: (a) a good classification, (b) a typical error,
     (c) U-Net outperforming RF (e.g., less salt-and-pepper noise), (d) a hard
     case
   - Saved as `example_predictions.png`

1. **Spatial error map** — full AOI:

   - Binary map: correct (gray) vs incorrect (red) per pixel
   - Or: error rate per block (aggregate accuracy per spatial block)
   - Helps identify geographic patterns in errors
   - Saved as `spatial_error_map.png`

#### 7.4 Basic Error Analysis

In `scripts/07_evaluate.py` or a separate section, compute and log:

- **Most confused class pairs:** from the confusion matrix, identify the top-3
  off-diagonal cells. Example: "23% of Grassland pixels were classified as
  Cropland." Explain WHY in the README (spectral similarity in winter, seasonal
  overlap in spring green-up).
- **Per-class accuracy difference (U-Net vs RF):** which classes benefited most
  from spatial context? Likely: Built-up (spatial patterns like road networks),
  Tree Cover (contiguous forest blocks). Document this.

#### 7.5 Deliverables for Phase 7

- [ ] `outputs/metrics/unet_test_metrics.json` and `rf_test_metrics.json`
- [ ] All 5 figures saved to `outputs/figures/`
- [ ] Error analysis notes drafted (these feed directly into the README
  discussion)

## Timeline Summary (Tier 1)

| Phase                      | Days | Deliverable                                     | State   |
| -------------------------- | ---- | ----------------------------------------------- | ------- |
| 0: AOI Selection           | 1    | `docs/00-aoi-selection.md`                      | done    |
| 1: Scaffolding             | 1-2  | Config system, environment, directory structure | done    |
| 2: S2 Download             | 2-3  | `data/raw/` populated                           | done    |
| 3: Composites + WorldCover | 3-4  | 4 seasonal GeoTIFFs, `worldcover_classes.tif`   | done    |
| 4: Patches + Split         | 2    | `data/patches/`, spatial split map              | done    |
| 5: RF Baseline             | —    | —                                               | dropped |
| 6: U-Net Training          | 5    | Trained model, prediction map                   | current |
| 7: Validation              | 3    | All metrics, figures, error analysis            | next    |
| 8: README + Polish         | 3    | Publication-ready repository                    | after 7 |
| 9: Data-quality statistics | 1    | Imbalance + SAC diagnostics                     | later   |
| 10: MLOps completion       | 2    | Hydra migration, DVC pipeline                   | later   |

Budget a 30% buffer for debugging data pipeline issues (API failures, CRS
misalignment, NaN propagation). Realistic total: **4-5 weeks part-time, 3 weeks
full-time.**

______________________________________________________________________

## Phase 9: Data-Quality Statistics (after the pipeline runs)

Following **Koldasbayeva et al. 2024**, *Challenges in data-driven geospatial
modeling for environmental research and practice*, Nat Commun 15:10700
(`10.1038/s41467-024-55240-8`), stage 2 of their pipeline. Deliverables:
`src/validation/imbalance.py`, `src/validation/autocorrelation.py`,
`scripts/07_assess_data_quality.py`, `docs/05-data-quality.md`.

**Imbalance.** Minority class percentage, imbalance ratio, Gini coefficient,
Shannon evenness, KL from uniform, and **Jensen-Shannon distance between
splits** for the label shift the class table above shows. Runs on
`patches_metadata.json`; no new dependencies.

> The paper states that "higher values of GI, SE, and KL indicate a higher
> imbalance". That is **inverted** for Shannon entropy and Gini impurity as
> standardly defined — both are maximal for a *balanced* distribution. Use the
> Gini **coefficient** (higher = more imbalanced) and Shannon **evenness**
> (higher = more balanced), and state the direction in every docstring, or the
> report will read backwards. Note also that KL-from-uniform equals
> `ln K * (1 - evenness)`, so the two carry identical information.

**Spatial autocorrelation.** Empirical variogram with a fitted spherical range,
Moran's I and Geary's C correlograms, and a label-agreement curve — all
evaluated **at the 2.56 km inter-split gap** to test whether the buffer
decorrelates the splits. One pair-sampling pass yields all three, because
Geary's C at lag h is the standardised semivariogram (`C(h) = γ(h) / s²`).
Labels are categorical, so use per-class indicator Moran's I and the agreement
curve, never Moran's I on class codes. Candidate libraries: `esda` + `libpysal`,
`scikit-gstat`.

This closes a gap `docs/04-spatial-autocorrelation.md` admits in writing:
*"There is no a specific formula that tells you how much buffer you have to
insert."* The answer is to measure it. Report the paper's counterpoint too — it
cites evidence that standard CV *overestimates* accuracy on clustered data while
spatial CV *underestimates* it, so the two bracket the truth rather than one
being correct.

**Not applicable, and worth saying why:** SMOTE, ADASYN, Borderline-SMOTE and
the GAN oversampling variants the paper covers at length are for tabular and
point data. Interpolating between pixel samples destroys the spatial structure a
U-Net exists to exploit. The segmentation analogues are class-weighted loss,
focal loss, and patch sampling weighted toward rare classes.

______________________________________________________________________

## Phase 10: MLOps Completion

- **Hydra migration of scripts 00–04**, so the repository stops carrying two
  configuration systems. Phase 6 introduces Hydra for training only; that split
  is explicitly temporary and should not ship in the README state.
- **DVC**: `dvc.yaml` chaining 00 -> 06 as pipeline stages with the data under
  DVC control. The pipeline is already a linear DAG of numbered scripts, so this
  is a natural fit and doubles as reproducible orchestration.
- **CI beyond lint and tests**: a smoke-train job on tiny fixtures.
- Deferred further: Docker + FastAPI or `mlflow models serve` for deployment;
  Evidently for drift monitoring, most likely as a README "next steps" note
  rather than built.

______________________________________________________________________

## Stack Decisions

| Concern           | Choice                                | Note                                      |
| ----------------- | ------------------------------------- | ----------------------------------------- |
| Experiment ledger | MLflow, local `mlruns/` + sqlite      | also the model registry for serving later |
| In-run curves     | TensorBoard                           | scalars, LR, prediction image panels      |
| Run configuration | Hydra + OmegaConf, structured configs | training first, 00–04 in Phase 10         |
| Data + pipeline   | DVC                                   | Phase 10                                  |
| CI                | GitHub Actions                        | lint + tests today                        |

TensorBoard and MLflow are not redundant: one is for watching a single run, the
other is the cross-run record plus the registry.

**Rejected, with the reasoning worth stating in the README:** Airflow, Prefect
and Kubeflow. This is a single-machine linear DAG and `dvc repro` covers it;
reaching for an orchestrator here would be résumé-padding rather than judgment.
Saying so demonstrates more than using one would.

**General preference:** recognisable industry-standard tooling over minimal
hand-rolled equivalents. Being able to read the stack is part of what this
repository demonstrates.

______________________________________________________________________

## Open Questions

- **Season/label year mismatch.** `[composites.seasons]` spans **2021-12-01 to
  2022-11-30**, while the labels are the **WorldCover 2021** product. Land cover
  is stable year to year, so this is defensible — but it is currently
  undocumented, and the original spec assumed calendar 2021 precisely to match
  WorldCover. Either realign the seasons or justify the offset explicitly in the
  README; do not leave it unstated.
- **Buffer adequacy is asserted, not measured**, until Phase 9 runs.
- **Label ceiling.** WorldCover's own reported accuracy is roughly 75 %. The
  model is trained and scored against imperfect reference data, so accuracy near
  that ceiling reflects the labels as much as the model. This is the argument
  for the Tier 2 CORINE cross-check.
- **Small training set.** 201 patches. Expect hyperparameter comparisons to be
  noise-limited, especially for the rare classes.
