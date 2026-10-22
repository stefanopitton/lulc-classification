______________________________________________________________________

### Phase 8: README and Final Polish (Day 19–22)

**Objective:** Write the README that makes the project hireable. This is not an
afterthought — it's the primary deliverable that a reviewer will actually read.

#### 8.1 README Structure

```markdown
# Sentinel-2 Land Use / Land Cover Classification with U-Net
## Multi-Temporal Deep Learning with Rigorous Spatial Validation

### Summary
One paragraph: what data, what model, what result, what makes this project different
(the validation rigor and honest analysis).

### Study Area
- Map figure (spatial_split_map.png)
- Why this AOI was chosen (link to docs/aoi_selection.md)
- Class distribution table and bar chart

### Data and Feature Engineering
- Sentinel-2 L2A: N scenes across 2021, cloud-masked using SCL
- Seasonal median composites: 4 seasons × 13 features = 52 channels
- Explain WHY seasonal composites (phenology captures crop-grassland distinction)
- Explain WHY median (robust to residual cloud contamination)

### Model
- U-Net architecture (ASCII or Mermaid diagram)
- Parameter count, input/output dimensions
- Training: weighted CE loss, AdamW, OneCycleLR, early stopping
- Augmentation choices and rationale
- Baseline: Random Forest (100k pixel subsample, 200 trees)

### Validation Strategy
- Spatial block split with 1 km buffer — and WHY (cite spatial autocorrelation literature)
- Metrics: OA, mIoU, Kappa, per-class precision/recall/F1
- [Tier 2: CORINE independent validation — different resolution, different era, different classes]
- [Tier 3: LUCAS field survey points]

### Results
- Accuracy summary table (U-Net vs RF)
- Confusion matrix heatmap (U-Net)
- Per-class IoU comparison bar chart
- Example prediction close-ups (4 panels)
- Spatial error map

### Discussion
THIS IS THE MOST IMPORTANT SECTION. Write 500-800 words covering:
- Which classes are hardest and why? (spectral ambiguity, seasonal confusion)
- What does the U-Net gain over RF? (spatial context, reduced salt-and-pepper)
- Where does the model fail? (transition zones, mixed pixels, class definition ambiguity)
- Is the model just memorizing WorldCover? (initial analysis — full answer in Tier 2)
- What would improve results? (more data, attention mechanisms, higher resolution)
- Honest limitations and next steps

### Reproducibility
- Environment setup (conda/pip)
- Step-by-step commands to run the full pipeline
- Hardware used and training time

### Data Sources and Attribution
- Copernicus Sentinel-2: [license text]
- ESA WorldCover: [citation]
- [Tier 2: CORINE CLC 2018 citation]

### References
- Ronneberger et al., 2015 (U-Net)
- Zanaga et al., 2022 (ESA WorldCover)
- Kattenborn et al., 2022 or Ploton et al., 2020 (spatial validation)
```

#### 8.2 Code Quality Pass

Before calling Tier 1 done:

- [ ] Run `ruff check src/` — fix all linting errors
- [ ] Run `black src/ scripts/ tests/` — format everything
- [ ] Run `isort src/ scripts/ tests/` — sort imports
- [ ] Run `pytest tests/` — all tests pass
- [ ] Remove all `print()` from `src/` — use `logging` throughout
- [ ] Verify all function signatures have type hints
- [ ] Verify all public functions have Google-style docstrings
- [ ] `.gitignore` excludes `data/`, `outputs/models/`, `outputs/geotiffs/`,
  `*.npy`, `*.tif`, `__pycache__/`
- [ ] Commit history is clean with meaningful messages (squash WIP commits if
  needed)

#### 8.3 Deliverables for Phase 8

- [ ] README.md complete with all sections, embedded figures, honest discussion
- [ ] All code quality checks pass
- [ ] Repository is in a state where `git clone` + `conda env create` +
  `python scripts/01_download_s2.py` through `07_evaluate.py` reproduces the
  results
- [ ] `CLAUDE.md` updated with project decisions and context

______________________________________________________________________

## Tier 1 Complete — Decision Point

At this point, you have a complete portfolio project. Before starting Tier 2,
assess:

1. **Time remaining:** Tier 2 adds ~5-7 days, Tier 3 adds another ~5-7 days
1. **Results quality:** Is the U-Net meaningfully better than RF? If not,
   diagnose why before adding more validation layers
1. **Energy and motivation:** A polished Tier 1 beats a rushed Tier 1+2

If proceeding to Tier 2, the additions are:

______________________________________________________________________

## Tier 2 — Outline (detail when you reach this point)

### Independent Validation Source — Decide Between CORINE and a 10m Alternative

CORINE CLC's 25 ha minimum mapping unit and multi-year temporal gap to 2021 make
it an easy product to "beat," which weakens the comparison. As of 2026, two more
contemporaneous 10m options exist and are worth considering instead (or in
addition):

- **Esri / Impact Observatory Sentinel-2 LULC Time Series** — annual 10m maps,
  extended through 2023, trained independently of WorldCover on the same
  satellite source. A genuine second opinion at matching resolution.
- **Copernicus LCFM Global Dynamic Land Cover** — ESA's newer 10m dynamic land
  cover service (2020–2026), the closer spiritual successor to WorldCover.

Either gives a "do two independently-trained 10m classifiers agree with mine?"
comparison, vs. CORINE's "does my fine model agree with a coarser, older
product?" Decide which to use when Tier 2 actually starts; this does not change
Tier 1 scope, which still uses WorldCover 2021 as the training label (it's the
only product matching the 2021 imagery year).

#### CORINE Independent Validation (if CORINE is chosen)

- Download CORINE CLC 2018, rasterize to 10m
- Build class mapping table (CORINE Level-3 → your scheme), document in
  `config/class_mappings.yaml`
- Compute same metrics as Phase 7 but against CORINE
- **Expected: lower agreement.** Write a paragraph explaining why (MMU mismatch,
  temporal gap, class definition differences)

### WorldCover Disagreement Analysis

- Map pixels where U-Net ≠ WorldCover in the test region
- Categorize disagreements: where is U-Net wrong? Where is WorldCover wrong?
  Where is it ambiguous?
- Manually inspect 50-100 random disagreement pixels against Google Earth / Bing
  imagery
- Report as a table: "Of 100 disagreements checked, N were U-Net errors, M were
  WorldCover errors, K were ambiguous"
- This is the "student vs teacher" analysis — genuinely publishable insight

### Additional Figures

- Disagreement map (full AOI)
- CORINE confusion matrix
- Updated accuracy table with three columns: U-Net vs WorldCover test, U-Net vs
  CORINE, WorldCover vs CORINE

______________________________________________________________________

## Tier 3 — Outline (detail when you reach this point)

### LUCAS Field Survey Validation

- Download LUCAS 2022 points from Eurostat
- Filter to AOI, map LUCAS land cover codes to your scheme
- Extract predicted class at each point, compute point-based accuracy
- Requires ≥50 points to be statistically meaningful — check before investing
  time

### Streamlit Dashboard

- Map tab with folium: RGB, prediction, WorldCover, disagreement layers
- Metrics tab: confusion matrices, IoU chart
- Training tab: loss curves from TensorBoard logs
- Exploration tab: click pixel → show temporal NDVI profile + softmax
  probabilities

______________________________________________________________________
