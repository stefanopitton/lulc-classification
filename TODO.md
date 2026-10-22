2. Geometry — the numbers are exact, assert them

Raster is 5120×5120 at 10 m. 5120 / 1024 = 5 → 5×5 block grid. 1024 / 256 = 4 →
4×4 patches per block. 20×20 = 400 candidate patches. Validate divisibility at
startup and raise rather than silently truncating — this is the "AOI not a
multiple of block size" item already in your Future Works.

Also assert composite and labels share crs, transform, width, height before
doing anything.

3. Split assignment

25 blocks → 17 train / 4 val / 4 test (round(25 * frac), then push the remainder
into train so it sums to 25).

def assign_blocks(grid_size: int, fractions: dict[str, float], seed: int) ->
np.ndarray

Build the flat list of labels by count, shuffle with
np.random.default_rng(seed), reshape to (grid_size, grid_size). Deterministic
and re-runnable.

Then expand to the patch grid: split_grid = np.repeat(np.repeat(block_grid, 4,
axis=0), 4, axis=1) → (20, 20).

4. The buffer — this is the core of the decorrelation

Work on the 20×20 patch grid, not in metres:

radius = ceil(buffer_px / patch_size) # 100 / 256 -> 1

Drop patch (r, c) if any patch within Chebyshev distance radius has a different
split label. With radius=1 that's the 8-neighbourhood, and it guarantees a real
gap of ≥ 256 px = 2.56 km between splits, comfortably above your 1 km
requirement.

Two properties worth stating in the doc: it's equivalent in yield to the
inward-shrink the spec describes (974 px still only fits 3 patches), and it
keeps every surviving patch on the global 256 grid, which makes the split map
trivial to draw and the patches trivial to locate back in the raster.

Expect ~230–280 survivors out of 400. Log the exact number.

5. Extraction loop — read block-aligned, once

The composite is tiled at 1024×1024. Reading a 256×256 window forces
decompression of the enclosing 1024 block, so a naive per-patch loop
decompresses each block up to 16 times. Instead:

for each of the 25 blocks:\
read composite block once -> [52, 1024, 1024] read label block once -> \[1024,
1024\]\
for each of the 16 patches inside: skip if dropped by buffer\
slice, check NaN fraction, write .npy if split == "train": accumulate subsampled
pixels

One pass, 25 reads. Write to data/patches/{split}/patch\_{i:04d}\_input.npy
(float32 [52,256,256]) and \_label.npy (uint8 [256,256]).

Drop a patch if its NaN fraction exceeds max_nan_fraction. Given measured NaN is
~1e-5, this should never fire — log it if it does, because that would mean
something is wrong upstream.

6. Normalization — compute now, apply later

Store raw values in the .npy files. Accumulate statistics only from train
patches: patch[:, ::4, ::4] → [52, 4096] per patch, concatenate → [52, ~800k],
then np.nanpercentile(axis=1) for p1/p99 and np.nanmedian per band.

Write all three to data/patches/normalization_params.json, keyed by band index.

Put the application in src/preprocessing/normalization.py:

def apply_normalization(patch: np.ndarray, params: NormalizationParams) ->
np.ndarray clip to [p1, p99] → scale to [0, 1] → fill remaining NaN with the
normalized per-band median.

def apply_normalization(patch: np.ndarray, params: NormalizationParams) ->
np.ndarray clip to [p1, p99] → scale to [0, 1] → fill remaining NaN with the
normalized per-band median.

def apply_normalization(patch: np.ndarray, params: NormalizationParams) ->
np.ndarray clip to [p1, p99] → scale to [0, 1] → fill remaining NaN with the
normalized per-band median.

Keeping raw on disk means you can change the scheme without re-extracting 3.4
GB, and both the RF baseline and the U-Net share one code path. Memory for the
accumulator is ~170 MB — fine.

7. Label remap

Current labels are 1–9 with 7 (snow/ice) absent, so IDs aren't contiguous and
CrossEntropyLoss will break. Derive the mapping at runtime rather than
hardcoding: read the full label raster once (26 MB), np.unique, build a
256-entry LUT raw -> 0..7, apply with lut[block].

Map raw 0 (nodata) to 255 and treat it as ignore_index. The histogram says there
are zero such pixels, so assert that count is 0 and log if not.

Persist to data/patches/dataset_metadata.json: the LUT, class names pulled from
cfg.worldcover.class_names, the block assignment grid, and per-split pixel
counts per class (accumulate np.bincount while writing).

8. Outputs

- outputs/figures/spatial_split_map.png — 20×20 patch grid coloured by split,
  dropped patches in grey, 5×5 block boundaries drawn on top. For the
  background, do a decimated read (out_shape=(512,512)) of the JJA RGB: season
  index 2 → band offset 26 → rasterio 1-based bands 29 (B04), 28 (B03), 27
  (B02).
- Reporter entries (you already have the pattern from script 02): block
  assignment, patches kept/dropped per split, per-split class distribution.

9. Tests — tests/test_patches.py

- assign_blocks is deterministic for a fixed seed and produces exactly 17/4/4.
- Buffer rule: hand-build a small split grid, assert every kept patch has no
  differing-split neighbour within radius.
- Buffer with a uniform grid drops nothing; with a checkerboard drops
  everything.
- apply_normalization: p1/p99 clipping bounds output to [0,1]; a NaN input
  becomes the normalized median.
- Label LUT round-trips 1–9 → 0–7 and sends 0 → 255.

10. One thing this leaves open

Phase 4.3 (src/data/patch_dataset.py, the torch.utils.data.Dataset) can't be
written — torch isn't in pyproject.toml. Everything above is torch-free and
feeds the RF baseline directly. Add torch when you start Phase 6; the Dataset is
then ~30 lines wrapping apply_normalization.

Suggested order: config + paths → src/data/patches.py (assignment + buffer, pure
functions, testable without any raster) → tests → scripts/04_extract_patches.py
→ normalization module → figure.

## Future development

1. Can we use the model to predict missing season composites? Like the DJF when
   the other three are provided?
1. Can we use an encode for the first part of the U-Net, and a GAN for the last
   part of the U-Net?
1. Can we use bayesian optimization to understand where to augment data?
