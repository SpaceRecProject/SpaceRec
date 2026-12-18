# LUAD FF H&E / Cellpose cell types / RCTD spot pies

Interactive viewer for every completed LUAD fresh-frozen section from the
SpaceRec finetune-mu experiment. Uses the visual style of the Owkin viewer.

There are three independent images, all in original H&E coordinates:

- **H&E:** the pure original section image.
- **Cell types:** Cellpose nuclear polygons colored by the existing SpaceRec
  Stage 1 predictions, on white, matching `whole_image_types.png` without its
  embedded title or legend. No H&E or pie charts are included. Gray nuclei have
  no covered grid prediction. Types come from polygon/grid intersection-area
  weighting of SpaceRec probabilities.
- **Spot deconv:** original RCTD pie charts on white. Each circle represents
  one measured spot and all 13 source proportions. No H&E or cell polygons are
  included. Type colors match the cell type image.

Choose any of the three pairs (H&E / cell types, H&E / spot deconv, cell types /
spot deconv) for swipe comparison or synchronized side-by-side display. The
default swipe opacity is 100%; its optional opacity slider blends only the
selected complete right image for comparison. Side-by-side and single-image
views always show pure independent images. Single-image mode selects any of
the three images for standalone viewing and PNG export.

Spot centers join original barcodes to `pxl_col_in_fullres` (X) and
`pxl_row_in_fullres` (Y). Circle diameter is `spot_diameter_fullres` from the
section's Visium scalefactors. Every original nonnegative proportion is retained;
only floating-point row-sum roundoff is normalized to close each circle.

No cell names, IDs, annotations or legends are drawn into the image canvas or
PNG export. Type counts and the color legend appear outside the images.

Controls: section selector and previous/next buttons; three image pairs; swipe
reveal and comparison opacity; synchronized side-by-side views; single-image
selection; scroll or buttons to zoom; drag to pan; double-click to zoom; reset;
image-only PNG export of the current view.
The divider supports arrow keys, Home and End. The canvas supports arrow-key
panning, +/- zoom and 0 to fit. Sections can be linked with `?slide=LUAD_No_1`.

The pyramids retain original H&E dimensions, contain 1024px tiles, and load only
the tiles needed for the current view. H&E uses JPEG quality 84; new tiles receive lossless entropy optimization with
verified identical decoded RGB pixels. Overlays use
lossless indexed PNG with the original 14 colors and transparent background.
No inference, segmentation, relabeling or nearest-neighbor filling is done by
the viewer. Sections without completed Cellpose type results are excluded.

## Rebuild

Run on an allocated compute node with the original SpaceRec workspace available:

```bash
pip install numpy opencv-python-headless Pillow tifffile ijson
SPACEREC_ROOT=/path/to/spacerec SPACEREC_SITE=/path/to/output/luad-ff python tools/build_assets.py
SPACEREC_ROOT=/path/to/spacerec SPACEREC_SITE=/path/to/output/luad-ff python tools/build_spots.py
```

Source contracts:

```
resources/luad_ff/<section>/he/he.tif
experiment/MOE_phi_rctd_ref_singlel_finetune_mu/results/luad_ff/<section>/type/cellpose_cells/
  summary.json
  cell_type_colors.json
  cell_types.geojson
experiment/MOE_phi_rctd_ref_singlel_finetune_mu/results/luad_ff/<section>/rctd/proportions.csv
resources/luad_ff/<section>/visium/tissue_positions.csv
resources/luad_ff/<section>/visium/scalefactors_json.json
```

The builder follows the current `cellpose_cells` symlink, checks complete and
validated status, verifies the polygon count and every type count, and verifies
matching pyramid dimensions. Existing successful builds are resumable.

## Published cohort

All 36 completed sections; 3,778,250 nuclei (3,708,394 with covered grid
predictions) and 76,623 RCTD spots. `spot_summary.json` records per-section
counts and radii. The 69,856 nuclei without covered predictions remain gray.

LUAD_No_1, LUAD_No_14, LUAD_No_16, LUAD_No_17, LUAD_No_2, LUAD_No_3,
LUAD_No_4, LUAD_No_5, TSU-19_a-1, TSU-19_a-2, TSU-19_b-1, TSU-19_b-2,
TSU-20_1, TSU-20_2, TSU-21, TSU-22, TSU-23, TSU-24, TSU-25, TSU-26,
TSU-27_1, TSU-27_2, TSU-28_1, TSU-28_2, TSU-30, TSU-31, TSU-32, TSU-33,
TSU-34, TSU-35, TSU-36, TSU-37, TSU-38, TSU-39, TSU-40, TSU-41.

Validation checks all original type counts, tile inventory, dimensions, original
colors, pure-type palette pixels, white background outside pie circles, source
sector coordinates/colors, all three pairwise swipe endpoints against each
standalone image, independent side views, standalone PNG exports, zoom/pan,
and responsive layout.
