# LUAD FF H&E / Cellpose cell types / RCTD spot pies

Interactive viewer for every completed LUAD fresh-frozen section from the
SpaceRec finetune-mu experiment. Uses the visual style of the Owkin viewer.

The base layer is the pure original section H&E. The covering image is a
white-background pure cell type image matching `whole_image_types.png`, with
no H&E pixels. It contains the current Cellpose nuclear polygons, colored using
the existing per-section SpaceRec Stage 1 predictions and palette. The default
covering opacity is 100%; lowering the optional opacity blends this complete
white-background type image over H&E. Cellpose segments nuclei; the type
assignments come from polygon/grid intersection-area-weighted SpaceRec
probabilities. Gray nuclei have no covered grid prediction.

A third, independent layer draws a circle at each measured Visium spot, with
pie sectors proportional to its original RCTD deconvolution values. All 13
types use the same colors as the Cellpose type layer. The stacking order is
pure H&E → white-background cell type image → spot pies. Both covering layers
are enabled by default and have separate visibility and opacity controls. The
swipe divider affects the cell type image; pies remain above both sides and
both side-by-side panes. Turning cell types off shows spot pies directly on H&E.

Spot centers join original barcodes to `pxl_col_in_fullres` (X) and
`pxl_row_in_fullres` (Y). Circle diameter is `spot_diameter_fullres` from the
section's Visium scalefactors. Every original nonnegative proportion is retained;
only floating-point row-sum roundoff is normalized to close each circle.

No cell names, IDs, annotations or legends are drawn into the image canvas or
PNG export. Type counts and the color legend appear outside the images.

Controls: section selector and previous/next buttons; swipe reveal; independent
type and spot opacity/visibility; synchronized side-by-side views; scroll or buttons to zoom; drag
to pan; double-click to zoom; reset; image-only PNG export of the current view.
The divider supports arrow keys, Home and End. The canvas supports arrow-key
panning, +/- zoom and 0 to fit. Sections can be linked with `?slide=LUAD_No_1`.

The pyramids retain original H&E dimensions, contain 1024px tiles, and load only
the tiles needed for the current view. H&E uses JPEG quality 84; overlays use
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

18 completed sections; 2,247,271 nuclei (2,199,184 with covered grid predictions)
and 45,968 RCTD spots. `spot_summary.json` records per-section counts and radii.

LUAD_No_1, LUAD_No_14, LUAD_No_16, LUAD_No_17, LUAD_No_2, LUAD_No_3, LUAD_No_4, LUAD_No_5, TSU-19_a-1, TSU-19_a-2, TSU-19_b-1, TSU-19_b-2, TSU-20_1, TSU-20_2, TSU-21, TSU-22, TSU-23, TSU-25.

Validation checks all original type counts, the full tile inventory, dimensions,
original colors, pure-type palette pixels, H&E reveal equality, zoom/pan,
PNG export, and responsive layout.
