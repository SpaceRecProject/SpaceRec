<div align="center">

# SpaceRec

**Predicting high resolution gene expression and cell type composition in spatial transcriptomic**

[Notebook](spacerec/notebooks/spacerec.ipynb) · [API](#api) · [Workflow](#workflow)

</div>

---

SpaceRec learns dense spatial predictions from registered tissue images and
spot-level spatial transcriptomics. The primary BRCA workflow uses H&E and
Visium, while the cerebellum variant demonstrates transfer to multichannel
fluorescence and xDBiT without changing the two-stage biological formulation.

## Repository layout

```text
SpaceRec/
├── spacerec/                    # active Python package
│   ├── notebooks/
│   │   ├── spacerec.ipynb                  # Visium plus H&E
│   │   └── cerebellum_openphenom.ipynb    # xDBiT plus fluorescence
│   ├── dbit.py                 # validated cerebellum workflow adapter
│   ├── deconv/
│   ├── gridembedding/
│   ├── mask/
│   ├── model/
│   ├── evaluation/
│   └── rctd_ref/
├── resources/brca/              # BRCA inputs and generated outputs
└── resources/cerebellum/        # C2/C3 inputs and generated outputs
```

The active import is:

```python
import spacerec.api as spacerec
```

## BRCA data

Download the BRCA data from:

```text
https://zenodo.org/records/23265742
```

Organize the files under `resources/brca`:

```text
resources/brca/
├── visium/
│   ├── st_filtered_feature_bc_matrix.h5
│   ├── tissue_positions.csv
│   ├── scalefactors_json.json
│   └── spatial/tissue_hires_image.png
├── he/he.tif
├── sc_ref/scRNA_adata_reannotated.h5ad
├── deconv/deconv.csv
├── truth/
└── config/brca_type_merge_17to11.json
```

Generated files remain in the same resource tree:

```text
resources/brca/
├── deconv/rctd_ref/
├── gene_list/
├── embedding/
├── mask/
├── model_pred/
│   ├── stage1_grid_type.csv
│   └── train/
└── Evaluation/
```

## Environment

The project uses the existing Python environment `spacerec_env` and a separate
R environment for RCTD:

```bash
conda activate spacerec_env
export SPACEREC_R_ENV="$HOME/.conda/envs/spacerec_r_env"
```

Validate the package and core runtimes from the repository root:

```bash
python -c "import spacerec.api as spacerec; print(spacerec.__file__)"
python -c "import torch; print(torch.cuda.is_available())"
"$SPACEREC_R_ENV/bin/Rscript" -e "library(Matrix); library(Seurat); library(spacexr); library(hdf5r)"
```

Training and full image embedding should run inside an allocated Slurm compute
job with a GPU. Plotting and lightweight inspection can run on a CPU compute
node. The notebook can discover GPUs assigned to the current Slurm job when
`CUDA_VISIBLE_DEVICES` is absent.

## Notebooks

### Existing spatial transcriptomics data

Open:

```text
spacerec/notebooks/spacerec.ipynb
```

This is the main BRCA notebook. It starts from existing Visium, H&E, and
single-cell reference inputs. It reuses the supplied deconvolution proportions
after validation and regenerates the expression reference and downstream
outputs. Stage 1 and Stage 2 write grid-level outputs only; cell aggregation is
not performed in these training cells.

### xDBiT with multichannel fluorescence

Open:

```text
spacerec/notebooks/cerebellum_openphenom.ipynb
```

Download the C2 and C3 cerebellum resources from
[Google Drive](https://drive.google.com/open?id=1ETUmzOSuwRvY8neZKvOa8dkV7Llu1EaS)
and place them under `resources/cerebellum/`.

This variant applies SpaceRec to the C2 and C3 adult mouse cerebellum sections
from xDBiT, which measures transcriptomes in 50-µm square spots paired with
registered fluorescence images. It replaces Visium with xDBiT and H&E with the
DAPI, phalloidin, and CD31 channels. A frozen OpenPhenom microscopy encoder
produces the image-grid representation; channel features are averaged, and the
local and global representations are concatenated into a 768-dimensional
embedding. Stage 1 remains composition-supervised, Stage 2 remains anchored to
the expression reference, and predictions use the same dense 30-pixel grid.
See [Wirth et al.](https://doi.org/10.1038/s41467-023-37111-w) for xDBiT and
[Kraus et al.](https://doi.org/10.1109/CVPR52733.2024.01117) for OpenPhenom.

The notebook follows the same public API sequence as the BRCA notebook:

```python
spacerec.rctd_ref(dataset="cerebellum", ...)
spacerec.ge(dataset="cerebellum", model="openphenom", ...)
spacerec.mask(dataset="cerebellum", ...)
spacerec.stage1(dataset="cerebellum", ...)
spacerec.stage2(dataset="cerebellum", ...)
spacerec.plottype(...)
spacerec.plotexpr(...)
```

`spacerec/dbit.py` routes these calls to the validated cerebellum workflow and
publishes the results in the standard SpaceRec layout rather than a separate
notebook run directory:

```text
resources/cerebellum/C2/
├── dbit/
├── deconv/
├── reference/
├── embedding/
├── mask/
└── model_pred/
    └── train/metrics/windows/
```

The window visualization is generated through `spacerec.plottype(...)` and
`spacerec.plotexpr(...)`, as in the main notebook. The representative
`Slc17a7` and `Gad1` maps provide interpretable readouts of excitatory and
inhibitory neuronal programs in adult mouse cerebellum
([Kozareva et al.](https://doi.org/10.1038/s41586-021-03220-z)).

## Workflow

| Step | Operation | Main output |
| --- | --- | --- |
| 1 | Validate supplied deconvolution and build the RCTD expression reference | `deconv/rctd_ref/rctd_reference_merged11.npy` |
| 2 | Extract dense Virchow2 grid features and build the H&E tissue mask | `embedding/grid_embedding_train_filtered.h5` |
| 3.1 | Train the router and cell-type model | Stage 1 checkpoint and `model_pred/stage1_grid_type.csv` |
| 3.2 | Train the expression model from the Stage 1 checkpoint | Stage 2 checkpoint, `grid_type.csv`, and `grid_expr.h5ad` |
| 4 | Plot cell type and gene expression for an editable H&E bbox | `model_pred/train/metrics/windows/<window>/` |

### Step 1: deconvolution and expression reference

The supplied spot proportions are validated against the Visium barcodes and
must be finite, nonnegative, and row-normalized. The expression reference uses
the single-cell reference and Visium gene space:

```python
spacerec.rctd_ref(...)
```

$$
x_s \approx l_s \sum_k p_{s,k} r_k,
\qquad p_{s,k}\ge 0,
\qquad \sum_k p_{s,k}=1.
$$

### Step 2: grid embedding and H&E mask

```python
spacerec.ge(...)
spacerec.mask(...)
```

The current configuration concatenates the Virchow2 class token and local tile
features:

$$
h_g=[t_g;u_g]\in\mathbb{R}^{3840}.
$$

For Virchow2 ablations, `concat_local` and `concat_nbr` independently control
same-patch tile and neighbor features. Their defaults remain `True` and `False`:

| `concat_local` | `concat_nbr` | Features | Dimension |
| --- | --- | --- | --- |
| `True` | `False` | Grid token + same-patch tile (default) | 3840 |
| `False` | `False` | Grid token only | 1280 |
| `True` | `True` | Grid token + same-patch tile + neighbors | 6400 |
| `False` | `True` | Grid token + neighbors | 3840 |

Use `spacerec.ge(..., concat_local=False, concat_nbr=False)` for grid tokens
only, or `--no-concat-local` with the embedding CLI. Feature keys and H5/JSON
dimension metadata follow the selected features. Train each ablation with its
own embeddings and checkpoints. The OpenPhenom cerebellum workflow is unchanged.

The H&E mask removes background grids before training.

### Step 3.1: cell-type training

```python
spacerec.stage1(..., agg=False)
```

Grid probabilities are pooled to the Visium spot level for supervision:

$$
\hat{p}_s=\frac{1}{|G_s|}\sum_{g\in G_s}\hat{q}_g.
$$

Stage 1 writes the best router checkpoint and grid-level cell-type
probabilities.

### Step 3.2: expression training

```python
spacerec.stage2(..., stage1_checkpoint=..., agg=False)
```

Grid expression is summed to the spot level:

$$
\hat{x}_s=\sum_{g\in G_s}\hat{x}_g.
$$

The model combines expression and cell-type supervision:

$$
\mathcal{L}_{expr}
=\mathrm{Huber}\left(\log(1+\hat{x}_s),\log(1+x_s)\right),
$$

$$
\mathcal{L}_{type}
=\alpha\mathcal{L}_{conf}
+(1-\alpha)D_{\mathrm{KL}}(p_s\parallel\hat{p}_s).
$$

### Step 4: inspect grid predictions

```python
spacerec.plottype(..., window=(x0, y0, x1, y1))
spacerec.plotexpr(..., window=(x0, y0, x1, y1), gene="KRT5")
```

## Current BRCA settings

| Component | Setting | Value |
| --- | --- | --- |
| Grid embedding | `patch_size` | `288` px |
| Grid embedding | `stride` | `72` px |
| Grid output | grid spacing | `18` px |
| Grid embedding | feature dimension | `3840` |
| Grid embedding | neighbor features | disabled |
| Stage 1 and 2 | `projection_dim` | `2048` |
| Stage 1 and 2 | `batch_size` | `4` |
| Stage 1 | epochs | `70` |
| Stage 2 | epochs | `70` |
| Stage 1 and 2 | cell aggregation | disabled |

## API

```python
import spacerec.api as spacerec

spacerec.rctd_ref(...)  # expression reference from single-cell and Visium data
spacerec.ge(...)        # dense Virchow2 grid embeddings
spacerec.mask(...)      # H&E tissue mask and filtered training embeddings
spacerec.stage1(...)    # router and grid cell-type predictions
spacerec.stage2(...)    # grid cell-type and expression predictions
spacerec.agg(...)       # optional grid-to-cell aggregation
spacerec.plottype(...)  # grid-level cell-type visualization
spacerec.plotexpr(...)  # grid-level expression visualization
```

Cell-level outputs can be generated separately with `spacerec.agg(...)` when a
polygon file is available. The main existing-data notebook keeps aggregation
separate from both training stages.

## Main outputs

```text
resources/brca/model_pred/
├── stage1_grid_type.csv
└── train/
    ├── model/stage1_router/checkpoints/best.ckpt
    ├── model/stage2_expression/checkpoints/best.ckpt
    ├── grid_predictions.h5
    ├── grid_type.csv
    ├── grid_expr.h5ad
    └── metrics/windows/
```
