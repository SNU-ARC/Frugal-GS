# Frugal-GS: Democratizing Large-Scale 3DGS Training via Locality-Diversity Aware Image Reordering and Attribute-wise Sparse Adam [[Paper](https://arxiv.org/abs/2612.06914)]

<div align="center">

<img src="assets/figure1.svg" alt="Paper Figure 1: peak GPU memory and training throughput on the SZIIT scene" width="80%">

<em>Figure 1 from the paper: peak GPU memory and training throughput on SZIIT, with comparable rendering quality.</em>

</div>

Large-scale 3D Gaussian Splatting can exceed the memory of a single GPU. CPU offloading makes training possible, but moving Gaussian parameters and updating them on the CPU can be expensive. **Frugal-GS** reduces both costs by avoiding redundant work:

- **Locality-Diversity Aware Image Reordering (LDR)** improves Gaussian reuse across training views while preserving viewpoint diversity, reducing CPU–GPU communication.
- **Attribute-wise Sparse Adam (ASA)** applies sparse updates to opacity and spherical harmonics while keeping dense updates for geometry, reducing CPU optimizer work.

The paper reports geometric mean training speedups of **1.57× over CLM** and **1.26× over GS-Scale** across six large-scale scenes, while preserving rendering quality. These compare CLM with LDR + ASA to CLM, and GS-Scale with ASA to GS-Scale, respectively; see the [paper](https://arxiv.org/abs/2612.06914) for the evaluation and hardware conditions.

## Choose a backend

| Backend | Configuration | Trainer and options |
|:--|:--|:--|
| **CLM-GS** | Baseline / LDR / ASA / LDR + ASA | [`code/clm_gs/train.py`](code/clm_gs/train.py), with `--dataset_reordering` for LDR and `--partial_sparse_adam` for ASA |
| **GS-Scale** | Baseline | [`simple_trainer_hybrid_opt3.py`](code/gs_scale/examples/simple_trainer_hybrid_opt3.py) |
| **GS-Scale** | ASA | [`simple_trainer_hybrid_opt3_partial_sparse_adam.py`](code/gs_scale/examples/simple_trainer_hybrid_opt3_partial_sparse_adam.py) |

GS-Scale provides separate trainer files for baseline and ASA; the ASA trainer enables its optimizer path directly. The two backends use **separate Conda environments**.

## Getting started

### 1. Install

Install Conda, the CUDA 12.4 toolkit (including `nvcc`), and a C++ build toolchain (`gcc`/`g++` and `make`) before building the native extensions. The PyTorch CUDA wheel alone does not include the compiler. Then clone the repository and choose a backend environment:

```bash
git clone https://github.com/SNU-ARC/Frugal-GS.git
cd Frugal-GS
```

<details>
<summary><strong>CLM-GS installation</strong></summary>

```bash
conda env create -f environments/clm_gs.yml
conda activate clm_gs

cd code/clm_gs
pip install --no-build-isolation ./submodules/clm_kernels
pip install --no-build-isolation ./submodules/cpu-adam
pip install ./submodules/fast-tsp
pip install --no-build-isolation ./submodules/gsplat
pip install --no-build-isolation ./submodules/simple-knn
pip install --no-build-isolation ./reorder_ops
cd ../..
```

</details>

<details>
<summary><strong>GS-Scale installation</strong></summary>

```bash
conda env create -f environments/gs_scale.yml
conda activate gsplat

# Tested CUDA build toolchain (GCC 12 and CUDA toolkit 12.4 must be installed).
export CC=gcc-12 CXX=g++-12
export CUDA_HOME=/usr/local/cuda-12.4
export PATH="$CUDA_HOME/bin:$PATH"

pip install --no-build-isolation -r code/gs_scale/examples/requirements.txt
pip install --no-build-isolation ./code/gs_scale
pip install --no-build-isolation ./code/gs_scale/cpu_adam
```

</details>

The recorded paper environment used Ubuntu 24.04.4, an Intel Core i9-13900K, 64 GB system RAM, and an NVIDIA RTX 4090 with 24 GB GPU memory. CLM-GS used PyTorch 2.6.0 with CUDA 12.4, while GS-Scale used PyTorch 2.2.0 with CUDA 12.1 and Intel Extension for PyTorch 2.2. Native extensions must be built for the target environment. See the detailed setup and data notes below.

### 2. Prepare the data

Prepare Mill19, GauU Scene, and MatrixCity as described below. The experiments expect images and COLMAP data under a common data root. Datasets, checkpoints, training logs, and rendered images are not included in this repository.

```text
DATA_ROOT/
├── mill19/{rubble-pixsfm,building-pixsfm}/
├── GauU_Scene/{LFLS,SZIIT,SZTU}/
└── MatrixCity/aerial/
```

The preparation guide covers scene-specific splits, scaling, and validation. Paths shown in the documentation are examples and should be replaced with your own.

### 3. Train a scene

From the repository root, run one of the following examples on the prepared Rubble scene. These use the paper's 200,000-step settings and write to the output path you specify.

**CLM-GS with LDR + ASA:**

```bash
conda activate clm_gs
cd code/clm_gs
DATA_ROOT=/path/to/3DGS CUDA_VISIBLE_DEVICES=0 python train.py rubble \
  --bsz 8 --seed 0 --iterations 200000 --test_iterations 200000 \
  --mcmc --max_cap 6000000 --continue_after_measurement \
  --dataset_reordering --reorder_method ours --reorder_window 15 \
  --reorder_cos_threshold 0.9 --reorder_overlap_min_ratio 0.1 \
  --reorder_start_points 8 --reorder_random_seed 1 --partial_sparse_adam \
  --model_path /path/to/output/clm_rubble
cd ../..
```

Remove `--dataset_reordering` or `--partial_sparse_adam` to disable LDR or ASA, respectively.

**GS-Scale with ASA:**

```bash
conda activate gsplat
cd code/gs_scale/examples
EXPERIMENT_SEED=42 CUDA_VISIBLE_DEVICES=0 \
python simple_trainer_hybrid_opt3_partial_sparse_adam.py rubble \
  --data_dir /path/to/3DGS/mill19/rubble-pixsfm \
  --batch_size 1 --max_steps 200000 --eval_steps 200000 \
  --mcmc --max_cap 6000000 --full_training --disable_viewer \
  --result_dir /path/to/output/gs_scale_rubble
cd ../../..
```

Use `simple_trainer_hybrid_opt3.py` for the GS-Scale baseline. Scene presets and other options are listed by each trainer's `--help`.

<details>
<summary><strong>Dataset preparation and run details</strong></summary>

Each scene needs `images/` and a COLMAP model under `sparse/0/` containing
`cameras.bin`, `images.bin`, and `points3D.bin`. **Use binary COLMAP models for
GS-Scale:** the pinned `pycolmap` dependency cannot load text image records
correctly. CLM-GS also accepts text models. The preparation utility requires
Python 3, Pillow, and COLMAP for model conversion. If you only have text files,
convert them before training:

```bash
colmap model_converter \
  --input_path /path/to/scene/sparse/0 \
  --output_path /path/to/scene/sparse/0 --output_type BIN
```

Run the commands below from the repository root. Data and checkpoint
redistribution terms are separate from the code licenses.

**Mill19 (Rubble and Building).** Download the
[Rubble](https://storage.cmusatyalab.org/mega-nerf-data/rubble-pixsfm.tgz)
and [Building](https://storage.cmusatyalab.org/mega-nerf-data/building-pixsfm.tgz)
archives and the COLMAP models described by
[CityGaussian](https://github.com/Linketic/CityGaussian/blob/main/doc/data_preparation.md).
Merge each scene's training and validation images/models into one scene; for
example, replace the paths below with the downloaded Rubble paths:

Both models must already use the same world coordinate frame and camera
definitions. The merge keeps the training point cloud, rebuilds observation
tracks after renumbering images, and discards validation associations that do
not match a retained training point.

```bash
python scripts/prepare_data.py merge-colmap-splits \
  --train-images /path/to/source/rubble-pixsfm/train/rgbs \
  --validation-images /path/to/source/rubble-pixsfm/val/rgbs \
  --train-model /path/to/colmap/rubble/train/sparse/0 \
  --validation-model /path/to/colmap/rubble/val/sparse/0 \
  --output /path/to/3DGS/mill19/rubble-pixsfm --binary
python scripts/prepare_data.py downsample \
  --images /path/to/3DGS/mill19/rubble-pixsfm/images --factor 4
```

Repeat for Building, with a separate output directory. The merge utility does
not overwrite a non-empty output directory.

**GauU Scene (LFLS, SZIIT, SZTU).** Download the
[COLMAP-formatted scenes](https://saliteta.github.io/CUHKSZ_SMBU) into the
`GauU_Scene/` paths above. The loaders can build their 3.4175x image cache; to
prepare it explicitly:

```bash
for scene in LFLS SZIIT SZTU; do
  python scripts/prepare_data.py downsample \
    --images "/path/to/3DGS/GauU_Scene/${scene}/images" --factor 3.4175
done
```

**MatrixCity Aerial.** Download the
[MatrixCity small-city aerial images](https://huggingface.co/datasets/BoDai/MatrixCity/tree/main/small_city)
and use the merged COLMAP model and `points.ply` supplied in the
[GS-Scale data folder](https://drive.google.com/drive/folders/1bCsIhR-_MFQ71uKNlg6JTROmCc290M4I)
under `MatrixCity/aerial/sparse/0/`. Follow the
[GS-Scale preparation notes](https://github.com/SNU-ARC/GS-Scale#matrixcity-aerial)
when merging and renaming the training and test images: every filename must
match the merged model's `images.bin` record. The resulting `images/` directory
must contain 6,362 registered views, with the 5,621 training views sorting
before the 741 test views.

**Keep `sparse/0/points.ply`:** both paper presets use this RGB point cloud
for initialization. GS-Scale requires it even when `points3D.bin` exists.
Its source is the ground-truth-depth point cloud in
[`matrixcity_point_cloud_ds20.zip`](https://huggingface.co/datasets/BoDai/MatrixCity/tree/main/small_city_pointcloud).
Use the prepared file from GS-Scale to preserve the coordinate alignment and
initialization; a sparse COLMAP point cloud is not an equivalent replacement.
Create the 1.2x image cache after merging:

```bash
python scripts/prepare_data.py downsample \
  --images /path/to/3DGS/MatrixCity/aerial/images --factor 1.2
```

**Train/test splits.** Both backends sort image names lexicographically and
apply the following rules to the **zero-based position in that order**, not
the COLMAP image ID. The remaining views are used for training.

| Scene | Test views | Expected test count |
|:--|:--|--:|
| Rubble | Every 83rd view, starting at index 0 | 21 |
| Building | Every 97th view, starting at index 0 | 20 |
| LFLS / SZIIT / SZTU | Every 10th view, starting at index 0 | 108 / 122 / 150 |
| Aerial | Indices greater than 5,620 | 741 |

Validate each prepared scene before training:

```bash
python scripts/prepare_data.py validate --scene /path/to/3DGS/mill19/rubble-pixsfm
python scripts/prepare_data.py --help
```

**Full launcher.** `scripts/run_full_quality_eval.sh` covers 24 CLM-GS and 12 GS-Scale
scene–method configurations, each for 200,000 steps. The default is three
repetitions. Select the installed backend explicitly; run from the repository
root after preparing all six scenes:

```bash
# Inspect one CLM-GS repetition without training.
DATA_ROOT=/path/to/3DGS RUNS=1 DRY_RUN=1 bash scripts/run_full_quality_eval.sh clm

# Train one GS-Scale repetition (both baseline and ASA, all six scenes).
DATA_ROOT=/path/to/3DGS FINAL_ROOT=/path/to/output RUNS=1 \
  bash scripts/run_full_quality_eval.sh gsplat
```

Use `clm` for CLM-GS, `gsplat` for GS-Scale, or `all` when both environments
are installed. Output is written under `FINAL_ROOT/repetitions/run_N/`;
`FINAL_ROOT` defaults to this repository. Completed configurations are skipped,
and **incomplete result directories are deleted before restarting**. Even with
`DRY_RUN=1`, GS-Scale checks that dataset directories exist. The launcher builds
commands from presets; the historical `configs/final/` snapshots are not inputs.

</details>

<details>
<summary><strong>Implementation and experiment notes</strong></summary>

The recorded evaluation machine used Ubuntu 24.04.4, an Intel i9-13900K,
64 GB RAM, and an RTX 4090 (24 GB). The installed CUDA toolkit was 12.4;
the CLM and GS-Scale PyTorch runtimes were CUDA 12.4 and 12.1 respectively.
All native extensions must be built for the target environment.

CLM-GS supports LDR and ASA independently or together. GS-Scale provides
baseline and ASA training with shuffled input views.

The CLM launchers use `--continue_after_measurement`, and the trainer writes
evaluation files keyed by the requested step so the launcher can detect a
completed run. The data preparation utility also rebuilds COLMAP observation
tracks when merging splits.

LPIPS evaluation uses AlexNet and `normalize=False`.

</details>

<details>
<summary><strong>Experiment settings</strong></summary>

The 36 historical scene–method configuration snapshots are indexed in
[`configs/final/manifest.tsv`](configs/final/manifest.tsv). The launcher builds
its commands from presets and options; it does not load these snapshots.
Each run trains for 200,000 steps. CLM-GS uses batch size 8 and GS-Scale uses
batch size 1; both use MCMC refinement from step 500 to 25,000, every 100
steps, with minimum opacity 0.005 and noise learning rate 500,000. The three
repetitions use seeds 0, 1, 2 for CLM-GS and 42, 43, 44 for GS-Scale; see
[`repetitions.tsv`](configs/final/repetitions.tsv).

The CLM LDR arguments are recorded in
[`ldr_canonical.json`](configs/final/clm/ldr_canonical.json): window 15,
maximum cosine similarity 0.9 (equivalent to minimum viewpoint diversity
0.1), minimum overlap ratio 0.1, eight starts, and ordering seed 1. The
per-scene maximum Gaussian counts are 6M (Rubble), 8M (Building), 16M (LFLS),
13M (SZIIT), 16M (SZTU), and 40M (Aerial). Historical paths and legacy
identifiers in the snapshots describe the original runs; change paths for your
environment. GS-Scale YAML files can contain Python-specific serialization
tags.

</details>

## Citation

If you use Frugal-GS in your research, please cite:

```bibtex
@article{jeong2026frugalgs,
  title   = {Frugal-GS: Democratizing Large-Scale 3DGS Training via Locality-Diversity Aware Image Reordering and Attribute-wise Sparse Adam},
  author  = {Jeong, Dawoon and Lee, Donghyun and Kim, Soonho and Park, Jaesik and Lee, Jae W. and Yoon, Hongil},
  journal = {arXiv preprint arXiv:2612.06914},
  year    = {2026}
}
```

## Acknowledgements

This work builds on CLM-GS, [GS-Scale](https://github.com/SNU-ARC/GS-Scale), and [gsplat](https://github.com/nerfstudio-project/gsplat), along with other third-party software included in the source trees. Applicable notices and restrictions are listed below.

<details>
<summary><strong>Third-party code and license notices</strong></summary>

### Third-party code and licenses

Frugal-GS includes and builds upon code from other projects. The notices and
license files distributed with each component apply to that component; a
license elsewhere in this repository does not replace them. Dataset and
rendered-image permissions are separate from code licenses.

| Component | Location | Notice |
| --- | --- | --- |
| [CLM-GS](https://github.com/nyu-systems/CLM-GS) and Gaussian Splatting | [`code/clm_gs/`](code/clm_gs/) | The [Gaussian-Splatting License](code/clm_gs/LICENSE.txt) includes non-commercial research-use restrictions. |
| GS-Scale backend and gsplat-derived code | [`code/gs_scale/`](code/gs_scale/) | The backend snapshot contains an [Apache 2.0 license](code/gs_scale/LICENSE); retain other notices in its source tree. |
| gsplat | [`code/clm_gs/submodules/gsplat/`](code/clm_gs/submodules/gsplat/) | [Apache 2.0](code/clm_gs/submodules/gsplat/LICENSE). |
| simple-knn | [`code/clm_gs/submodules/simple-knn/`](code/clm_gs/submodules/simple-knn/) | [Gaussian-Splatting License](code/clm_gs/submodules/simple-knn/LICENSE.md), including non-commercial research-use restrictions. |
| fast-tsp | [`code/clm_gs/submodules/fast-tsp/`](code/clm_gs/submodules/fast-tsp/) | [MIT License](code/clm_gs/submodules/fast-tsp/LICENSE). |
| CPU Adam / DeepSpeed | [`code/clm_gs/submodules/cpu-adam/`](code/clm_gs/submodules/cpu-adam/) | Microsoft copyright notices in the sources; [Apache 2.0](code/clm_gs/submodules/cpu-adam/LICENSE). |
| fused-ssim | `ssim.cu`, `ssim.h`, and the SSIM wrapper in [`clm_kernels`](code/clm_gs/submodules/clm_kernels/) | Rahul Goel's [MIT License](code/clm_gs/submodules/clm_kernels/LICENSE-fused-ssim.txt) applies to the adapted SSIM implementation. |
| A LoD of Gaussians | [`code/clm_gs/third_party/lod_of_gaussians/`](code/clm_gs/third_party/lod_of_gaussians/) | The [upstream license](code/clm_gs/third_party/lod_of_gaussians/LICENSE.md) includes non-commercial research-use restrictions. |
| COLMAP | Adapted loaders in `code/clm_gs/scene/colmap_loader.py` | [BSD notice](code/clm_gs/scene/LICENSE-COLMAP.txt), retained from the [upstream source](https://github.com/colmap/colmap/blob/cb0709a9ea07cf4b4dac00278b9e09c76353d8d7/scripts/python/read_write_model.py). |
| Plenoxels | CLM learning-rate helper and CLM gsplat's legacy SH implementation | [BSD 2-Clause](code/clm_gs/utils/LICENSE-Plenoxels.txt), from [upstream](https://github.com/sxyu/svox2/blob/ee80e2c4df8f29a407fda5729a494be94ccf9234/LICENSE); a copy is also included in the CLM gsplat tree. |
| PyTorch3D | `rotation_6d_to_matrix` in both gsplat trees' `examples/utils.py` | [BSD notice](code/gs_scale/examples/LICENSE-PyTorch3D.txt), from [upstream](https://github.com/facebookresearch/pytorch3d/blob/590f1630a5c83e053d7f34af2b2c0b4cb3794282/LICENSE); a copy is also included in the CLM gsplat examples. |
| GLM | Vendored in the CLM kernels, CLM gsplat, and GS-Scale gsplat trees | See the respective `third_party/glm/copying.txt` files, for example [this copy](code/gs_scale/gsplat/cuda/csrc/third_party/glm/copying.txt). |

The submitted snapshot's CLM README referred to `LICENSE.txt`, which was not
present in the snapshot. That file has been restored verbatim from
[upstream CLM-GS at commit `1119a101`](https://github.com/nyu-systems/CLM-GS/blob/1119a10198b8398a81d4fcad0d5d407f8a330543/LICENSE.txt).
The omitted component license texts were also restored verbatim from
[DeepSpeed `a6f3beb1`](https://github.com/deepspeedai/DeepSpeed/blob/a6f3beb11e4897b28a4cbda6af84f06765938c16/LICENSE),
[fused-ssim `8b04dd4d`](https://github.com/rahul-goel/fused-ssim/blob/8b04dd4d4b02c2f9b518eec11f6d1fbd6ac4eda3/LICENSE), and
[A LoD of Gaussians `73f54734`](https://github.com/FelixWindisch/LoDOfGaussians/blob/73f547341547ae021ff036ad74fdf73a1240b450/LICENSE.md).
Consult the full notices and individual source headers for the complete terms;
this inventory is not a substitute for those texts.

## Upstream publications

- Hexu Zhao et al., [CLM: Removing the GPU Memory Barrier for 3D Gaussian Splatting](https://arxiv.org/abs/2511.04951), ASPLOS 2026.
- Donghyun Lee et al., [GS-Scale: Unlocking Large-Scale 3D Gaussian Splatting Training via Host Offloading](https://arxiv.org/abs/2509.15645), ASPLOS 2026.
- Vickie Ye et al., [gsplat: An Open-Source Library for Gaussian Splatting](https://arxiv.org/abs/2409.06765).

</details>
