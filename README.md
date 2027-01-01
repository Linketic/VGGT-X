<h1 align="center">
  <img src="assets/72.png" width="32" alt=""> VGGT-X: From Scalable 3D Foundation Model Inference to COLMAP-Free Gaussian Splatting
</h1>
<p align="center">
  Yang Liu<sup>1,2,3</sup> · Chuanchen Luo<sup>4,3</sup> · Zimo Tang<sup>5</sup> · Junran Peng<sup>6,3</sup> · Zhaoxiang Zhang<sup>1,2</sup>
</p>
<p align="center">
  <sup>1</sup>NLPR, MAIS, Institute of Automation, Chinese Academy of Sciences<br>
  <sup>2</sup>University of Chinese Academy of Sciences · <sup>3</sup>Linketic · <sup>4</sup>Shandong University<br>
  <sup>5</sup>Huazhong University of Science and Technology · <sup>6</sup>University of Science and Technology Beijing
</p>

<div align="center">

[![arXiv](https://img.shields.io/badge/arXiv-2509.25191-b31b1b.svg)](https://arxiv.org/abs/2509.25191)
[![Project page](https://img.shields.io/badge/Project%20Page-blue)](https://dekuliutesla.github.io/vggt-x.github.io/)
![GitHub stars](https://img.shields.io/github/stars/Linketic/VGGT-X)

[News](#news) · [Quick start](#quick-start) · [Viewer](#view-the-reconstruction) · [3DGS](#train-and-evaluate-3d-gaussians) · [Multi-GPU](#multi-gpu-workflows) · [Options](#command-line-options) · [Citation](#citation)

</div>

**VGGT-X turns overlapping photos into a 3D Gaussian scene without running COLMAP.** Start with uncalibrated images, inspect the predicted cameras and point cloud, then train 3D Gaussians to render new views. You can also use the exported COLMAP files in another pipeline.

![VGGT-X reconstruction and novel view synthesis examples](assets/teaser.png)

<a id="news"></a>

## 📰 News

- **2027-01-01** · Added parallel VGGT-Ω inference, track-based translation refinement and gsplat training.
- **2026-12-22** · [arXiv v3](https://arxiv.org/abs/2509.25191v3) is online with a new title, scaling experiments and updated results on Mip-NeRF 360, Tanks and Temples and CO3Dv2.
- **2025-10-26** · Released the VGGT-X code.
- **2025-09-29** · Submitted the [first version](https://arxiv.org/abs/2509.25191v1) to arXiv.

<a id="how-it-works"></a>

## 🔍 How it works

1. **Predict cameras and depth.** VGGT-Ω processes the input views together. For large scenes, sequence and context parallelism split cross-view attention across GPUs.
2. **Refine the cameras.** Global alignment (GA) uses weighted XFeat matches to refine camera poses and intrinsics, then tracks features across views to improve camera spacing.
3. **Train 3D Gaussians.** The default example uses matched pixels to initialize the point cloud. The gsplat trainer jointly optimizes the Gaussians and camera poses, then evaluates held-out views.

<details>
<summary>View the pipeline</summary>

![VGGT-X pipeline](assets/pipeline.png)

</details>

<a id="quick-start"></a>

## 🚀 Quick start

Use one NVIDIA GPU on Linux to reconstruct your own scene. You can run the viewer with the same installation. Only [3DGS training and evaluation](#train-and-evaluate-3d-gaussians) need the extra CUDA build tools.

### 1. Install

```bash
git clone --recursive https://github.com/Linketic/VGGT-X.git
cd VGGT-X
conda create -n vggt_x python=3.11 pip -y
conda activate vggt_x
python -m pip install -r requirements.txt
```

Run the remaining commands from the repository root. The base environment uses PyTorch 2.7.1 and TorchVision 0.22.1 for CUDA 12.6.

### 2. Prepare the weights and images

Download `vggt_omega_1b_512.pt` from [Meta VGGT-Ω](https://huggingface.co/facebook/VGGT-Omega). Create the folders below, then place the checkpoint in `checkpoints/` and your photos in `images/`. We use `courtyard` as an example name for your scene.

```bash
mkdir -p checkpoints data/scenes/courtyard/images
```

```text
VGGT-X/
├── checkpoints/vggt_omega_1b_512.pt
└── data/scenes/courtyard/images/
    ├── 0001.jpg
    ├── 0002.jpg
    └── ...
```

Use images with the same dimensions. For video frames, use zero-padded names so sorting preserves playback order. The first matching run downloads XFeat through Torch Hub unless it is already cached.

### 3. Reconstruct a scene

Pass the scene folder containing `images/` to `--scene_dir`. This command also saves the camera depths needed for training.

```bash
CUDA_VISIBLE_DEVICES=0 python demo_colmap.py \
  --scene_dir data/scenes/courtyard \
  --shared_camera --ga_points --save_camera_depth
```

**Find the results in `data/scenes_vggt_x/courtyard/`.** VGGT-X adds `_vggt_x` to the parent folder and keeps the scene name.

| Output | Contents |
| --- | --- |
| `sparse/points.ply` | Point cloud for a quick visual check |
| `sparse/0/` | COLMAP `cameras.bin`, `images.bin` and `points3D.bin` |
| `camera_depths/` | Camera-space depth and confidence for each image, e.g. `0001.jpg.npz` |
| `images/` | Links to the original photos. Keep the source files in place. |
| `matches.pt` | Cached XFeat matches, when available |

If no matches pass the point selection threshold, remove `--ga_points` and rerun to select points by depth confidence. If the input has both `sparse/0/images.bin` and `sparse/0/points3D.bin`, the runner also writes pose and point cloud metrics to `eval_results.txt`.

### View the reconstruction

Run the viewer and open the URL it prints in your browser.

```bash
python colmap_viser.py \
  -c data/scenes_vggt_x/courtyard/sparse/0 \
  -i data/scenes_vggt_x/courtyard/images
```

<details>
<summary>Viewer preview and controls</summary>

![Viser point cloud and camera preview](assets/viser.png)

- `-c` (`--colmap_path`) selects the binary reconstruction.
- Omit `-i` (`--images_path`) to hide the photos on the camera frustums. Use `--downsample_factor 1` for full resolution. The default is 2.
- Use `--no_reorient` to keep the original up direction.
- Add `-r data/scenes/courtyard/sparse/0` (`--colmap_ref_path`) to overlay reference cameras. Check that image IDs correspond and both scenes share a coordinate frame. The viewer does not align them.

</details>

<a id="train-and-evaluate-3d-gaussians"></a>

## 🎨 Train and evaluate 3D Gaussians

### Install the training dependencies

Install a CUDA toolkit matching PyTorch, including `nvcc`, and a C++ compiler. Run these commands in the same environment. The first training run builds the gsplat CUDA extension.

```bash
git submodule update --init --recursive third_party/gsplat
python -m pip install --no-build-isolation -r requirements_optional.txt
```

### Train one scene

Use the **exported scene** as input and choose a **new output directory** for each run. Add `--depth-weight 0` if you skipped camera depth export.

```bash
CUDA_VISIBLE_DEVICES=0 python gs_train.py \
  --scene data/scenes_vggt_x/courtyard \
  --output outputs/courtyard
```

Open `outputs/courtyard/renders/` to compare held-out photos with the rendered views. See `summary.json` for scores, runtime and Gaussian count. The merged model is `gaussians.ply`.

By default, training holds out views 1, 9, 17, … in ascending COLMAP image ID order. It optimizes the Gaussians and training poses, then freezes the Gaussians and aligns the held-out cameras before scoring. Use `--alignment-steps 0` to evaluate the reconstructed poses directly.

<details>
<summary>Training files, scene presets and pose metrics</summary>

```text
outputs/courtyard/
├── gaussians.ply       # Trained Gaussians merged from all GPUs
├── ckpts/              # One ckpt_<step>_rank<rank>.pt per GPU
├── cfg.yml             # Training configuration
├── data/               # Linked reconstruction and linked or resized images
├── train_poses.json
├── test_poses.json
├── summary.json        # Metrics, timings, and Gaussian count
├── stats/              # Per-rank training statistics and evaluation metrics
├── renders/            # Ground truth and test renders side by side
├── tb/                 # TensorBoard logs
└── evaluation/         # Created by standalone evaluation
    ├── stats/          # Recomputed test metrics
    └── renders/        # Re-rendered test views
```

The trainer averages the registered cameras’ PINHOLE parameters and scales them to the training resolution. The scene folder name selects a [Gaussian cap and resize factor](gs_train.py). MipNeRF360 presets downsample by 2 or 4 and Tanks and Temples presets by 2. CO3Dv2 and custom scenes keep the original resolution.

If the initial point count exceeds the cap, lower `--max_points_for_colmap` during reconstruction or raise `--gaussian-cap` during training. Add `--reference data/scenes/courtyard` to report pose metrics when the original scene has reference COLMAP poses.

</details>

### Re-evaluate a saved run

Training already scores the scene. To repeat the evaluation, use **one GPU** even for a multi-GPU run. Keep the original images and exported scene accessible through the links in `data/` inside the run directory.

```bash
CUDA_VISIBLE_DEVICES=0 python gs_evaluate.py --run outputs/courtyard
```

The evaluator loads all final checkpoint shards and the saved test poses. It writes new scores to `outputs/courtyard/evaluation/stats/test_step*.json` and images to `outputs/courtyard/evaluation/renders/`.

<a id="multi-gpu-workflows"></a>

## ⚡ Multi-GPU workflows

**Reconstruct one large scene.** This eight-GPU example uses sequence parallelism with the base installation.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --standalone --nproc-per-node=8 \
  demo_colmap.py --scene_dir data/scenes/courtyard \
  --shared_camera --ga_points --save_camera_depth \
  --omega_sp 8
```

**Optional on Hopper GPUs.** To add context parallelism, install [MagiAttention v1.0.5](https://github.com/SandAI-org/MagiAttention/tree/v1.0.5) and run `python -m pip install debugpy`. Replace `--omega_sp 8` above with `--omega_sp 4 --omega_cp 2`.

**Reconstruct multiple scenes.** Put each scene in its own folder under `data/scenes/`, each with an `images/` subdirectory. The script assigns one scene per available GPU and adds `--shared_camera` automatically.

```bash
DATASET_DIR=data/scenes bash colmap_parallel.sh --ga_points --save_camera_depth
```

If any scenes have evaluation results, the script writes `data/scenes_vggt_x/aggregated_eval_results.csv`.

**Train one scene on eight GPUs.** Launch with `python`. The trainer starts one process per visible GPU and divides the training budget across them.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python gs_train.py \
  --scene data/scenes_vggt_x/courtyard \
  --output outputs/courtyard_8gpu
```

<a id="command-line-options"></a>

## 🔧 Command-line options

<details>
<summary>Reconstruction · model, inputs and exports</summary>

| Argument | Default | Effect |
| --- | --- | --- |
| `--scene_dir` | Required | Scene folder containing `images/`. |
| `--model` | `omega` | Choose `omega` or `vggt`. Parallel inference requires `omega`. |
| `--omega_checkpoint` | `checkpoints/vggt_omega_1b_512.pt` | Path to local VGGT-Ω weights. |
| `--vggt_checkpoint` | Download VGGT-1B | Use local weights with `--model vggt`. |
| `--chunk_size` | 256 | Process fewer frames per chunk to reduce VGGT memory use. Applies only to `vggt`. |
| `--omega_sp` | 1 | Sequence parallelism. The size must divide 16 attention heads. |
| `--omega_cp` | 1 | [Context parallelism](#multi-gpu-workflows). Set `--nproc-per-node` to `--omega_sp` × `--omega_cp` on a single node. |
| `--total_frame_num` | All | Use the first N filenames in lexicographic order or the first N entries in the reference `images.bin`. |
| `--shuffle_input` | Off | Shuffle inputs for inference and restore filename order on export. With reference poses, inference always shuffles and export follows ascending reference image ID. |
| `--seed` | 42 | Seed for shuffling and sampling. |
| `--post_fix` | `_vggt_x` | Append a nonempty suffix without slashes to the parent folder name. |
| `--shared_camera` | Off | Share intrinsics during GA. Export still assigns one PINHOLE camera per image. |
| `--ga_points` | Off | Select unique pixels at both ends of GA matches with weight above 0.3 and valid depth. |
| `--max_points_for_colmap` | 500,000 | Randomly subsample the selected initialization points above this limit. |
| `--save_camera_depth` | Off | Save camera-space Z depth and confidence in `camera_depths/<filename>.npz` for 3DGS. |
| `--save_depth` | Off | Save per-image normalized inverse depth and original confidence as `.npy` files in `estimated_depths/` and `estimated_confs/`. |

</details>

<details>
<summary>Global alignment · matching and camera refinement</summary>

`--optimization ga` is the only mode. GA first fits cameras to XFeat matches. It then refines translations with KLT tracks in natural filename order, keeping rotations and intrinsics fixed.

| Argument | Default | Effect |
| --- | --- | --- |
| `--max_query_pts` | 4096 below 500 frames, otherwise 2048 | Lower the XFeat query budget to reduce matching work. |
| `--ga_match_batch_size` | 128 | Image pairs per XFeat batch. |
| `--ga_temporal_pairs` | Off | Match filename-sorted pairs at gaps of 1, 2, 4, …, 128 frames with a predicted rotation difference below 30°. |
| `--ga_iterations` | 300 | Epipolar optimization iterations. |
| `--ga_lr` | Adaptive | Initial learning rate. |
| `--ga_lr_end` | 10% of initial rate | Final learning rate. |
| `--no_ga_tracks` | Off | Skip KLT refinement and keep the epipolar result. |
| `--ga_track_prior` | 8000 | Larger values keep camera centers closer to the initial predictions after origin and baseline alignment. Zero removes the penalty. The solver squares this residual weight. |
| `--ga_track_iterations` | 8 | Robust solver iterations. |
| `--ga_track_max_features` | 280 | Maximum new features per frame. |
| `--ga_track_max_views` | 10 | Maximum views per track. Minimum 3. |

</details>

<details>
<summary>3DGS · training, depth supervision and evaluation</summary>

| Argument | Default | Use |
| --- | --- | --- |
| `--scene DIR` | Required | Exported scene with `images/`, `sparse/0/`, and, for default depth supervision, `camera_depths/`. |
| `--output DIR` | Required | New directory for this training run. |
| `--reference DIR` | Omitted | Original scene with reference COLMAP poses in `sparse/0/`. Adds pose metrics to `summary.json`. |
| `--train-views N` | 30,000 | Total training views across GPUs. Use a positive multiple of the GPU count. The default gives 3,750 steps on eight GPUs. |
| `--test-every N` | 8 | Hold out registered views 1, 1+N, 1+2N, … in COLMAP ID order. Minimum 2. |
| `--alignment-steps N` | 10,000 for TnT presets, 5,000 otherwise | Updates to the held-out poses before scoring. Use 0 to score the reconstructed poses directly. |
| `--gaussian-cap N` | Scene preset, or 1,000,000 for custom scenes | Override the maximum Gaussian count across all GPUs. |
| `--pre-resized-images DIR` | Resize automatically | Supply images with matching filenames and dimensions for a preset that downsamples the scene. |
| `--antialiased`, `--no-antialiased` | On | Enable or disable antialiased rasterization. |
| `--fixed-train-poses` | Off | Freeze training camera poses. Use `--alignment-steps` to control test camera alignment separately. |
| `--pose-lr RATE` | 0.0001 | Initial learning rate for training and test camera poses. |
| `--classic-densification` | Off (MCMC) | Use capped gradient-based densification. |
| `--vanilla-3dgs` | Off | Use standard 3DGS initialization and densification with fixed poses. This mode sets depth weight and alignment steps to 0 and defaults antialiasing to off. |
| `--depth-weight W` | 0.01 | Initial depth loss weight, cosine-decayed to zero. Set to 0 for RGB-only training. |
| `--depth-dir DIR` | `<scene>/camera_depths/` | Per-image camera-space depth and confidence archives. Requires a positive depth weight. |
| `--depth-mode MODE` | `sampled-high-uniform` | Sample high-confidence pixels on a stride-4 grid. Use `high-uniform` for all high-confidence pixels or `all-weighted` to weight all valid pixels by confidence. |
| `--depth-confidence-quantile Q` | 0.5 | Per-image confidence cutoff for either uniform depth mode, from 0 to 1. |

</details>

<details>
<summary>CPU installation check</summary>

Use synthetic predictions to verify COLMAP export, image links and depth files without downloading weights. After installing the training dependencies, add `--training` to test resizing, the train/test split and depth loading. These checks skip GPU inference and optimization.

```bash
PYTHONPATH=. python tests/check_scene_export.py
```

</details>

<a id="benchmark-datasets"></a>

## 📊 Benchmark datasets

<details>
<summary>MipNeRF360, Tanks and Temples and CO3Dv2</summary>

Download the archives below into the repository root and run the commands for your dataset. Keep the original scene folder names to use the training presets.

**[MipNeRF360](https://jonbarron.info/mipnerf360/)**

```bash
mkdir -p data/MipNeRF360
unzip 360_v2.zip -d data/MipNeRF360
unzip 360_extra_scenes.zip -d data/MipNeRF360
```

**[Tanks and Temples](https://huggingface.co/datasets/ZehaoYu/gaussian-opacity-fields/tree/main)** · See [TrimGS](https://github.com/YuxueYang1204/TrimGS) for preprocessing details.

```bash
mkdir -p data
unzip TNT_GOF.zip -d data
```

**[CO3Dv2](https://pan.baidu.com/s/1_VjuFG7D4cFMSJlnGOy5PQ?pwd=fbwp)** · We use five scenes following [CF-3DGS](https://github.com/NVlabs/CF-3DGS) and [HT-3DGS](https://github.com/jibo27/3DGS_Hierarchical_Training).

```bash
mkdir -p data
unzip CO3Dv2.zip -d data
```

</details>

<a id="citation"></a>

## 📖 Citation

If you use VGGT-X in your research, please cite our [paper](https://arxiv.org/abs/2509.25191).

```bibtex
@misc{liu2026vggtxscalable3dfoundation,
      title={VGGT-X: From Scalable 3D Foundation Model Inference to COLMAP-Free Gaussian Splatting},
      author={Yang Liu and Chuanchen Luo and Zimo Tang and Junran Peng and Zhaoxiang Zhang},
      year={2026},
      eprint={2509.25191},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2509.25191},
}
```

<a id="acknowledgements"></a>

## 🙏 Acknowledgements

We thank the teams behind [VGGT](https://github.com/facebookresearch/vggt), [VGGT-Ω](https://huggingface.co/facebook/VGGT-Omega), [gsplat](https://github.com/nerfstudio-project/gsplat), [XFeat](https://github.com/verlab/accelerated_features), [VGGT-Low-Ram](https://github.com/harry7557558/vggt-low-vram), [MASt3R](https://github.com/naver/mast3r), [PoseDiffusion](https://github.com/facebookresearch/PoseDiffusion) and [3RGS](https://github.com/zsh523/3rgs) for sharing their work.

<a id="license"></a>

## 📄 License

See the [VGGT-X license](LICENSE.txt). VGGT-Ω retains its upstream [FAIR Noncommercial Research License](vggt_omega/LICENSE).
