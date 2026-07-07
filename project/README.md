# Gaussian Splatting MVP — Automotive Part Reconstruction

> **⚠ LICENSE NOTICE** — The core training code
> ([graphdeco-inria/gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting))
> is released under a **non-commercial research-use license**.
> Acceptable use: internal demo, portfolio, learning.
> **Blocked for**: commercial deployment or any Stellantis-facing use
> until a separate license is negotiated.
> Do not assume this stack is license-clean for production.

---

## Overview

End-to-end pipeline:

```
Smartphone video (.mp4/.mov)
        ↓
Frame extraction (FFmpeg)
        ↓
COLMAP pose estimation
        ↓
Vanilla 3DGS training (graphdeco-inria)
        ↓
Browser viewer (@mkkellogg/gaussian-splats-3d)
```

**Target**: single automotive part, 30–60 s handheld orbit, plain background.

---

## Platform Requirement

> **Linux or WSL2 is required.**
>
> The shell scripts (`.sh`), COLMAP, FFmpeg, and the CUDA toolchain used by
> `diff-gaussian-rasterization` are all Linux-native.
> On a Windows-only machine (no WSL2) the pipeline **will not work** without
> significant porting effort.
>
> Recommended: Ubuntu 22.04 on WSL2, or a native Linux machine with an
> NVIDIA GPU.

---

## Dependencies — Exact Pinned Versions

| Component | Version | Note |
|---|---|---|
| Python | 3.10 | via `uv` |
| PyTorch | **2.0.1+cu118** | must match CUDA 11.8 |
| CUDA Toolkit | **11.8** | system install |
| FFmpeg | ≥ 5.0 | `apt install ffmpeg` |
| COLMAP | ≥ 3.8 | `apt install colmap` |
| Node.js | ≥ 18 | viewer only |
| three.js | 0.165.x | via npm |
| @mkkellogg/gaussian-splats-3d | 0.4.x | via npm |

### Why PyTorch 2.0.1 + CUDA 11.8?

The `diff-gaussian-rasterization` and `simple-knn` CUDA extensions in
`graphdeco-inria/gaussian-splatting` are tested against this combination.
Using a different CUDA version risks silent numerical errors or build failures.

### VRAM Requirements

| Mode | Iterations | Resolution | Min VRAM |
|---|---|---|---|
| Quick test | 7 000 | `-r 2` (half) | **8 GB** |
| Full quality | 30 000 | native | **24 GB** |

> These figures were measured on a single automotive part scene with
> ~120 frames at 1080p.  Results will vary with GPU architecture and
> scene complexity.

---

## Installation

### 1. System dependencies

```bash
# Ubuntu 22.04 / WSL2
sudo apt update && sudo apt install -y \
    ffmpeg colmap git build-essential \
    nvidia-cuda-toolkit-11-8   # or install CUDA 11.8 from NVIDIA directly
```

### 2. uv (Python package manager)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
source ~/.cargo/env   # or restart shell
```

### 3. Python environment

```bash
cd project/
uv venv --python 3.10
source .venv/bin/activate

# Install project dependencies
uv pip install -e .

# Install PyTorch (must be done AFTER the venv is active — special index)
uv pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 \
    --index-url https://download.pytorch.org/whl/cu118
```

### 4. gaussian-splatting repo + CUDA extensions

```bash
# Clone into project root as 'gaussian-splatting'
git clone --recursive https://github.com/graphdeco-inria/gaussian-splatting.git

# Build and install CUDA extensions (must be inside the venv)
source .venv/bin/activate
pip install gaussian-splatting/submodules/diff-gaussian-rasterization
pip install gaussian-splatting/submodules/simple-knn
```

> `uv pip install` can be used for the submodules too; both work.

### 5. Viewer (Node.js)

```bash
cd viewer/
npm install
cd ..
```

---

## Directory Structure

```
project/
├── capture/          ← place your smartphone video here
├── frames/           ← extracted frames (auto-generated)
├── colmap/           ← COLMAP database + sparse reconstruction
├── gaussian/         ← training output (point_cloud.ply lives here)
├── gaussian-splatting/ ← cloned repo (you create this in step 4)
├── viewer/           ← browser viewer (three.js + GaussianSplats3D)
├── scripts/
│   ├── extract_frames.py
│   ├── extract_frames.sh
│   ├── run_colmap.py
│   ├── run_colmap.sh
│   ├── train_gaussian.py
│   ├── train_gaussian.sh
│   └── launch_viewer.sh
├── configs/
│   └── config.yaml   ← single config; edit paths, FPS, iterations here
├── pyproject.toml    ← uv / pip dependencies
└── README.md
```

---

## Configuration

Edit **`configs/config.yaml`** — all paths, thresholds, and tuning knobs live here.
No values are hardcoded in scripts.

Key settings:

```yaml
video_path: "capture/input.mp4"   # relative to project root
extraction_fps: 2                  # 2 fps × 60 s ≈ 120 frames
training_iterations: 30000         # reduce to 7000 for 8 GB VRAM
```

---

## Usage — Step by Step

> Run every command from the **`project/`** root.

### Step 1 — Place your video

Copy your video to `capture/input.mp4` (or `.mov`) and update `video_path` in
`configs/config.yaml` if the filename differs.

### Step 2 — Extract frames

```bash
bash scripts/extract_frames.sh
```

Expected output: `frames/frame_000000.png` … `frame_000119.png`
(~120 files for a 60 s video at 2 fps).

### Step 3 — Run COLMAP

```bash
bash scripts/run_colmap.sh
```

The script will:
- Run `feature_extractor → sequential_matcher → mapper`.
- Validate the reconstruction against these thresholds:
  - Registered images ≥ **90%**
  - Mean reprojection error < **2.0 px** *(why: automotive parts have sharp edges; >2 px indicates shaky capture)*
  - Sparse point count ≥ **1 000** *(why: minimum for Gaussian densification initialisation)*
- **Abort with the exact failing metric** if any threshold is not met.
- Save a visualisation to `colmap/reconstruction_preview.png`.

### Step 4 — Train Gaussian Splatting

```bash
bash scripts/train_gaussian.sh
```

Output: `gaussian/output/point_cloud/iteration_30000/point_cloud.ply`

### Step 5 — Open the viewer

```bash
bash scripts/launch_viewer.sh
# → http://localhost:8080
```

Click **Load .ply**, navigate to `gaussian/output/point_cloud/iteration_30000/point_cloud.ply`,
and the reconstructed part will appear.

---

## Output Format Compatibility

`point_cloud.ply` from vanilla gaussian-splatting stores per-Gaussian attributes
(`position`, `f_dc_*`, `f_rest_*`, `opacity`, `scale_*`, `rot_*`) in a standard
PLY property layout.
`@mkkellogg/gaussian-splats-3d` v0.3+ reads this format natively
([confirmed in library docs](https://github.com/mkkellogg/GaussianSplats3D#loading-files)).
No conversion step is required.

---

## Capture Guide

| Do | Avoid |
|---|---|
| Smooth, continuous orbit around object | Sudden camera movements / jumps |
| 70–80% frame-to-frame overlap | Skipping large sections |
| Flat, diffuse lighting (overcast, softbox) | Single hard light source on chrome/metal |
| Plain, neutral background (white wall, black cloth) | Cluttered backgrounds |
| 30–60 s clip at 1080p or 4K | Very short clips (<20 s) |

### Background / Masking Tradeoff

This MVP does **not** include SAM-based foreground masking.
Background clutter is reconstructed alongside the part and will appear as
floating debris in the splat.
Mitigation: use the plainest background available.
Future enhancement: add SAM2 mask-out before COLMAP.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `ffmpeg: command not found` | FFmpeg not installed | `sudo apt install ffmpeg` |
| `colmap: command not found` | COLMAP not installed | `sudo apt install colmap` |
| `CUDA is not available` | Driver/toolkit mismatch or no GPU | Verify `nvidia-smi` works; check CUDA 11.8 |
| `CUDA version mismatch` | Wrong PyTorch build | Reinstall: `uv pip install torch==2.0.1+cu118 --index-url …` |
| COLMAP registered < 90% | Poor capture | Slower orbit, more overlap, plainer background |
| COLMAP reprojection error > 2 px | Motion blur / poor lighting | Increase exposure, stabilise camera |
| OOM during training | VRAM too small | Set `training_iterations: 7000` and add `-r 2` to train command |
| PLY loads blank in viewer | Wrong file path | Confirm path matches `splat_ply_path` in config |
| `diff-gaussian-rasterization` build fails | CUDA/GCC mismatch | Check GCC ≤ 11 with CUDA 11.8 |

---

## Explicitly Out of Scope (MVP)

FastAPI · PostgreSQL · Redis · Airflow · Prefect · Celery · authentication ·
asset catalog · QA pipeline · MLflow · DVC · scale calibration · SAM masking ·
mesh export · multi-object · cloud deployment · production architecture.

These belong to future versions.

---

## License

- **This project code**: MIT
- **graphdeco-inria/gaussian-splatting**: non-commercial research use only
  (see [their license](https://github.com/graphdeco-inria/gaussian-splatting/blob/main/LICENSE.md))
- **three.js / @mkkellogg/gaussian-splats-3d**: MIT

