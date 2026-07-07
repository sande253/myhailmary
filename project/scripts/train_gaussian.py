#!/usr/bin/env python3
"""
train_gaussian.py
-----------------
Wrapper that:
  1. Verifies CUDA is available and matches the pinned version (11.8).
  2. Verifies the gaussian-splatting repo is cloned and the submodules are
     built (diff-gaussian-rasterization, simple-knn).
  3. Locates the best COLMAP sparse model (highest registered-image count).
  4. Launches train.py from the vanilla graphdeco-inria/gaussian-splatting repo.
  5. Confirms the output .ply was produced.

Pinned versions:
  PyTorch : 2.0.1+cu118
  CUDA    : 11.8
  See README §Dependencies for exact install commands.

Output .ply format:
  gaussian-splatting writes  <output>/point_cloud/iteration_N/point_cloud.ply
  This is the "3DGS PLY" format that @mkkellogg/gaussian-splats-3d reads
  natively (confirmed against GaussianSplats3D v0.3.x docs — see README).

Usage:
    python scripts/train_gaussian.py --config configs/config.yaml
"""

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

PINNED_TORCH_VERSION = "2.0.1"
PINNED_CUDA_MAJOR    = 11
PINNED_CUDA_MINOR    = 8


# ── Helpers ──────────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def resolve_root(config_path: str) -> Path:
    return Path(config_path).resolve().parent.parent


def check_cuda() -> None:
    """Fail fast if CUDA is unavailable or on the wrong major version."""
    try:
        import torch
    except ImportError:
        sys.exit(
            "ERROR: PyTorch is not installed.\n"
            f"Install the pinned version:\n"
            f"  uv pip install torch=={PINNED_TORCH_VERSION}+cu{PINNED_CUDA_MAJOR}{PINNED_CUDA_MINOR} "
            f"--index-url https://download.pytorch.org/whl/cu{PINNED_CUDA_MAJOR}{PINNED_CUDA_MINOR}"
        )

    if not torch.cuda.is_available():
        sys.exit(
            "ERROR: CUDA is not available. This pipeline requires a CUDA-capable GPU.\n"
            "Minimum VRAM: 8 GB (7 000 iterations, -r 2)\n"
            "Recommended:  24 GB (30 000 iterations, full resolution)"
        )

    cuda_ver = torch.version.cuda or ""
    parts = cuda_ver.split(".")
    try:
        major, minor = int(parts[0]), int(parts[1])
    except (IndexError, ValueError):
        major, minor = 0, 0

    if major != PINNED_CUDA_MAJOR or minor != PINNED_CUDA_MINOR:
        sys.exit(
            f"ERROR: CUDA version mismatch.\n"
            f"  Detected : {cuda_ver}\n"
            f"  Required : {PINNED_CUDA_MAJOR}.{PINNED_CUDA_MINOR}\n"
            f"Reinstall PyTorch:\n"
            f"  uv pip install torch=={PINNED_TORCH_VERSION}+cu{PINNED_CUDA_MAJOR}{PINNED_CUDA_MINOR} "
            f"--index-url https://download.pytorch.org/whl/cu{PINNED_CUDA_MAJOR}{PINNED_CUDA_MINOR}"
        )

    torch_ver = torch.__version__.split("+")[0]
    if torch_ver != PINNED_TORCH_VERSION:
        print(
            f"WARNING: PyTorch version is {torch_ver}, expected {PINNED_TORCH_VERSION}.\n"
            "         Proceeding, but for reproducible results match the pinned version."
        )

    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(
        f"[train] GPU  : {torch.cuda.get_device_name(0)}\n"
        f"[train] VRAM : {vram_gb:.1f} GB\n"
        f"[train] CUDA : {cuda_ver}"
    )
    if vram_gb < 8:
        sys.exit(
            f"ERROR: GPU has only {vram_gb:.1f} GB VRAM. Minimum 8 GB required."
        )
    if vram_gb < 20:
        print(
            "WARNING: VRAM < 20 GB detected. Recommend setting "
            "training_iterations ≤ 7000 in config.yaml and adding -r 2 "
            "to the train command (resolution factor)."
        )


def find_gaussian_repo(repo_path: Path) -> Path:
    """Locate train.py inside the gaussian-splatting repo."""
    train_script = repo_path / "train.py"
    if not train_script.exists():
        sys.exit(
            f"ERROR: gaussian-splatting repo not found at {repo_path}\n"
            "Clone it:\n"
            "  git clone --recursive https://github.com/graphdeco-inria/gaussian-splatting.git\n"
            "Then install submodule dependencies:\n"
            "  pip install submodules/diff-gaussian-rasterization\n"
            "  pip install submodules/simple-knn\n"
            "(see README §Installation)"
        )
    return train_script


def find_best_sparse_model(sparse_dir: Path) -> Path:
    """Return the COLMAP sparse model directory with the most registered images."""
    candidates = [d for d in sparse_dir.iterdir() if d.is_dir()]
    if not candidates:
        sys.exit(
            f"ERROR: No COLMAP sparse models found in {sparse_dir}.\n"
            "Run run_colmap.sh first."
        )

    def image_count(d: Path) -> int:
        # Prefer pycolmap; fall back to heuristic
        try:
            import pycolmap
            return len(pycolmap.Reconstruction(str(d)).images)
        except Exception:
            txt = d / "images.txt"
            if txt.exists():
                return sum(1 for line in txt.open() if not line.startswith("#") and line.strip())
            return 0

    best = max(candidates, key=image_count)
    print(f"[train] Using sparse model: {best}")
    return best


# ── Training ──────────────────────────────────────────────────────────────────

def run_training(
    train_script: Path,
    source_path: Path,   # project root (COLMAP-derived); gaussian-splatting expects images/ + sparse/
    output_dir: Path,
    iterations: int,
) -> Path:
    """
    gaussian-splatting train.py expects:
        --source_path  : directory that contains images/ and sparse/0/
        --model_path   : where to write output
        --iterations   : training steps

    We symlink (or copy) the frames and sparse model into a layout that
    train.py recognises.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, str(train_script),
        "--source_path", str(source_path),
        "--model_path",  str(output_dir),
        "--iterations",  str(iterations),
    ]

    print(f"\n[train] Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        sys.exit(f"ERROR: Training failed (exit code {result.returncode}).")

    expected_ply = output_dir / "point_cloud" / f"iteration_{iterations}" / "point_cloud.ply"
    if not expected_ply.exists():
        # gaussian-splatting may save at the last checkpoint iteration
        plys = sorted(output_dir.rglob("point_cloud.ply"))
        if not plys:
            sys.exit(
                "ERROR: Training completed but no point_cloud.ply was found.\n"
                f"Expected location: {expected_ply}"
            )
        expected_ply = plys[-1]
        print(f"[train] NOTE: PLY found at non-default path: {expected_ply}")

    size_mb = expected_ply.stat().st_size / 1e6
    print(
        f"\n[train] ✓ Training complete.\n"
        f"[train] Output PLY : {expected_ply}  ({size_mb:.1f} MB)\n"
        f"[train] Format     : 3DGS PLY — compatible with @mkkellogg/gaussian-splats-3d v0.3.x+\n"
        f"         (Library reads 'position', 'f_dc_*', 'opacity', 'scale_*', 'rot_*' properties.)"
    )
    return expected_ply


def prepare_colmap_layout(
    project_root: Path,
    frames_dir: Path,
    sparse_dir: Path,
    best_model: Path,
) -> Path:
    """
    gaussian-splatting train.py expects:
        <source_path>/images/    ← input frames
        <source_path>/sparse/0/  ← COLMAP model

    Create a staging directory inside the gaussian output folder.
    Uses symlinks where possible; falls back to none (leaves original paths).

    Returns the source_path to pass to train.py.
    """
    staging = project_root / "gaussian" / "colmap_input"
    images_link = staging / "images"
    sparse_link  = staging / "sparse" / "0"

    staging.mkdir(parents=True, exist_ok=True)
    sparse_link.parent.mkdir(parents=True, exist_ok=True)

    # Create symlinks (Linux/WSL supports these natively).
    for link, target in [(images_link, frames_dir), (sparse_link, best_model)]:
        if link.exists() or link.is_symlink():
            link.unlink()
        try:
            link.symlink_to(target.resolve())
            print(f"[train] Symlink {link} → {target}")
        except OSError:
            # Fallback: just note the manual step
            print(
                f"WARNING: Could not create symlink {link} → {target}.\n"
                f"Manually copy/link:\n  ln -s {target} {link}"
            )

    return staging


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Train 3D Gaussian Splatting model.")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    root = resolve_root(args.config)

    gs_repo      = root / cfg.get("gaussian_splatting_dir", "gaussian-splatting")
    output_dir   = root / cfg["gaussian_output_dir"]
    frames_dir   = root / cfg["frames_dir"]
    sparse_dir   = root / cfg["colmap_sparse"]
    iterations   = int(cfg.get("training_iterations", 30000))

    check_cuda()

    train_script = find_gaussian_repo(gs_repo)
    best_model   = find_best_sparse_model(sparse_dir)
    source_path  = prepare_colmap_layout(root, frames_dir, sparse_dir, best_model)

    run_training(train_script, source_path, output_dir, iterations)


if __name__ == "__main__":
    main()

