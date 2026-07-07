#!/usr/bin/env python3
"""
run_colmap.py
-------------
Automate the full COLMAP pipeline:
    1. feature_extractor
    2. sequential_matcher
    3. mapper (sparse reconstruction)
    4. Validation against defined thresholds (fail-fast)
    5. Visualise camera positions + sparse point cloud

Validation thresholds (see configs/config.yaml → validation):
    - registered_ratio  > 0.90
      Why: <90 % means COLMAP failed to track a significant portion of your
           capture orbit; the resulting splat will have holes.
    - mean_reprojection_error_px < 2.0 px
      Why: automotive parts have hard edges; >2 px error signals shaky capture
           or poor overlap. Typical good reconstructions are 0.3–0.8 px.
    - sparse_point_count >= 1000
      Why: fewer points = insufficient initialisation for Gaussian densification.

Usage:
    python scripts/run_colmap.py --config configs/config.yaml
"""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml

try:
    import pycolmap
    HAS_PYCOLMAP: bool = True
except ImportError:
    pycolmap = None  # type: ignore[assignment]
    HAS_PYCOLMAP: bool = False


# ── Helpers ──────────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def resolve_root(config_path: str) -> Path:
    return Path(config_path).resolve().parent.parent


def check_colmap(exe: str) -> None:
    if shutil.which(exe) is None:
        sys.exit(
            f"ERROR: COLMAP executable '{exe}' not found on PATH.\n"
            "Install COLMAP:  sudo apt install colmap  (Ubuntu/WSL)\n"
            "or build from:   https://colmap.github.io/install.html"
        )


def run(cmd: list[str], step: str) -> None:
    print(f"\n[colmap:{step}] {' '.join(cmd)}")
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        sys.exit(f"ERROR: COLMAP step '{step}' failed (exit code {result.returncode}).")


# ── COLMAP pipeline ───────────────────────────────────────────────────────────

def run_feature_extractor(
    colmap: str, db: Path, images: Path, camera_model: str
) -> None:
    run(
        [
            colmap, "feature_extractor",
            "--database_path", str(db),
            "--image_path", str(images),
            "--ImageReader.camera_model", camera_model,
            "--ImageReader.single_camera", "1",
            "--SiftExtraction.use_gpu", "1",
        ],
        "feature_extractor",
    )


def run_sequential_matcher(colmap: str, db: Path) -> None:
    run(
        [
            colmap, "sequential_matcher",
            "--database_path", str(db),
            "--SiftMatching.use_gpu", "1",
        ],
        "sequential_matcher",
    )


def run_mapper(colmap: str, db: Path, images: Path, sparse: Path) -> None:
    sparse.mkdir(parents=True, exist_ok=True)
    run(
        [
            colmap, "mapper",
            "--database_path", str(db),
            "--image_path", str(images),
            "--output_path", str(sparse),
        ],
        "mapper",
    )


# ── Validation ────────────────────────────────────────────────────────────────

def count_input_images(images_dir: Path) -> int:
    exts = {".png", ".jpg", ".jpeg", ".PNG", ".JPG", ".JPEG"}
    return sum(1 for f in images_dir.iterdir() if f.suffix in exts)


def validate_with_pycolmap(
    sparse_dir: Path,
    n_input: int,
    thresholds: dict,
) -> None:
    """Use pycolmap bindings to read the reconstruction and validate."""
    # COLMAP mapper outputs to sparse/0/, sparse/1/, … — pick the largest.
    model_dirs = sorted(sparse_dir.iterdir(), key=lambda p: p.name)
    if not model_dirs:
        sys.exit("ERROR: COLMAP mapper produced no output in sparse/. Reconstruction failed.")

    best = max(model_dirs, key=lambda p: _count_images_in_model(p))
    print(f"[colmap:validate] Loading reconstruction from {best}")

    rec = pycolmap.Reconstruction(str(best))

    n_registered = len(rec.images)
    n_points = len(rec.points3D)

    # Mean reprojection error — pycolmap exposes point3D.error (mean track error)
    errors = [pt.error for pt in rec.points3D.values() if pt.error > 0]
    mean_error = float(np.mean(errors)) if errors else 0.0

    ratio = n_registered / max(n_input, 1)

    print(
        f"\n[colmap:validate] Results:\n"
        f"  Input images       : {n_input}\n"
        f"  Registered images  : {n_registered}  ({ratio*100:.1f}%)\n"
        f"  Sparse points      : {n_points}\n"
        f"  Mean reprojection ε: {mean_error:.3f} px\n"
    )

    failures = []
    min_ratio = thresholds["min_registered_ratio"]
    max_err   = thresholds["max_mean_reprojection_error_px"]
    min_pts   = thresholds["min_sparse_points"]

    if ratio < min_ratio:
        failures.append(
            f"  ✗ registered_ratio {ratio*100:.1f}% < {min_ratio*100:.0f}% required"
        )
    if mean_error > max_err:
        failures.append(
            f"  ✗ mean_reprojection_error {mean_error:.3f} px > {max_err} px allowed"
        )
    if n_points < min_pts:
        failures.append(
            f"  ✗ sparse_point_count {n_points} < {min_pts} required"
        )

    if failures:
        sys.exit(
            "ERROR: Reconstruction failed validation thresholds:\n"
            + "\n".join(failures)
            + "\n\nFix suggestions:\n"
            + "  • Ensure 70–80% frame overlap (slow, smooth orbit)\n"
            + "  • Use 100–150 frames (adjust extraction_fps)\n"
            + "  • Shoot against plain/neutral background\n"
            + "  • Avoid motion blur and harsh single-direction lighting\n"
            + "Pipeline stopped. Do not proceed to training with bad poses."
        )

    print("[colmap:validate] ✓ All thresholds passed.")
    _plot_reconstruction(rec, best)


def _count_images_in_model(model_dir: Path) -> int:
    """Quick heuristic: count lines in images.txt or images.bin size."""
    if HAS_PYCOLMAP:
        try:
            r = pycolmap.Reconstruction(str(model_dir))
            return len(r.images)
        except Exception:
            return 0
    return 0


def _plot_reconstruction(rec: "pycolmap.Reconstruction", model_dir: Path) -> None:
    """Plot camera positions and sparse point cloud (top-down + side view)."""
    try:
        points = np.array([pt.xyz for pt in rec.points3D.values()])
        cam_centers = []
        for img in rec.images.values():
            # camera centre = -R^T @ t
            R = img.rotation_matrix()
            t = img.tvec
            center = -R.T @ t
            cam_centers.append(center)
        cam_centers = np.array(cam_centers)

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle("COLMAP Sparse Reconstruction", fontsize=14)

        for ax, (xi, yi, label) in zip(
            axes,
            [(0, 2, "Top-down (X-Z)"), (0, 1, "Side (X-Y)")],
        ):
            if len(points):
                ax.scatter(points[:, xi], points[:, yi], s=0.3, c="steelblue", alpha=0.4, label="Sparse points")
            if len(cam_centers):
                ax.scatter(cam_centers[:, xi], cam_centers[:, yi], s=20, c="red", marker="^", label="Cameras")
            ax.set_title(label)
            ax.set_aspect("equal")
            ax.legend(markerscale=3)
            ax.grid(True, alpha=0.3)

        out_png = model_dir.parent / "reconstruction_preview.png"
        plt.tight_layout()
        plt.savefig(out_png, dpi=120)
        plt.close()
        print(f"[colmap:validate] Reconstruction plot saved → {out_png}")
    except Exception as exc:
        print(f"[colmap:validate] WARNING: Could not generate plot: {exc}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Run full COLMAP pipeline with validation.")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    root = resolve_root(args.config)

    colmap_exe     = cfg.get("colmap_exe", "colmap")
    frames_dir     = root / cfg["frames_dir"]
    colmap_dir     = root / cfg["colmap_dir"]
    db_path        = root / cfg["colmap_db"]
    sparse_path    = root / cfg["colmap_sparse"]
    camera_model   = cfg.get("colmap_camera_model", "OPENCV")
    thresholds     = cfg.get("validation", {})

    check_colmap(colmap_exe)

    if not frames_dir.exists() or not any(frames_dir.iterdir()):
        sys.exit(
            f"ERROR: Frames directory '{frames_dir}' is empty.\n"
            "Run extract_frames.sh first."
        )

    colmap_dir.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()  # fresh database each run

    n_input = count_input_images(frames_dir)
    print(f"[colmap] {n_input} input images found in {frames_dir}")

    run_feature_extractor(colmap_exe, db_path, frames_dir, camera_model)
    run_sequential_matcher(colmap_exe, db_path)
    run_mapper(colmap_exe, db_path, frames_dir, sparse_path)

    if not HAS_PYCOLMAP:
        print(
            "WARNING: pycolmap not installed — skipping numeric validation.\n"
            "Install with: uv add pycolmap"
        )
        return

    validate_with_pycolmap(sparse_path, n_input, thresholds)
    print("\n[colmap] Pipeline complete. Ready for Gaussian Splatting training.")


if __name__ == "__main__":
    main()


