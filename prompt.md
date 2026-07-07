Build production-quality MVP for smartphone-based Gaussian Splatting reconstruction of single automotive part.

GOAL

Complete end-to-end pipeline proving capture → reconstruction → interactive viewing works.
Do not build enterprise platform. Do not add unnecessary abstractions. Optimize for working demo first.

LICENSE NOTE (read before building)

Baseline repo (graphdeco-inria/gaussian-splatting) ships under non-commercial research-use license.
Acceptable for: internal demo, portfolio, learning.
Blocked for: commercial/Stellantis-facing deployment, pending separate license resolution.
Do not assume "vanilla" means license-clean. Flag this in README explicitly.

PIPELINE

Phone Video
↓
Frame Extraction
↓
COLMAP Pose Estimation
↓
Vanilla 3D Gaussian Splatting Training
↓
Interactive GaussianSplats3D Viewer

REQUIREMENTS

1. Capture
- Accept 30–60 sec handheld smartphone video.
- Accepted formats: .mp4 (H.264, Android) and .mov (HEVC, iPhone) — specify both explicitly, FFmpeg extraction step must handle both codecs without manual conversion.
- Recommend smooth orbit, 70–80% overlap.
- Target 100–150 extracted frames.
- Even lighting — avoid harsh single-direction light (blown specular highlights on chrome/metal).
- Single object only.
- Capture against plain/neutral background — no SAM masking in this MVP, background clutter becomes floaters otherwise. Note this tradeoff in docs.

2. Frame Extraction
- Use FFmpeg.
- Configurable extraction FPS.
- Preserve original resolution.
- Output numbered image sequence.
- Handle both .mp4 and .mov input without separate preprocessing step.

3. COLMAP
- Automate complete pipeline: feature_extractor → sequential_matcher → mapper.
- Store sparse reconstruction.
- Validate reconstruction before training, against concrete thresholds:
  - >90% of input images successfully registered
  - mean reprojection error below defined max (document chosen value + reasoning)
  - min sparse point count (document chosen value)
- If thresholds fail: stop pipeline, print exact failing metric, do not proceed to training.
- Display camera positions and sparse point cloud (simple plot/visualization acceptable).

4. Gaussian Splatting
- Use vanilla graphdeco-inria/gaussian-splatting as baseline.
- No Ref-GS, PolGS, SAM, or mesh generation in MVP.
- Pin exact CUDA toolkit version + PyTorch version matching repo's tested compatibility range (document exact versions in README, do not leave as "latest").
- State minimum VRAM requirement (test and document actual value, don't assume).
- Train from COLMAP output.
- Configurable training iterations.
- Save trained splat as .ply — confirm explicitly this format loads directly into GaussianSplats3D (verify against library docs, don't assume compatibility).

5. Viewer
- Browser viewer: three.js + @mkkellogg/gaussian-splats-3d.
- Features: orbit controls, zoom, reset camera, FPS counter, load local splat.
- Clean minimal UI. No configurator features.

6. Folder Structure
project/
├── capture/
├── frames/
├── colmap/
├── gaussian/
├── viewer/
├── scripts/
├── configs/
└── README.md

7. Scripts
- extract_frames.sh
- run_colmap.sh
- train_gaussian.sh
- launch_viewer.sh
- Each independently runnable.
- Target platform: Linux/WSL. If dev machine is Windows without WSL, state that requirement explicitly upfront — do not discover mid-build (known prior issue w/ Windows-specific CLI tooling).

8. Configuration
Single config file controlling: video path, frame rate, COLMAP paths, training iterations, output directories.
Avoid hardcoded paths.

9. Error Handling
Fail early with clear messages if:
- FFmpeg missing
- COLMAP missing
- CUDA unavailable or version mismatch (check against pinned version from section 4)
- Sparse reconstruction fails validation thresholds (section 3)
- Training checkpoint missing
- Viewer asset missing or format incompatible

10. Documentation
Include: installation, dependencies (exact pinned versions), directory structure, exact commands, expected outputs, troubleshooting, license note (from top of this doc), background/masking tradeoff note, Windows/WSL requirement if applicable.

11. Explicitly Exclude
Do NOT build: FastAPI, PostgreSQL, Redis, Airflow, Prefect, Celery, authentication, asset catalog, QA pipeline, MLflow, DVC, scale calibration, SAM masking, mesh export, multi-object support, cloud deployment, production architecture.
Those belong to future versions.

SUCCESS CRITERIA

Given one smartphone video of single automotive part:
1. Extract frames.
2. Run COLMAP successfully (passing defined validation thresholds).
3. Train vanilla Gaussian Splat (using pinned CUDA/PyTorch versions).
4. Open browser viewer.
5. Inspect reconstructed object interactively.

Primary objective: reliable end-to-end reconstruction, not feature completeness.
Write clean, modular, well-documented code. Prefer simplicity over abstraction.
Every component replaceable later. No unnecessary architecture before first successful reconstruction.