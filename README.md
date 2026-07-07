steps to run

cd project/
# Install dependencies
uv venv --python 3.10
source .venv/bin/activate
uv pip install -e .
uv pip install torch==2.0.1+cu118 --index-url https://download.pytorch.org/whl/cu118

# Clone gaussian-splatting + build extensions
git clone --recursive https://github.com/graphdeco-inria/gaussian-splatting.git
pip install gaussian-splatting/submodules/diff-gaussian-rasterization
pip install gaussian-splatting/submodules/simple-knn

# Run pipeline
bash scripts/extract_frames.sh
bash scripts/run_colmap.sh
bash scripts/train_gaussian.sh
bash scripts/launch_viewer.sh
