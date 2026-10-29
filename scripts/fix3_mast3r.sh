#!/bin/bash
set -x
source ~/miniforge3/etc/profile.d/conda.sh
conda activate mast3r_fusion
# 1) Repair numpy (conda/pip double-install left a hollow package)
conda remove -y --force numpy 2>/dev/null
pip uninstall -y numpy 2>/dev/null
rm -rf $CONDA_PREFIX/lib/python3.11/site-packages/numpy*
pip install "numpy==2.1.3"
python -c "import numpy, torch, cv2; print(\"numpy\", numpy.__version__, \"torch ok, cv2 ok\")" || exit 1
# 2) Proper pybind11 for GTSAM wrap
pip install pybind11
PB11=$(python -m pybind11 --cmakedir)
export CUDA_HOME=$CONDA_PREFIX PATH=$CONDA_PREFIX/bin:$PATH TORCH_CUDA_ARCH_LIST="12.0"
cd ~/lamaria/gtsam && rm -rf build && mkdir build && cd build
PYVER=$(python -c "import sys;print(\"%d.%d.%d\"%sys.version_info[:3])")
cmake .. -DGTSAM_BUILD_PYTHON=1 -DGTSAM_PYTHON_VERSION=$PYVER -DPYTHON_EXECUTABLE=$(which python) -Dpybind11_DIR=$PB11 -DCMAKE_PREFIX_PATH=$CONDA_PREFIX -DCMAKE_INSTALL_PREFIX=$CONDA_PREFIX -DGTSAM_BUILD_TESTS=OFF -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF
grep pybind11_INCLUDE CMakeCache.txt
make python-install -j12 || exit 1
# 3) Project packages
cd ~/lamaria/mast3r-fusion
pip install --no-build-isolation -e thirdparty/mast3r || exit 1
pip install --no-build-isolation -e thirdparty/in3d
pip install --no-build-isolation -e . || exit 1
python -c "import numpy, gtsam, mast3r, mast3r_fusion, torch, cv2; print(\"ALL_IMPORTS_OK\")"
echo "FIX3_DONE rc=$?"
