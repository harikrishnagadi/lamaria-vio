#!/bin/bash
set -x
source ~/miniforge3/etc/profile.d/conda.sh
conda activate mast3r_fusion
export CUDA_HOME=$CONDA_PREFIX TORCH_CUDA_ARCH_LIST="12.0"
PB11=$(python -m pybind11 --cmakedir)
PYVER=$(python -c "import sys;print(\"%d.%d.%d\"%sys.version_info[:3])")
# GTSAM with system gcc 11.4 (conda gcc13 + boost1.78 = incomplete-type SFINAE conflict)
cd ~/lamaria/gtsam && rm -rf build && mkdir build && cd build
cmake .. -DCMAKE_C_COMPILER=/usr/bin/gcc -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
  -DGTSAM_BUILD_PYTHON=1 -DGTSAM_PYTHON_VERSION=$PYVER -DPYTHON_EXECUTABLE=$(which python) \
  -Dpybind11_DIR=$PB11 -DCMAKE_PREFIX_PATH=$CONDA_PREFIX -DCMAKE_INSTALL_PREFIX=$CONDA_PREFIX \
  -DGTSAM_BUILD_TESTS=OFF -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF
make python-install -j12 || exit 1
python -c "import gtsam; print(\"GTSAM_OK\")" || exit 1
cd ~/lamaria/mast3r-fusion
export PATH=$CONDA_PREFIX/bin:$PATH
pip install --no-build-isolation -e thirdparty/mast3r || exit 1
pip install --no-build-isolation -e thirdparty/in3d
pip install --no-build-isolation -e . || exit 1
python -c "import numpy, gtsam, mast3r, mast3r_fusion, torch, cv2; print(\"ALL_IMPORTS_OK\")"
echo "FIX4_DONE rc=$?"
