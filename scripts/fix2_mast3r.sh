#!/bin/bash
set -x
source ~/miniforge3/etc/profile.d/conda.sh
conda activate mast3r_fusion
# GTSAM needs pre-1.80 boost (std::optional serialization conflict)
conda remove -y boost libboost libboost-devel libboost-headers libboost-python 2>/dev/null
conda install -y -c conda-forge "boost-cpp=1.78"
export CUDA_HOME=$CONDA_PREFIX PATH=$CONDA_PREFIX/bin:$PATH TORCH_CUDA_ARCH_LIST="12.0"
cd ~/lamaria/gtsam && rm -rf build && mkdir build && cd build
PYVER=$(python -c "import sys;print(\"%d.%d.%d\"%sys.version_info[:3])")
cmake .. -DGTSAM_BUILD_PYTHON=1 -DGTSAM_PYTHON_VERSION=$PYVER -DPYTHON_EXECUTABLE=$(which python) -DCMAKE_PREFIX_PATH=$CONDA_PREFIX -DCMAKE_INSTALL_PREFIX=$CONDA_PREFIX -DGTSAM_BUILD_TESTS=OFF -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF
make python-install -j12
cd ~/lamaria/mast3r-fusion
pip install --no-build-isolation -e thirdparty/mast3r
pip install --no-build-isolation -e thirdparty/in3d
pip install --no-build-isolation -e .
python -c "import gtsam, mast3r, mast3r_fusion; print(\"ALL_IMPORTS_OK\")"
echo "FIX2_DONE rc=$?"
