#!/bin/bash
source ~/miniforge3/etc/profile.d/conda.sh
conda activate bakeoff
export http_proxy=http://127.0.0.1:3128 https_proxy=http://127.0.0.1:3128 ALL_PROXY=http://127.0.0.1:3128
cd ~/lamaria
[ -d map-anything ] || git clone https://github.com/facebookresearch/map-anything.git 2>&1 | tail -3
cd map-anything
echo "=== repo contents ==="; ls | head
pip install --no-build-isolation -e . 2>&1 | tail -8
python -c "import mapanything; print('MAPANYTHING_OK'); from mapanything.models import MapAnything; print('MODEL_CLASS_OK')" 2>&1 | tail -4
echo "INSTALL2_DONE rc=$?"
