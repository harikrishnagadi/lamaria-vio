#!/bin/bash
source ~/miniforge3/etc/profile.d/conda.sh
export http_proxy=http://127.0.0.1:3128 https_proxy=http://127.0.0.1:3128
# Clone working env (local; reuses torch 2.7.1+cu128, no network download)
conda env list | grep -q "^bakeoff " || conda create -n bakeoff --clone mast3r_fusion -y >/tmp/clone.log 2>&1
conda activate bakeoff
echo "cloned rc=$?"
pip install --no-build-isolation mapanything 2>&1 | tail -6
python -c "import mapanything, torch; print('MAPANYTHING_IMPORT_OK torch', torch.__version__)" 2>&1 | tail -3
echo "BAKEOFF_ENV_DONE rc=$?"
