# LaMAria's official evaluator with its pinned pycolmap (Linux-only wheel); run on the Mac under amd64 emulation
FROM --platform=linux/amd64 python:3.12-slim
RUN pip install --no-cache-dir --find-links https://cvg-data.inf.ethz.ch/lamaria/packages/pycolmap/ \
      "pycolmap==3.13.0.dev0" "pyceres==2.6" projectaria-tools omegaconf "evo==1.31.1" scipy tqdm
COPY . /lamaria
RUN pip install --no-cache-dir --no-deps -e /lamaria
WORKDIR /lamaria
