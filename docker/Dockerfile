# ZaraVoice production GPU image: RVC v2 live server + quick-voice trainer. Plain Docker, so it also runs outside
# Modal (RunPod, Hetzner...):  docker build -f docker/Dockerfile -t zaravoice .
# Engines: RVC v2 ONLY (MIT). No Seed-VC / MeanVC2 / X-VC code or weights. No GPL components.
FROM pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 HF_HOME=/opt/hf
# git: fetch RVC; libsndfile1: soundfile. (No ffmpeg package: Debian's build is GPL; PyAV brings its own LGPL libs.)
RUN apt-get update && apt-get install -y --no-install-recommends git libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# RVC WebUI source (MIT), pinned; only its model/inference/training modules are used (no web UI, no extras).
ARG RVC_COMMIT=81eed5e8f68b6bed1789f682fe78cdd324495afc
RUN git clone https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI /opt/rvc \
    && cd /opt/rvc && git checkout ${RVC_COMMIT} && rm -rf .git RVCRealtimeVST docs

COPY docker/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

ENV RVC_DIR=/opt/rvc PYTHONPATH=/opt/app
COPY docker/download_models.py /opt/app/download_models.py
RUN python /opt/app/download_models.py
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

COPY server /opt/app/server
COPY config /opt/app/config
WORKDIR /opt/app
