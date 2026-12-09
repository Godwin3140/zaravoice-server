# Third-party components and licences

Everything the ZaraVoice server uses, with its licence and where it comes from. Checked 2026-12-09 (not legal
advice; have a lawyer confirm before launch). Rule for this project: **only permissive licences** (MIT, BSD,
Apache-2.0, ISC, CC BY with attribution) for anything we choose. **Not included anywhere:** Seed-VC (GPL-3.0),
MeanVC2, X-VC / GLM-4-Voice tokenizer, praat-parselmouth (GPL-3.0), the Debian `ffmpeg` program (GPL build).

The server is a hosted service: no code below is distributed to customers (the desktop app talks to it over the
network), which matters for the few weak-copyleft system libraries listed in section 5.

## 1. Voice engine and models (GPU containers)

| Component | Used for | Licence | Link |
|---|---|---|---|
| RVC WebUI (Retrieval-based-Voice-Conversion-WebUI), commit 81eed5e | RVC v2 model code, real-time inference, training losses (only these modules; no web UI) | MIT | [repo](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI), [LICENSE](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/blob/main/LICENSE) |
| RVC pretrained v2 `f0G40k.pth` / `f0D40k.pth` (lj1995/VoiceConversionWebUI, rev e6d0c1a) | starting point of every quick voice | MIT (model card) | [weights](https://huggingface.co/lj1995/VoiceConversionWebUI) |
| HuBERT base / ContentVec (`hubert_base`, same repository) | speech content features | MIT (model card); ContentVec MIT; fairseq MIT | [ContentVec](https://github.com/auspicious3000/contentvec), [fairseq](https://github.com/facebookresearch/fairseq) |
| RMVPE `rmvpe.pt` (same repository) | pitch tracking | weights MIT; RMVPE code Apache-2.0 | [RMVPE](https://github.com/Dream-High/RMVPE) |
| faiss-cpu 1.9.0 | RVC retrieval index | MIT | [faiss](https://github.com/facebookresearch/faiss) |
| Resemble Enhance 0.0.1 (code) + `enhancer_stage2` weights (ResembleAI/resemble-enhance, rev 4e3510c) | restoring noisy / echoey / phone samples | MIT (code and weights) | [code](https://github.com/resemble-ai/resemble-enhance), [weights](https://huggingface.co/ResembleAI/resemble-enhance) |
| nara_wpe 0.0.11 | WPE de-reverberation before Resemble Enhance | MIT | [nara_wpe](https://github.com/fgnt/nara_wpe) |
| DeepSpeed | **not installed**: Resemble Enhance imports it only to train its own models; `docker/stubs/deepspeed` (our own code) is an inference-only stand-in | – | – |
| PyTorch 2.5.1, torchaudio, torchvision (from the `pytorch/pytorch:2.5.1-cuda12.1-cudnn9-runtime` image) | runtime | BSD-3 / BSD-2 / BSD-3 | [pytorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) |
| NVIDIA CUDA 12.1 + cuDNN 9 runtime libraries (in the PyTorch image) | GPU runtime | NVIDIA licence agreements (redistributable runtime; required by any GPU software) | [CUDA EULA](https://docs.nvidia.com/cuda/eula/), [cuDNN](https://docs.nvidia.com/deeplearning/cudnn/latest/reference/eula.html) |

Model weights that turn a recording into a voice are only as clean as their training data: RVC's pretrained
model is trained on VCTK (CC BY 4.0) per the RVC README; HuBERT/ContentVec on LibriSpeech (CC BY 4.0).

## 2. Our own code taken from the prototype

ZaraVoice Lab (our own repository `zaravoice-lab`): `server/gate.py`, `server/leveler.py` (ITU-R BS.1770 meter,
own implementation), `server/codec.py`, `server/rvc_engine.py` (port of RVC's MIT real-time loop),
`server/rvc_fast.py` (fast trainer, uses RVC's MIT modules), `server/quality.py`. Only the RVC-related parts were
copied; nothing from the Seed-VC, MeanVC2 or X-VC code paths.

## 3. Python packages in the server images

| Package | Licence | Link |
|---|---|---|
| numpy 1.26.4 | BSD-3 | [numpy](https://github.com/numpy/numpy/blob/main/LICENSE.txt) |
| scipy 1.13.1 | BSD-3 | [scipy](https://github.com/scipy/scipy/blob/main/LICENSE.txt) |
| librosa 0.10.2 | ISC (permissive, MIT-equivalent) | [librosa](https://github.com/librosa/librosa/blob/main/LICENSE.md) |
| librosa's dependencies: numba / llvmlite (BSD-2), audioread (MIT), pooch (BSD-3), scikit-learn (BSD-3), joblib (BSD-3), decorator (BSD-2), lazy_loader (BSD-3), msgpack (Apache-2.0), soxr (see section 5) | as listed | [librosa deps](https://github.com/librosa/librosa/blob/main/setup.cfg) |
| transformers 4.46.3, tokenizers, safetensors | Apache-2.0 | [transformers](https://github.com/huggingface/transformers/blob/main/LICENSE) |
| huggingface-hub 0.26.5 | Apache-2.0 | [hub](https://github.com/huggingface/huggingface_hub/blob/main/LICENSE) |
| soundfile 0.12.1 (Python part) | BSD-3 | [python-soundfile](https://github.com/bastibe/python-soundfile/blob/master/LICENSE) |
| av (PyAV) 13.1.0 (Python part) | BSD-3 | [PyAV](https://github.com/PyAV-Org/PyAV/blob/main/LICENSE.txt) |
| libopus (inside PyAV) | BSD-3 | [opus](https://opus-codec.org/license/) |
| fastapi 0.115.6 | MIT | [fastapi](https://github.com/fastapi/fastapi/blob/master/LICENSE) |
| starlette | BSD-3 | [starlette](https://github.com/encode/starlette/blob/master/LICENSE.md) |
| pydantic | MIT | [pydantic](https://github.com/pydantic/pydantic/blob/main/LICENSE) |
| uvicorn 0.32.1 | BSD-3 | [uvicorn](https://github.com/encode/uvicorn/blob/master/LICENSE.md) |
| websockets 13.1 | BSD-3 | [websockets](https://github.com/python-websockets/websockets/blob/main/LICENSE) |
| python-multipart 0.0.17 | Apache-2.0 | [python-multipart](https://github.com/Kludex/python-multipart/blob/master/LICENSE.txt) |
| PyYAML | MIT | [pyyaml](https://github.com/yaml/pyyaml/blob/main/LICENSE) |
| tqdm | MIT and MPL-2.0 (dual; see section 5) | [tqdm](https://github.com/tqdm/tqdm/blob/master/LICENCE) |
| Trainer only: omegaconf (BSD-3), resampy (ISC), tabulate (MIT), rich (MIT), celluloid (MIT), matplotlib (PSF-style matplotlib licence, BSD-compatible), pandas (BSD-3), ptflops (MIT), packaging (Apache-2.0 / BSD-2) | as listed | PyPI pages of each package |
| Modal client (`modal`, in every container and on the laptop) | Apache-2.0 | [modal-client](https://github.com/modal-labs/modal-client/blob/main/LICENSE) |

## 4. Laptop / test tools only (not in the servers)

| Package | Licence |
|---|---|
| httpx (BSD-3), pytest (MIT), PyJWT (MIT, only to prove website JWT libraries interoperate), uvicorn (BSD-3) | as listed |

## 5. Weak-copyleft system libraries (flag for the legal check)

These come in as unavoidable low-level dependencies, are used unmodified, dynamically linked, and only on our
servers (nothing is distributed to customers), so they impose no obligations on a hosted service. They are not
"permissive", so they are listed separately:

| Library | Pulled in by | Licence | Note |
|---|---|---|---|
| libsndfile | soundfile (reading/writing WAV/FLAC) | LGPL-2.1 | Debian package `libsndfile1` / wheel-bundled |
| FFmpeg libraries (libavcodec, libavformat...) | PyAV wheel (decoding uploaded audio/video, Opus) | LGPL-2.1 (PyAV's wheels are built without GPL parts) | the Debian `ffmpeg` program (GPL build) is deliberately NOT installed |
| libsoxr / python-soxr | librosa (resampling) | LGPL-2.1 | |
| tqdm (MPL-2.0 part) | transformers, RVC | MPL-2.0 / MIT dual | file-level copyleft, only if modified |
| Base OS packages of the Ubuntu / Debian images (bash, coreutils, glibc...) | container OS | various (GPL / LGPL) | standard OS components, not part of our product |

## 6. Data and voices

| Item | Licence / attribution |
|---|---|
| **TEST preset "Speaker 3752 HD"** (`test_3752_hd`): RVC voice trained in the prototype on ~10 min of LibriTTS-R speaker 3752 | Training data: LibriTTS-R (Koizumi et al., 2023), derived from LibriTTS (Zen et al., 2019) / LibriSpeech / LibriVox public-domain recordings. **CC BY 4.0** — [dataset](https://www.openslr.org/141/). Attribution required. A voice of a real (anonymous) volunteer: **test only, replace before launch**. |
| **TEST preset "VCTK p226"** (`test_vctk_p226`): RVC voice (48 kHz) trained in the prototype on ~14 min of VCTK speaker p226 | CSTR VCTK Corpus 0.92 (Yamagishi, Veaux, MacDonald, University of Edinburgh). **CC BY 4.0** — [dataset](https://datashare.ed.ac.uk/handle/10283/3443). Attribution required. **Test only, replace before launch.** |
| Test audio in `tests/data/` (`up3752_20s.wav`, `up3752_10s.wav`, `speech_60s.wav`) | LibriTTS-R speakers 3752 and 84, **CC BY 4.0** (utterance lists in the prototype's `voices/ATTRIBUTION.md`). Noisy / echoey / phone versions are made by the tests themselves (no third-party noise recordings). |

**Real preset voices** must come from voice actors with a signed contract that allows a commercial voice model
(docs/OPERATIONS.md, "Add a new preset voice"); add each one to this table with its licence.

## 7. Services

| Service | Terms |
|---|---|
| Modal (hosting: GPUs, volumes, dictionaries) | [Modal terms](https://modal.com/legal/terms) and DPA; data stays in the Modal workspace (region set in `config/<env>.json`) |
