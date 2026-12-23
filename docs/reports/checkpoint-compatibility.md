# Results of 27 Real Checkpoints

`scripts/check_models.py report` writes these tables. The [design](../design/checkpoint-compatibility.md) describes the method and the rule for a pass. The workers were an RTX 5070 Ti with 16 GB and a Mac with an M1 Pro and 32 GB, with a Wi-Fi link of about 22 MB/s between them. The controller ran on the machine with the RTX.

## Exactness

The columns `rtx`, `mac`, and `split` show the largest relative error of all output tensors. *Noise* is the error of a second plain PyTorch run. "HIGH" marks an error above the limit, and "FAILED" a run that did not end. A "-" is a mode that did not run: the large models have no run on the Mac alone. "Equal" means that all modes gave the same final result as plain PyTorch, for example the same labels or the same 32 tokens. The last column counts the operations that ran on the CPU of the controller. They are correct, but slower.

| Checkpoint | Task | Noise | rtx | mac | split | Final result | CPU fallbacks |
|---|---|---|---|---|---|---|---|
| `Qwen/Qwen3-14B` | text | 2.1e-02 | 0.0e+00 | - | 1.8e-02 | equal | none |
| `tencent/Hy-MT3-7B` | text | 6.9e-03 | 0.0e+00 | - | 6.1e-03 | equal | none |
| `openai/gpt-oss-20b` (only 4 layers) | text | 0.0e+00 | 0.0e+00 | - | 0.0e+00 | equal | none |
| `Qwen/Qwen3.5-9B` | image-text | 1.7e-01 | 0.0e+00 | - | 1.4e-01 | equal | repeat_interleave 4, nonzero 2, masked_scatter_ 1 |
| `google/gemma-4-12B-it` | image-text | 7.4e-02 | 0.0e+00 | - | 7.1e-02 | split: another token at 8 | nonzero 2, masked_scatter_ 1 |
| `google/gemma-4-E2B-it` | image-text | 5.3e-02 | 0.0e+00 | - | 4.5e-02 | equal | nonzero 2 |
| `CohereLabs/cohere-transcribe-2.0` | speech | 1.4e-02 | 1.5e-02 | 4.0e-02 HIGH | 6.1e-02 HIGH | mac: error of `encoder_last_hidden_state` is 4.0e-02; split: error of `encoder_last_hidden_state` is 6.1e-02 | none |
| `openai/whisper-large-v3-turbo` | speech | 9.4e-04 | 0.0e+00 | 9.4e-04 | 9.4e-04 | equal | isin 19 |
| `nvidia/nemotron-3.5-asr-streaming-0.6b` | speech | 3.5e-04 | 3.8e-08 | 3.5e-04 | 5.3e-04 | equal | none |
| `mistralai/Voxtral-Mini-3B-2507` | audio-chat | 2.6e-01 | 0.0e+00 | - | 3.9e-01 | second: another token at 6; split: another token at 3 | nonzero 1 |
| `Roboflow/rf-detr-nano` | detection | 2.0e-01 | 0.0e+00 | 2.0e-01 | 1.3e-01 | equal | linspace 2, cat 1 |
| `PekingU/rtdetr_r101vd_coco_o365` | detection | 5.0e-01 | 2.2e-01 | 5.0e-01 | 4.9e-01 | equal | none |
| `facebook/sam2.1-hiera-large` | mask | 2.4e-04 | 1.0e-07 | 2.4e-04 | 5.1e-05 | equal | none |
| `facebook/mask2former-swin-large-ade-semantic` | segmentation | 2.4e-04 | 2.4e-05 | 2.4e-04 | 7.3e-05 | equal | linspace 6 |
| `depth-anything/Depth-Anything-V2-Small-hf` | depth | 2.1e-04 | 0.0e+00 | 2.1e-04 | 2.0e-04 | equal | none |
| `google/siglip2-base-patch16-224` | image-text-pair | 1.2e-05 | 0.0e+00 | 1.3e-05 | 0.0e+00 | equal | none |
| `facebook/dinov2-large` | features | 1.0e-05 | 0.0e+00 | 9.6e-06 | 9.2e-06 | equal | none |
| `facebook/vjepa2-vitl-fpc64-256` | video | 1.1e-04 | 0.0e+00 | 1.1e-04 | 1.1e-04 | equal | none |
| `timm/resnet50.a1_in1k` | classes | 4.1e-04 | 6.2e-05 | 4.1e-04 | 4.0e-04 | equal | none |
| `google/embeddinggemma-2` | embedding | 8.5e-07 | 0.0e+00 | 1.2e-06 | 0.0e+00 | equal | none |
| `answerdotai/ModernBERT-base` | fill-mask | 2.0e-06 | 0.0e+00 | 1.8e-06 | 1.3e-06 | equal | none |
| `google-t5/t5-base` | translation | 4.1e-07 | 0.0e+00 | 5.4e-07 | 4.7e-07 | equal | none |
| `google/timesfm-2.5-200m-transformers` | forecast | 4.4e-07 | 2.5e-07 | 5.5e-07 | 4.0e-07 | equal | none |
| `stable-diffusion-v1-5/stable-diffusion-v1-5` | image-generation | 4.4e-02 | 4.5e-02 | - | 4.2e-02 | equal | none |
| `black-forest-labs/FLUX.2-klein-4B` | image-generation | 7.8e-02 | 1.8e-03 | - | 8.5e-02 | equal | none |
| `Qwen/Qwen-Image-2.1` | image-generation | 1.0e-02 | 7.3e-04 | - | 7.0e-03 | equal | repeat_interleave 20, nonzero 10 |
| `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` | video-generation | 6.1e-02 | 5.6e-02 | - | 6.4e-02 | equal | _linalg_solve_ex 8 |

Three results need an explanation:

- **`gemma-4-12B-it` and `Voxtral-Mini-3B`** give another token in `split` at one place. In plain PyTorch, the two best tokens there have almost the same score: 22.5 and 22.375 for Gemma, and 22.375 for both tokens of Voxtral. The scores have 16 bits, and 0.125 is the smallest step at this size. Each choice is correct, and the text after this place differs.
- **`cohere-transcribe-2.0`** has a larger error in the hidden states of its encoder on the Mac, so two modes are above the limit. The scores and the text are equal to plain PyTorch. The model increases small rounding differences over its 48 layers. A change of 0.1% in the input moves the error against a 32-bit run between 1.5% and 4.4% on the Mac, and between 1.5% and 2.5% on CUDA. Each layer alone is as exact on the Mac as on CUDA. The 6.1% of `split` is above these values, so this result stays marked.

## Models that do not fit on the RTX

Each row has the time of one forward pass and the time for 32 new tokens. Plain PyTorch keeps a part of these models in the memory of the host. The column "densor before" has the times of the first test, where the worker moved all weights in and out in each step. The next column has the times with [the change for models larger than the GPU](../design/oversized-models.md). The tokens are the same, and the error is 0.

| Checkpoint | Size | Plain PyTorch with CPU offload | densor before, RTX alone | densor now, RTX alone | densor, RTX and Mac |
|---|---|---|---|---|---|
| `Qwen/Qwen3-14B` | 28 GB | 1.19 s / 39 s | 2.72 s / 88.7 s | 1.13 s / 22.1 s | 0.542 s / 5.22 s |
| `google/gemma-4-12B-it` | 24 GB | 0.961 s / 21.9 s | 3.05 s / 80.8 s | 0.777 s / 12.7 s | 2.38 s / 8.05 s |
| `Qwen/Qwen3.5-9B` | 19 GB | 3.79 s / 19.4 s | 5.95 s / 71.6 s | 4.14 s / 12.5 s | 3.88 s / 6.54 s |

## Times of all models

The first number is one forward pass, or one step for images and videos. The second number is the whole generation: 32 tokens, one image, or one video. These are the times without tuning. The three models that do not fit on the RTX have their new times in the column `rtx`. In `split`, the Mac had 40% of the bytes of the small models, 20% for speech recognition, and 10% to 50% of the large models. Plain PyTorch puts at most 10 GiB of weights on the RTX, so `Hy-MT3-7B` and `Qwen-Image-2.1` also use the memory of the host in the first column.

| Checkpoint | plain CUDA | rtx | mac | split |
|---|---|---|---|---|
| `Qwen/Qwen3-14B` | 1.19 s / 39 s | 1.13 s / 22.1 s | - | 0.542 s / 5.22 s |
| `tencent/Hy-MT3-7B` | 0.257 s / 8.07 s | 0.241 s / 1.19 s | - | 0.243 s / 1.75 s |
| `openai/gpt-oss-20b` (only 4 layers) | 0.022 s / 0.17 s | 0.055 s / 0.48 s | - | 0.125 s / 1.24 s |
| `Qwen/Qwen3.5-9B` | 3.79 s / 19.4 s | 4.14 s / 12.5 s | - | 3.88 s / 6.54 s |
| `google/gemma-4-12B-it` | 0.961 s / 21.9 s | 0.777 s / 12.7 s | - | 2.38 s / 8.05 s |
| `google/gemma-4-E2B-it` | 0.108 s / 0.5 s | 0.794 s / 1.96 s | - | 1.76 s / 16.7 s |
| `CohereLabs/cohere-transcribe-2.0` | 0.034 s / 0.14 s | 0.929 s / 2.38 s | 1.12 s / 4.41 s | 0.713 s / 2.77 s |
| `openai/whisper-large-v3-turbo` | 0.13 s / 0.3 s | 0.141 s / 0.63 s | 1.41 s / 6.3 s | 0.669 s / 2.2 s |
| `nvidia/nemotron-3.5-asr-streaming-0.6b` | 0.016 s / 0.05 s | 0.143 s / 0.84 s | 0.52 s / 7.87 s | 0.228 s / 2.15 s |
| `mistralai/Voxtral-Mini-3B-2507` | 0.116 s / 0.44 s | 0.287 s / 0.84 s | - | 1.2 s / 1.89 s |
| `Roboflow/rf-detr-nano` | 0.007 s | 0.071 s | 0.775 s | 0.315 s |
| `PekingU/rtdetr_r101vd_coco_o365` | 0.019 s | 0.361 s | 1.74 s | 1.17 s |
| `facebook/sam2.1-hiera-large` | 0.132 s | 0.191 s | 2.21 s | 3.31 s |
| `facebook/mask2former-swin-large-ade-semantic` | 0.034 s | 0.318 s | 0.991 s | 0.904 s |
| `depth-anything/Depth-Anything-V2-Small-hf` | 0.009 s | 0.06 s | 0.166 s | 0.171 s |
| `google/siglip2-base-patch16-224` | 0.01 s | 0.053 s | 0.343 s | 0.109 s |
| `facebook/dinov2-large` | 0.017 s | 0.068 s | 0.296 s | 0.184 s |
| `facebook/vjepa2-vitl-fpc64-256` | 0.142 s | 0.562 s | 5.43 s | 1.35 s |
| `timm/resnet50.a1_in1k` | 0.002 s | 0.059 s | 0.182 s | 0.232 s |
| `google/embeddinggemma-2` | 0.01 s | 0.356 s | 0.383 s | 0.291 s |
| `answerdotai/ModernBERT-base` | 0.004 s | 0.062 s | 0.166 s | 0.092 s |
| `google-t5/t5-base` | 0.007 s / 0.04 s | 0.099 s / 0.65 s | 0.224 s / 1.51 s | 0.124 s / 0.82 s |
| `google/timesfm-2.5-200m-transformers` | 0.227 s | 6 s | 7.64 s | 8.54 s |
| `stable-diffusion-v1-5/stable-diffusion-v1-5` | 0.035 s / 1.01 s | 0.155 s / 3.29 s | - | 0.995 s / 23.2 s |
| `black-forest-labs/FLUX.2-klein-4B` | 0.137 s / 0.86 s | 0.189 s / 1.21 s | - | 1.24 s / 5.02 s |
| `Qwen/Qwen-Image-2.1` | 0.4 s / 5.13 s | 0.239 s / 3.56 s | - | 1.6 s / 19.3 s |
| `Wan-AI/Wan2.1-T2V-1.3B-Diffusers` | 0.107 s / 3.14 s | 0.319 s / 6.15 s | - | 0.752 s / 16.8 s |

Most of the small models are slower on densor than in plain PyTorch, because the controller sends each operation to the worker. A forward pass with 2,000 operations needs about 0.1 s for that, also if the GPU needs only 0.01 s. TimesFM is the worst case: its code makes about 50,000 very small operations. Text models use step replay, so each later token needs only one message.
