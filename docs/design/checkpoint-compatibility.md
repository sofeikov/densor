# Compatibility Tests with Real Checkpoints

- **Related:** [more model families](more-model-families.md), [exact attention on a Mac](mac-attention-precision.md)

## 1. Problem

The earlier tests of model families use small models with random weights. They show that the operations run. They do not show that a real checkpoint loads, that it gives the right result on each GPU, or that models for images, speech, and video work.

*Example:* the attention of a Mac worker was not exact for a long time. The text still looked good, so only a comparison of the scores with CUDA showed the error.

## 2. Goals

- One command tests one real checkpoint and gives a clear result: pass or fail, with the reason.
- The test covers text, images, speech, video, time series, and generation of images.
- The test finds small numeric errors, and not only crashes.
- The documentation has a table with all results, also the bad ones.

## 3. Terms

- **Case:** a checkpoint with its real input and its task. *Example:* `rf-detr-nano` with a photo, and the task is to find the objects.
- **Mode:** the place where the case runs.

| Mode | Place |
|---|---|
| `reference` | plain PyTorch on CUDA |
| `second` | plain PyTorch in another way: on the CPU, or on CUDA with the other attention code if the model is large |
| `rtx`, `mac` | densor with one worker |
| `split` | densor with the layers on both workers |

- **Error:** the length of the difference to the `reference`, divided by the length of the reference, for the worst tensor of the output. *Example:* if all logits differ by about 0.1%, the error is 0.001.
  The largest single difference is not a good measure. In 16 bits, one unusual value can differ by half in two correct programs, and then each error would pass.
- **Noise:** the error of `second`. Two correct programs have this difference, because they round in different places.

## 4. When a mode passes

1. The error is at most twice the noise, or at most 1e-4.
2. The final result is equal. *Example:* the same labels, the same text, or boxes that differ by less than one pixel.

If the results differ but the reference has a tie at this place, the table says so. *Example:* two tokens have the same score in 16 bits. Then both texts are correct.

## 5. The tool

`scripts/check_models.py` has three commands:

- `list` shows the cases.
- `run CASE MODE` runs one case in one mode and writes the tensors and a JSON line. Each run is one process, so a crash or the memory of one model cannot change the next one.
- `report` compares the files and writes the table.

The `split` mode builds its `device_map` from the module tree and has no rule for one model. It takes the blocks of the model in their order and gives the first part of the bytes to the first worker.

The tool also counts the operations that fall back to the CPU of the controller. A fallback is correct but slow.

Inputs come from files that are already on the machine: two photos of scikit-learn, and a sentence that the speech program of macOS reads.

## 6. Limits

- One input for each checkpoint does not show that all inputs work.
- The tool needs `transformers`, a GPU, and large files, so it does not run in CI. Each error that it finds gets a small test in `tests/` that runs in CI.
- Checkpoints that need their own Python package are not in the list.
