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
| `second` | plain PyTorch in another way: on the CPU, or on CUDA with the other attention code if the model is large or generates images |
| `rtx`, `mac` | densor with one worker |
| `split` | densor with the layers on both workers |

- **Error:** the length of the difference to the `reference`, divided by the length of the reference. Each tensor of the output has its own error, and the table shows the largest one. *Example:* if all logits differ by about 0.1%, the error is 0.001.
  The largest single difference is not a good measure. In 16 bits, one unusual value can differ by half in two correct programs, and then each error would pass.
- **Noise:** the error of `second`, also for each tensor. Two correct programs have this difference, because they round in different places.

## 4. When a mode passes

1. The error of each tensor is at most twice the noise of the same tensor, or at most 1e-4. So a side output with much noise cannot hide an error of the main output. *Example:* RT-DETR sorts its 300 best guesses by their score. If two guesses change places, the noise of the hidden states is 50%. The scores before the sort have a noise of 0.09%, so an error there is still visible.
2. The final result is equal. *Example:* the same labels, the same text, or boxes that differ by less than one pixel. A text can also differ from a place where the two best tokens of plain PyTorch have almost the same score. This needs a check by hand, and the [report](../reports/checkpoint-compatibility.md) names each such place.

The table names each place where a text differs, also for `second`. *Example:* `second` gives another token at position 6, because two tokens have almost the same score in 16 bits. Then two correct programs differ, and the text after this place says nothing about densor.

## 5. The tool

`scripts/check_models.py` has three commands:

- `list` shows the cases.
- `run CASE MODE` runs one case in one mode and writes the tensors and a JSON line. Each run is one process, so a crash or the memory of one model cannot change the next one.
- `report` compares the files and writes the table. A run that fails or stops is in the table too, with its reason. An old result cannot hide it, because each run deletes the result of the earlier one first.

The workers need the names `rtx` and `mac`, for example `DENSOR_WORKERS=rtx=127.0.0.1:7701,mac=127.0.0.1:7702`.

The `split` mode builds its `device_map` from the module tree and has no rule for one model. It takes the blocks of the model in their order and gives the first part of the bytes to the first worker.

The tool also counts the operations that fall back to the CPU of the controller. A fallback is correct but slow.

Inputs come from files that are already on the machine: a photo of scikit-learn, and a sentence that the speech program of macOS reads.

## 6. Errors that the tests found

The errors of the general command and of pinned models are in [operations by name](operations-by-name.md) and [direct calls of pinned models](pinned-model-calls.md). The tests of large checkpoints and of generation found seven more:

- **Quantized formats.** densor has its own layers for some formats, such as FP8 and GPTQ. `gpt-oss-20b` uses `mxfp4` and did not load. `transformers` has steps that make plain weights from such a format, in the same table as the renames. So densor asks the quantizer of `transformers` for these steps and runs them during the load, one tensor at a time. *Example:* a tensor with blocks of 4 bits and a tensor with scales become one weight in `bfloat16`. densor has no rule for `mxfp4`: each format with a `dequantize` step works. The model then needs as much memory as without quantization.
- **Files that the model does not use.** Some repositories have a second copy of the weights for another program. If only the needed files are in the cache, the Hub library calls the cache incomplete, and the load failed. Now the main file or the index of the model is enough. `transformers` does the same.
- **Inputs of `densor.generate`.** The controller chooses the tokens, so the token IDs and their mask go to the CPU. Before, each input with the ending `_ids` or `_mask` went there, also the positions of the parts of an image. Now the inputs that describe the text go to the CPU: the token IDs, their mask and positions, those of the decoder, and each other input with the shape of the token IDs. If the model has no token IDs as input, as in speech recognition, all inputs stay on the workers.
- **Cache layers without data.** The last layers of Gemma 4 use the keys of earlier layers. The cache of `transformers` has a `DummyLayer` for each of them, and it holds nothing. densor did not know this class, so each token ran from Python. Now replay ignores these layers. `gemma-4-e2b` writes 32 tokens in 3.0 s instead of 9.8 s, and each later token takes 24 ms instead of 285 ms.
- **A server that closes a connection.** A worker without the checkpoint file streams its tensors over HTTP. A small read tried again after a break, but a stream did not, so one closed connection stopped the load of `gpt-oss-20b`. Now the stream continues at the byte where it stopped. It gives up after five attempts without new data. *Example:* the connection breaks after 3 of 10 MB. The next request asks for the bytes from 3 MB on, and the first 3 MB stay in place.
- **Small operands with a large result.** Each layer of `Qwen-Image-2.1` selects a scale for each token from two small rows. The rows were on the RTX, so the 8.6 MB of the result were made there and then went to the Mac, four times in each layer. Now such an operation runs on the worker of the current layer ([rule 3](compute-follows-weights.md)). With 10% of the bytes on the Mac, a step takes 1.6 s instead of 25.8 s, and an image 19 s instead of 270 s.
- **Lookup in a part of a table.** `F.embedding(places, table[0])` read the table to the controller. Now it runs on the worker by its name, as `masked_scatter` and `nan_to_num` do.

## 7. Limits

- One input for each checkpoint does not show that all inputs work.
- The tool needs `transformers`, a GPU, and large files, so it does not run in CI. Each error that it finds gets a small test in `tests/` that runs in CI.
- `gpt-oss-20b` runs with its first 4 of 24 layers in all modes, because the plain program has too little memory. So the test does not see the later layers, and the times are not for the full model.
- `gemma-4-e2b` does not use replay when its layers are on two workers, so each token takes about 0.5 s and 32 tokens take 17 s. The token ID goes to both workers, and a worker also calculates a value that is equal to the token ID for text. Replay cannot tell which of the two is the source of the upload, so it does not start.
- Checkpoints that need their own Python package are not in the list.
