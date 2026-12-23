# Load checkpoints that transformers 5 renames or converts

## Problem

`from_pretrained(..., device_map="densor:0")` compares the tensor names in the checkpoint with the names in the model.
transformers 5 changed the names and the layout of many models.
It keeps the old checkpoints usable with a table in `transformers/conversion_mapping.py`.
densor did not read this table.

Thus LLaVA, Qwen2-VL, Qwen2.5-VL, ViT, DINOv2, Mixtral, and Qwen3-MoE did not load.
The user got the error "Missing checkpoint parameter(s) remained on meta device".
The same folder loads on the CPU without a problem.

## Terms

**Rename.** An entry that changes only the name of a tensor. The data stays the same.

> Example: the ViT checkpoint has `vit.encoder.layer.0.layernorm_before.weight`. The model has `vit.layers.0.layernorm_before.weight`.

**Conversion.** An entry that makes new tensors from checkpoint tensors. It can merge, split, or transpose them.

> Example: a Mixtral checkpoint has one tensor for each expert, such as `experts.0.w1.weight` and `experts.1.w1.weight`. The model has one tensor `experts.gate_up_proj` for all experts.

**Part.** A checkpoint tensor that is an input of a conversion.

> Example: `experts.0.w1.weight` is a part of `experts.gate_up_proj`.

**Target.** A model parameter or buffer that a rename or a conversion fills.

> Example: `experts.gate_up_proj` is the target of all `w1` and `w3` parts of one layer.

## Design

### Read the table

`densor/hf_conversion.py` calls `get_model_conversion_mapping(model, key_mapping)` of transformers.
The function returns the entries for the model and its submodels, in the correct order.
densor has no rules of its own for single models.
A new entry in transformers works without a change in densor.

densor uses the table only when the model is a `PreTrainedModel` and `transformers.conversion_mapping` exists.
In all other cases the loader works as before.
This includes transformers 4 and models that are plain `torch.nn.Module` objects.

### Plan the names

The plan uses only the headers of the checkpoint files.
For each checkpoint tensor, densor does these steps:

1. Apply each rename in turn.
2. Apply the first conversion that matches.
3. If the model does not have the new name but has the old name, keep the old name.
4. Add or remove `base_model_prefix`, if this gives a name that the model has.

These are the same steps as in transformers.
The tensors are visited in the same order too, because the order of the parts sets the order of the experts.
In this order, expert 2 comes before expert 10.

The result has three groups: direct tensors, conversions, and unexpected tensors.

### Load the direct tensors

A renamed tensor uses the same path as before.
Each worker reads its rows from its own copy of the file.
The controller sends only the byte ranges.

### Load the conversions

The controller makes one conversion at a time:

1. Read the parts of this conversion. Change their data type, if the user asked for a data type.
2. Run the operations of transformers on the CPU.
3. Compare the shape of each result with the model.
4. Send the result to its device from the `device_map`, and wait until the workers have it.
5. Free the memory.

The controller memory depends on the largest conversion, not on the size of the checkpoint.
At its peak it holds about two copies of the result, because the merge needs the parts and the result at the same time.

> Example: the experts of one layer have 1 GB. The controller needs about 2 GB for the merge, also when the model has 48 layers.

The conversions run before the direct load. Thus a conversion that cannot work fails before the workers read the large files.

If the files are remote and not in the cache, the controller reads the parts with HTTP Range requests.

The data of a conversion goes through the controller.
A merge on the worker would need less network traffic, but the operations of transformers are Python code on whole tensors.
This change does not add such a path.

The optional `DENSOR_WIRE_DTYPE` setting casts the floating-point data that the controller sends.
The cast loses precision, and the worker keeps the result.
It thus changes merged and split weights, in the same way as each other tensor that the controller uploads.
Weights that a worker reads from its own file do not change.

> Example: with `DENSOR_WIRE_DTYPE=bf16`, the merged experts of a float32 Mixtral differ from the file by up to 2.4e-4. Its attention weights are equal.

Do not set `DENSOR_WIRE_DTYPE` during the load if the weights must be exact.
`DENSOR_WIRE_COMPRESS=lz4` does not change data.

### Quantized checkpoints

The quantization step looks for names such as `q_proj.weight_scale_inv` next to `q_proj.weight`.
It now gets the renamed names, thus a quantized checkpoint can have old names too.

If the user asks for quantization during the load, the result of a conversion is quantized before it goes to its device.

densor cannot merge parts that are already quantized, such as FP8 experts.
Such parts need their scales, and a plain merge would give wrong weights.
This case gives an error.

### Save the model

transformers keeps the used entries in `model._weight_conversions`.
`save_pretrained` uses them to write the original names.
The loader sets the same attribute.

The loader leaves out an entry if it quantized a result of this entry during the load.
Quantized tensors have their own scales, so transformers cannot join them again.
They keep their new names in the saved files, and densor can load these files.

> Example: the Nomic-BERT checkpoint has one tensor `Wqkv`. After a load with `load_in_8bit=True`, `save_pretrained` writes `q_proj`, `k_proj`, and `v_proj`, each with its own `SCB` scale.

### LoRA adapters

An adapter for an old checkpoint has the old module names.
transformers renames them with the same table, and so does densor.

The table has patterns for tensor names of the base model.
Thus densor adds `.weight` to the module name, applies the renames, and removes `.weight` again.
If the model does not have the new module name, densor tries the name in the adapter.

> Example: the adapter has `vit.encoder.layer.0.attention.attention.query.lora_A.weight`. The table renames `vit.encoder.layer.0.attention.attention.query.weight`, and the factor goes to the module `vit.layers.0.attention.q_proj`.

The patterns in `rank_pattern` and `alpha_pattern` are compared with the module name in the adapter.

densor cannot convert the factors of a base weight that is merged or split, such as `Wqkv`.
These tensors, and all other adapter tensors that the model cannot use, are in a warning and in `unexpected_keys`.
If the model can use no tensor of the adapter, the load gives an error.

## Errors

| Case | Error |
| --- | --- |
| An operation of transformers fails, for example because an expert is missing | `ValueError` with the target, the operations, and the number and names of the parts for each source pattern |
| The result has a different shape than the model | `ValueError` with both shapes and the parts. With `ignore_mismatched_sizes=True`, the target goes into `mismatched_keys` |
| The parts are quantized | `ValueError` with the names of the parts |
| The model can use no tensor of a LoRA adapter | `ValueError` with the names of the adapter tensors |
| No entry fits, and a parameter gets no data | `RuntimeError` with the names of the parameters and of the unused checkpoint tensors |

After an error, the loader frees all shards that it made, as before.

## Edge cases

- **Tied weights:** `tie_weights()` runs after all targets have their data, as before.
- **Sharded checkpoints:** the parts of one conversion can be in different files. Each file is opened once for each conversion.
- **Splits:** one checkpoint tensor can fill several targets. Each target can have a different device.
- **Mixed `device_map`:** a result can go to all workers, one worker, the CPU, or the disk store.
- **`key_mapping=`:** the argument of `from_pretrained` goes to transformers, which puts these renames first.
- **Old `.bin` checkpoints:** they use the same plan. A file in the format from before PyTorch 1.6 is read again for each conversion.

## Compatibility

`load_lora_adapter` has two new optional arguments, `key_mapping` and `unused_keys`. No other public function changes its arguments.
An adapter that matches no module now gives an error. Before, the model stayed the base model without a message.
A model that sets `_checkpoint_conversion_mapping` or `_weight_conversions` still gives an error if the table of transformers is not available.

## Verification

- Unit tests use small stand-in classes for the table, because the test machines do not have transformers.
- One test uses real transformers and skips when it is not installed.
- Tiny random models are saved with `save_pretrained` and loaded with one worker, and with two workers and pinned layers. The outputs must be equal to the CPU model.
- The peak controller memory of a merge is measured with a larger random tensor.
- LoRA adapters with old and new names must give the same outputs.
- A model that was quantized during the load is saved and loaded again. The outputs must be equal.

### Results

The models are 22 tiny random models of transformers 5.27.1, on CPU workers.
They include the seven models from the problem above, and also OLMoE, DeepSeek-V3, Granite-MoE, Phi-MoE, Jamba, Nomic-BERT, Swin, SegFormer, and VideoMAE.

| Run | Weights | Largest difference of the outputs |
| --- | --- | --- |
| One worker | equal | 0 |
| Two workers, pinned layers, checkpoint in many files | equal | 0 |
| Two workers, pinned layers, some layers on the CPU | equal | 0 |
| Two workers, pinned layers, `.bin` file | equal | 0 |
| Two workers, rows split over the workers | equal | 7.7e-07 |
| Two workers, `dtype=torch.float16` | equal | not compared |

`save_pretrained` after the load wrote the original tensor names for all models.

LLaVA and ViT gave the same outputs for an adapter with old names and an adapter with new names.
Nomic-BERT, Mixtral, and ViT were loaded with 8-bit, 4-bit, and FP8 quantization, saved, and loaded again.
The outputs before and after the second load were equal.

The peak memory of the controller was measured with a Mixtral checkpoint of random numbers.
Each layer has 16 experts, and its largest target has 256 MiB.
The worker ran in its own process.

| Layers | Checkpoint | Growth of the anonymous memory |
| --- | --- | --- |
| 1 | 400 MiB | 520 MiB |
| 2 | 800 MiB | 261 to 518 MiB |
| 4 | 1,600 MiB | 517 to 518 MiB |

Each size had three runs.
The memory was read every 3 ms, so a very short peak can be missing.
The growth does not follow the size of the checkpoint.
