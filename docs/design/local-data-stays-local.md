# Keep Local Data on Its Worker

## 1. Problem

Some operations sent data through the controller although the data was already on the right worker. The controller read the data, waited for it, and sent it back.

| Operation | What moved | Example |
|---|---|---|
| Write into a view | The source, and the full storage of the destination twice | `y[..., :8].copy_(z)` on 25,600 bytes sent 25,600 bytes up and 51,200 bytes down |
| Cast of a transposed tensor | The same, because PyTorch gives the result the transposed layout | `x.transpose(1, 2).float()` |
| `fill_` and `zero_` on a slice | The full storage twice | `y[:, 0].zero_()` |
| Embedding | The token indices | `embed(ids)`, with `ids` on the worker of the table |
| Layer norm, RMS norm | The weight and the bias, for each call | Each layer norm waited two times, and three times for 16-bit types |
| Attention | The full mask, for each call | A mask with one row for eight sequences |

This cost time on a slow link. It also stopped replay: a payload that comes from a read of the same step must be found again in each step, and some payloads could not be found.

There was also an error. If a batch is split over two workers and the mask has a row for each sequence, each worker got all rows of the mask. The shapes did not match, and the operation failed.

## 2. Rule

**An operand that is whole on the worker that needs it is named by its shard ID. It is not read.** *Example:* the layer norm command has `weight_id: 17`, and the worker reads shard 17 from its own memory.

An operand on another worker moves to the worker that needs it. The other data of that worker does not move. *Example:* `y[0] = z`, with `y` on worker 0 and `z` on worker 1. Only `z` moves.

The conditions use only the place, the layout, and the type of the tensors. There is no rule for one model.

## 3. Design

### 3.1 Write into a view

`_handle_copy_from` handles a copy into a complete tensor as before. A copy into a view now does this:

1. It finds the part of the view on each worker. *Example:* a batch of four rows is split over two workers. `y[:, 3]` has two parts with two rows each.
2. It finds the values for each part. If they are on the same worker, nothing moves. If they are on another worker, they move as in [compute follows the weights](compute-follows-weights.md), section 4.2. If they are in the memory of the controller, only these values are sent.
3. It sends one `UNARY` command with the operation `CAST` for each part. `in_view` and `out_view` describe the two layouts.

A source that repeats values moves once, without the repetition. *Example:* `y[:, :4] = 0.5` makes a tensor with one element. This element moves, and the worker expands it.

A copy into a complete tensor uses the same way if one stored row gives all rows. *Example:* `x.expand(1000, 4).clone()`, with `x` on one worker and the result on two workers. Only the row with four elements moves to the other worker.

The CPU fallback uses the same way to write its result into a view.

The old way through the controller stays for these cases:

- The elements of the destination share memory with each other. *Example:* `x.expand(4, 3)` has four rows in the memory of one row.
- One row of the destination is on two workers.
- The destination has another type than its storage.

### 3.2 Aliases

The source and the destination can be two views of one storage. *Example:* `x[..., 1:] = x[..., :-1]`. The worker first makes a new tensor from the source, and then writes it. So the result does not depend on the order in which elements are written. The controller did the same before.

A write changes the storage, so its replicas on other workers are dropped before and after the command, as for each other write.

A shard can have a transposed layout in the memory of the worker. A view counts the elements in the normal order. The worker therefore changes the shard to the normal layout before it writes through a view.

### 3.3 `fill_` and `zero_` on a slice

`INPLACE_INIT` has a new field `view`. The worker fills only this part. `normal_` and `uniform_` on a slice still use the CPU, so that a seed on the controller gives the same values as before.

These operations no longer wait for the queue to be empty. Each worker runs its commands in order, so the wait had no function.

### 3.4 Embedding

If the table is on one worker and the index is on the same worker, the command has `index_id` and `index_view`, as for `index_select`. The worker then checks the range of the index. An index that is out of range gives an error at the next synchronization, and not at the call.

An index can be empty. *Example:* `ids[0]`, with `ids` of the shape `(1, 0)`. A view of an empty tensor uses the shard of this tensor. Before, the controller gave the view a new shard ID that no worker knew, and most operations on such a view failed. A tensor now gets new shards after a resize only if it has elements.

### 3.5 Layer norm and RMS norm

The weight and the bias are named by ID when they are on the worker of the input. This applies to the forward and the backward commands.

The controller must know the type of the mean and of the inverse deviation, which layer norm returns for the backward pass. For 16-bit inputs, this type depends on the device and on the type of the weight. *Example:* with `bfloat16`, the CPU returns `bfloat16`, and CUDA returns `float32`. The controller waited for the answer to learn it.

Now the controller chooses the type: `float32` for a 16-bit input, and the type of the input in all other cases. The worker converts the two tensors to this type (`stat_dtype`). In the backward pass, the worker converts them to the type that its device needs. No value is lost, because `float32` contains all values of the 16-bit types.

The backward pass of RMS norm used a wrong default epsilon for 16-bit inputs. PyTorch calculates these inputs in `float32` and uses the epsilon of `float32`. The worker used the epsilon of the 16-bit type, and the gradients had an error of up to 4%. The worker now uses the epsilon of `float32` too. *Example:* `F.rms_norm(x, (8,))` with a `bfloat16` input uses 1.2e-7, and not 0.0078.

A gradient that is not split like the input is first copied to the places of the input. *Example:* the input has 16 bits and the weight has 32 bits. The CPU fallback cannot run this backward pass, so the native way must accept it.

A norm over all dimensions gives a mean and an inverse deviation with one row, although the input can have more rows. If all three are whole on one worker, the backward pass runs there and does not compare the rows. *Example:* `F.layer_norm(x, (4, 8))` with a gradient on another worker. The input with four rows and the mean with one row move to the worker of the gradient. The same is true for RMS norm.

The CPU accepts a 16-bit input with 32-bit weights, but CUDA gives an error and MPS stops the process. For this case, a GPU worker calculates in `float32` and returns the result in the type of the input. *Example:* a `bfloat16` input with a `float32` weight gives a `bfloat16` result on each worker.

### 3.6 Attention mask

If the mask has as many dimensions as the query and more than one row, each worker gets only the rows of its sequences. In all other cases, each worker gets the full mask. In both cases, the mask is named by ID if the worker has it. A mask that repeats one row, such as `mask.expand(8, 1, 64, 64)`, is sent as one row.

### 3.7 New destination of a copy

This applies when a tensor is pinned, as in [compute follows the weights](compute-follows-weights.md). PyTorch allocates the result of `x.float()` first and then copies into it. The new tensor was split over the workers, also if `x` was whole on one worker. It is now allocated again on the worker that runs the operation, as for `out=` arguments. This applies only to a tensor that no operation has used. *Example:* the mixture-of-experts code of `transformers` counts the tokens of each expert with `expert_ids.float()`, `histc`, and `cumsum`. The result of `float()` now stays on the worker of `expert_ids`. A `histc` or `cumsum` on one worker does not wait, but on a split tensor it does.

A copy that makes many rows from one stored row stays split if the result is much larger than this row, as in [compute follows the weights](compute-follows-weights.md), section 4.4. Else a small source could fill one worker. *Example:* the result of `x.expand(1000, 4).clone()` has 500 rows on each of two workers. A repetition in each row does not count, because a split divides only the rows. *Example:* attention with fewer key heads than query heads repeats each key head. The repeated keys stay on the worker of the keys, which also calculates the attention.

## 4. Compatibility

The commands have new optional fields: `weight_id`, `weight_view`, `bias_id`, `bias_view`, `stat_dtype`, and `view`. The controller and the workers must have the same version, as for the earlier changes of the commands.

`torch.native_layer_norm` on a 16-bit input now gives the mean and the inverse deviation in `float32` on all workers.

## 5. Verification

1. For each write in section 1, the result equals the CPU result, and the controller sends and reads no tensor data.
2. Views of one storage, expanded sources, transposed shards, a source on another worker, and split tensors give the CPU result.
3. Layer norm, RMS norm, and attention give the CPU results and gradients, for whole and for split tensors.
4. An index out of range gives an error. A view of an empty index gives an empty result.
5. Eight model families of `transformers` give the same tokens as the CPU, in `float32` and `bfloat16`: `gemma3`, `cohere`, `deepseek_v3`, `mamba2`, `nemotron_h`, `gpt2`, `mixtral`, and `gemma4`. One case fails before and after this change: sampling with `gpt2` in `bfloat16` raises a `ReplayError`.

## 6. Results

All numbers are from tiny random models on two CPU workers. "Waits" counts the calls that stop Python until a worker answers.

One operation, tensor bytes up and down:

| Operation | Before | After |
|---|---|---|
| `x.transpose(1, 2).float()` | 51,200 / 76,800 | 0 / 0 |
| `y[..., :8].copy_(z)` | 25,600 / 51,200 | 0 / 0 |
| `F.pad` | 32,768 / 58,368 | 0 / 0 |
| `y[:, 0] = 0` | 25,600 / 25,602 | 0 / 0 |

One forward pass of a short prompt, called directly:

| Family | Type | Waits | Bytes up | Bytes down |
|---|---|---|---|---|
| `gemma3` | `bfloat16` | 185 to 2 | 21,008 to 176 | 41,664 to 96 |
| `cohere` | `bfloat16` | 65 to 2 | 20,976 to 144 | 41,664 to 96 |
| `deepseek_v3` | `float32` | 100 to 35 | 27,492 to 1,584 | 44,136 to 1,824 |
| `mamba2` | `float32` | 97 to 48 | 1,868,256 to 128 | 2,037,600 to 0 |
| `nemotron_h` | `float32` | 49 to 24 | 50,464,992 to 128 | 55,523,424 to 0 |
| `gpt2` | `float32` | 23 to 3 | 3,744 to 96 | 3,648 to 0 |
| `mixtral` | `float32` | 67 to 26 | 1,888 to 1,680 | 1,952 to 1,632 |
| `gemma4` | `bfloat16` | 186 to 4 | 496 to 304 | 384 to 192 |

`deepseek_v3` and `gemma4` can now replay their decode steps.

Some waits stay:

- An index that is split over the workers still goes through the controller. *Example:* the experts of `mixtral`, when the model is called without `densor.generate`.
- A few binary operations of `mamba2` and `nemotron_h` in `bfloat16` read one operand.
