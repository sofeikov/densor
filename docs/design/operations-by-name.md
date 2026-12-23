# More Operations on the Workers, and Complex Numbers

- **Related:** [compute follows weights](compute-follows-weights.md), [compatibility tests](checkpoint-compatibility.md)

## 1. Problem

Densor has a command for each operation that language models use often. All other operations use the CPU fallback: the controller reads the tensors from the workers, computes on its CPU, and sends the result back. The result is right, but each such operation costs two transfers.

Models for images, speech, and video use many operations of this kind. *Example:* the first layers of a ResNet use `max_pool2d`, and an object detector uses `grid_sampler_2d` in each layer.

Complex numbers did not work at all. The backend stopped with "Unsupported densor scalar type". Some image generators turn their positions with complex numbers.

## 2. One command for many operations

The new command `ATEN` carries the name of a PyTorch operation, its overload, its shard IDs, and its other arguments. The worker calls the operation of the same name.

*Example:* `F.max_pool2d(x, 2)` becomes `{"cmd": "aten", "op": "max_pool2d_with_indices", "overload": "", ...}` with the shard ID of `x`.

- **Fixed list.** `densor/aten_ops.py` has the list of allowed operations. The controller and the worker both check it. All of them only compute new tensors from their input. A request with another name is an error. So the command cannot read a file or start a program.
- **Order of the steps.** The controller first tries the command for this operation, then `ATEN`, and then the CPU fallback.
- **Form of the result.** The controller runs the operation on `meta` tensors, which have a shape but no data. So it knows the shape of the result and does not wait for the worker. The request has the expected shape and number type of each result, and the worker checks them. PyTorch 2.8 gives a wrong shape for `norm` over a dimension with one element, so the controller corrects it.
- **Destinations.** `sum(x, out=y)` and `x.mul_(y)` run as the variant that returns a new tensor. The result then goes to the destination. With several destinations, the worker first writes new tensors, and copies follow. So a destination that cannot be used changes nothing.
- **Python numbers.** PyTorch gives the 2 of `torch.fmod(x, 2)` as a number, although the argument is a tensor. The controller makes a tensor from it, with a number type that does not change the type of the result.
- **Default number type.** `torch.erf` of integers gives the default number type of the program. A worker does not know a changed default, so the CPU fallback then runs the operation.
- **Mac.** A Mac GPU has no `float64`. Its worker keeps such a result in host memory.

### Where the operation runs

| Operation | Tensors on one worker | Rows split over the workers |
|---|---|---|
| Row `i` of the result needs only row `i` of the input, such as `max_pool2d` | this worker | each worker computes its own rows |
| All others, such as `cumprod` | this worker | CPU fallback, as before |

If the GPU of the worker has no code for an operation, the worker uses its own CPU. This happens on a Mac. It costs no transfer over the network.

## 3. Complex numbers

The number types `complex64` and `complex128` now exist in the backend, on the wire, and in the worker.

**Views with another number type.** `torch.view_as_complex(x)` and `torch.view_as_real(z)` share the data of their input. The controller sends the number type with the view, and the worker reads the same bytes with this type. *Example:* a shard with 8 values of `float32` and a view with the type `complex64` gives 4 complex values. The same works for `x.view(torch.int32)`.

**Lazy marks.** `z.conj()` does not compute. PyTorch sets a mark on the tensor and resolves it later with a copy. The backend must handle this copy itself. Without this, PyTorch asks for the copy again and again and never ends. `_copy_with_values` in `densor/runtime/dispatch.py` handles the marks of the source and of the destination. The same is true for the lazy minus sign of `z.conj().imag`. `unfold` makes a view, so it runs before this step and keeps the marks. `print()` reads the stored values and applies the marks to them.

**Replay.** A replayed command must read a view with another number type in the same way as the normal handler. So the compiled kernel uses the function of the normal handler for such a view, and an allocation stays a separate command when the output view has another number type than the shard.

**Operations.** The older commands expect real numbers. So an operation with a complex tensor goes to `ATEN`, which has a second list for it (`COMPLEX_ATEN_OPS`). Copies, `cat`, and the selection of rows work with any number type and keep their commands.

## 4. Memory functions of `torch.accelerator`

PyTorch has one current accelerator, and an import of densor makes densor this accelerator. PyTorch 2.9 and later ask its allocator to free or to count memory. *Example:* `transformers` calls `torch.accelerator.empty_cache()` for some checkpoints. The allocator of densor did not have this interface, so the call failed, even in a program that used only CUDA.

The allocator now has it. `empty_cache()` frees the cache of all workers, and `memory_allocated()` counts the shards of all workers. If the program has no densor tensor yet, the functions do nothing and do not connect to a worker. The workers do not count a peak, so the peak functions return the current value.

A device with only a number, such as `torch.device(0)`, also means densor after the import. Use `"cuda:0"` for CUDA.

## 5. Errors

- The worker checks the name, the shard IDs, and the number of results. An error reaches the controller at the next sync, as for the other commands.
- If the GPU is out of memory, the worker moves shards to the host memory and tries again.
- An operation that would write into a conjugated view raises `NotImplementedError`. It does not give a wrong value.

## 6. Compatibility

An old worker does not know the command `ATEN` and answers with an error. Use the same version of densor on all machines. The older commands do not change.

## 7. Limits

- Complex tensors with rows on several workers use the CPU fallback. The result is right but slow. The layers of a pinned model stay whole on one worker, so this does not concern them.
- An MPS device has no `complex128`.
- Random numbers and operations with a result of unknown size, such as `nonzero`, are not in the list.

## 8. Verification

- `tests/test_aten_ops.py` compares each listed kind of operation with the CPU, on one and on two workers, and checks that a name outside the list is refused.
- `tests/test_complex_numbers.py` compares 21 cases with the CPU. With one worker, they run in the strict mode, so no fallback is possible.
- `tests/test_accelerator_memory.py` calls the memory functions. It needs PyTorch 2.9 or later.
