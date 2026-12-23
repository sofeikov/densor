# Direct Calls of Pinned Models, and Real Checkpoints

- **Related:** [compute follows weights](compute-follows-weights.md), [automatic placement](0014-automatic-placement.md), [compatibility tests](checkpoint-compatibility.md)

## 1. Problem

The tests with real checkpoints for images, speech, and video found four errors that the small test models do not show.

1. **Slow direct calls.** Densor splits a new tensor over all workers, unless a rule says otherwise. `densor.generate` has such a rule, but `model(**inputs)` had none. *Example:* a video model on the RTX worker made its position tables on both machines, and each layer then moved a part of them over the network. One call took 8.7 s, and with the rule it takes 0.6 s.
2. **Lost output classes.** Between two devices, densor changed the output of a module into a plain `dict`. The decoder of T5 then failed with `KeyError: 0`.
3. **Missing layers.** Some checkpoints leave out a layer that the model does not use. Plain `transformers` gives this layer new values and a warning. Densor stopped with an error.
4. **Large blocks.** The planner found the layers only at the first two levels of a model. An encoder-decoder model was two large blocks, so the planner could not divide it well.

## 2. New tensors of a pinned model stay whole

A model is **pinned** if its `device_map` gives each module to one worker. *Example:* `{"": "densor:worker:0"}`.

For such a model, `apply_heterogeneous_dispatch` adds two hooks:

- Before the model runs, the rule starts: a new tensor goes as a whole to the worker of the first layers.
- When the layers of another worker start, the rule changes to this worker.
- After the model, the rule ends. It also ends after an error.

If a rule already exists, the hooks do not change it. So `densor.generate` keeps its choice. The rule belongs to one thread, and calls can be nested.

A model with layers on the CPU or on the disk does not get the rule.

## 3. Outputs keep their class

A dict of another class is copied, and only the moved tensors are replaced through the methods of the class. *Example:* `BaseModelOutput` keeps `output[0]` and `output.last_hidden_state`.

## 4. Layers that the checkpoint does not have

The loader creates the missing parameters on the CPU. `transformers` then gives them start values, as without densor. A warning has their names.

The loader refuses this if a tensor of the checkpoint matches no parameter but ends with the same two name parts. *Example:* the model needs `encoder.norm.weight` and the checkpoint has an unused `model.encoder.norm.weight`. Then the layer probably only has another name, and new values would give wrong results without an error.

## 5. Blocks at any depth

The items of a `ModuleList` are blocks at any depth. A `Sequential` counts as a list if one of its items has modules of its own. A module with a list and with tensors of its own gives one more block for these tensors. A block never becomes smaller blocks: a layer with a list of experts stays whole.

The rule reads only the module tree and knows no model family.

## 6. Delay after many failures

A client that cannot reach a worker waits longer after each attempt. After 1,025 attempts the number was too large for a float, the thread that sends commands stopped, and the program waited forever. The delay now stays at its maximum.

## 7. Verification

- `tests/test_real_checkpoint_shapes.py` covers the sections 3 to 6 without `transformers`.
- `tests/test_compute_follows_weights.py` covers the section 2, also with an error in the model and with a rule of the caller.
- The [compatibility tests](checkpoint-compatibility.md) run the real checkpoints.
