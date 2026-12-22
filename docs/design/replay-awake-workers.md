# Awake workers during step trace replay

- **Related:** [step trace replay](0009-step-trace-replay.md), [replay for `model.generate()`](replay-generate.md)

## 1. Problem

In a split model, each worker waits while the other workers compute. The Linux power manager lowers the clock of an idle CPU core. After a wait, the worker thread runs slowly until the clock rises again. A replay segment is short, so it ends before that.

*Example:* 16 layers of a small model take 6 ms when the RTX machine works alone. In a split with a Mac, the same 16 layers take 20 ms.

A test without densor shows the cause. It runs on an i5-14600KF with an RTX 5070 Ti, and it waits 100 ms before each measurement:

| Work after the wait | Thread sleeps, ms | Thread polls, ms |
|---|---|---|
| Fixed Python loop | 2.05 | 0.41 |
| Launch of 600 small GPU kernels | 5.98 | 1.92 |
| Four matrix products, time on the GPU | 0.76 | 0.75 |

The GPU is not slower. The CPU launches the work more slowly.

## 2. Design

After a worker sends the response of a `REPLAY_RUN`, the same thread polls the socket for the next message. It does not sleep, so its core keeps the clock. After 250 ms without a message, the thread waits in the normal way.

- Only `REPLAY_RUN` starts polling. All other commands wait as before.
- `DENSOR_REPLAY_POLL_MS` changes the time on a worker. `0` turns polling off.
- `poll()` releases the Python lock in each call, so heartbeats and telemetry continue to run.
- A closed connection makes the socket readable, so polling ends at once.

The cost is one busy CPU core on each worker while tokens are generated, and for 250 ms after the last token.

`REPLAY_RUN` also returns `run_ms`, the time of the segment on the worker. `StepReplay.segment_ms` holds these times for the last step. *Example:* `[(0, 18.8), (1, 71.3)]` means that worker 0 needed 18.8 ms and worker 1 needed 71.3 ms. The rest of the step is messages and controller time.

## 3. Alternatives

- **Set the CPU governor to `performance`.** This needs root rights and changes the whole machine.
- **Keep the GPU busy with copies between the segments.** Only continuous copies helped, because they also kept the CPU awake. The GPU used 119 W and not 60 W.

## 4. Verification

1. A worker polls only after `REPLAY_RUN`, and `DENSOR_REPLAY_POLL_MS=0` turns it off.
2. Polling ends when data arrives, when the connection closes, and after the time limit.
3. Time per token on the RTX 5070 Ti and the Mac M1 Pro, with a model that does not fit on one device.

## 5. Results

Medians in ms per token, `bfloat16`, replay, one sequence. The weights are random, because the time does not depend on their values: with the real weights, the 40-layer model takes 125 ms without polling.

| Model | RTX layers | Mac layers | Without polling | With polling |
|---|---|---|---|---|
| Qwen2.5-0.5B, 24 layers | 16 | 8 and head | 51 | 29 |
| Qwen2.5-7B with 40 layers, 20.8 GB, does not fit on one device | 26 | 14 and head | 120-125 | 97 |

Both workers gain. In the 40-layer model, the RTX segment goes from 24-30 ms to 19 ms, and the Mac segment from 86-87 ms to 71 ms.
