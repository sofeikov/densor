# Hand Over Between Workers Without Waiting

## 1. Problem

A model on two workers has a hand-over: the hidden state of the last layer on worker A goes to worker B. If there is no direct link between the workers, the controller relays it. The controller also relays it while `StepReplay` records.

Before this change, the relay stopped Python:

1. Wait for all queued operations of all workers.
2. Read the tensor from worker A.
3. Upload it to worker B, and then queue the operations of the next layers.

Worker A is a slow Mac with 10 layers of a 20.8 GB model, and worker B is an RTX with 30 layers. For a prompt of 1,000 tokens, Python waited 1.9 s in step 1. Then it needed 0.35 s to queue about 3,800 operations for worker B. The RTX executes them faster than Python makes them, so it waited for Python.

## 2. Goals

- Python queues the operations of the next stage while worker A still calculates.
- The order of the operations on each worker does not change, and neither do the results.
- Errors are not lost.
- No change to the wire format or the workers.

## 3. Design

### 3.1 Pending payload

A `PendingPayload` is a payload that has a known size and gets its bytes later. `ClusterClient.relay` queues two commands:

1. a `GET` on worker A, which puts its response into the pending payload,
2. a `PUT` on worker B with the pending payload.

It returns at once. The writer thread of worker B waits when it reaches the `PUT`. Commands behind the `PUT` stay in the queue of the controller. *Example:* the Mac calculates layer 4 when Python queues the operations of layer 39 for the RTX. The RTX gets the hidden state and all these operations as soon as the Mac is ready.

`_copy_to_worker` uses the relay for a source tensor with one shard, if asynchronous dispatch is on and one of these conditions is true:

- The two workers have no direct link, or the link is paused after a failure.
- The controller runs on the same machine as one of the two workers. The relay then crosses the network once, as a direct transfer does, and Python does not wait. *Example:* the controller and the RTX worker are on one machine, and the Mac is the other worker. An SSH port forward also looks like a local worker. If `p2p_host` or `p2p_port` shows that the worker is on another machine, the direct link is used.

In all other cases, the direct link is used as before. A view is packed on its own worker first, as before.

### 3.2 No deadlock

A writer thread can wait only for a `GET` that was queued before its `PUT`. Each worker sends its commands in the order of the queue. So a wait always points to an earlier command, and a circle of waits cannot exist. *Example:* a relay from A to B and a relay from B to A can be queued at the same time. The first `GET` of the two is behind neither of the two `PUT` commands.

### 3.3 Recording

`StepReplay` needs the bytes of each response and of each payload. A recorded command can hold a pending payload. When the step function returns, the recorder waits for these payloads. The step function reads its result from a worker, so they are already there in practice.

## 4. Errors

- If worker A cannot answer the `GET`, the pending payload gets the error, and the `PUT` fails. Only the client of worker B stores the error, so it is raised once, at the next synchronization point.
- A connection error of worker A becomes a `RelaySourceError` on worker B. It is still a `ConnectionError` for the caller, but it does not mark worker B as unreachable. *Example:* the Mac goes to sleep during a relay. `cluster_info()` shows only the Mac as degraded.
- The failed `PUT` ends after all earlier commands of worker B, so `densor.synchronize()` does not return too early.
- The `GET` only reads. If the connection to worker A was idle and is lost, the client connects again and sends it a second time, as for a synchronous read.
- The connection to worker B can be renewed during the wait. The writer thread therefore looks up the socket after the wait.
- If a step function handles the error of its own relay, `StepReplay` returns the result and does not use this step for a trace.
- Operations behind the failed `PUT` find no shard, so they fail too. No operation uses old data, because the target tensor is new.
- If the client closes, the writer thread stops waiting.
- The size of a pending payload counts for the limit of queued bytes on both the read and the upload.

## 5. Options that were not used

- **Start the operations of worker B on the controller side later.** This is the old behaviour.
- **Let worker B ask worker A.** This is the direct link (P2P). It needs a route between the workers, which does not always exist.
- **A second thread in Python that runs the next layers.** The operations of a model must run in order.

## 6. Limits

- With `DENSOR_ASYNC=0`, the relay waits as before.
- A tensor that is split over several workers uses the old way.
- The controller holds up to `DENSOR_ASYNC_MAX_INFLIGHT` commands (4,096) for a worker. If Python reaches this limit, it waits.

## 7. Verification

1. A relay returns before the source worker is ready, and the commands behind it wait. The values are right for whole tensors, views, and several types.
2. Relays in both directions from two threads end.
3. An error of the source worker reaches the caller once, and the next relay works. A lost source does not degrade the target. A lost idle connection of either worker does not stop the relay.
4. A recorded step with a relay starts a replay with the right values.
5. Times for the prompt of a model that does not fit on one device.

## 8. Results

A 20.8 GB model, which does not fit on one device, has 10 layers on a Mac M1 Pro and 30 layers on an RTX 5070 Ti. The controller runs on the machine of the RTX. The link has 35-50 MB/s. "Lookup" is the change that keeps the rows of a table on its worker ([compute follows the weights](compute-follows-weights.md), section 4.4). The values are later calls on two idle machines, and the tokens are equal.

| | Before | With lookup | With lookup and relay |
|---|---|---|---|
| Prompt of 1,000 tokens, model call only | 2.66-2.69 s | 2.32-2.37 s | 2.27-2.30 s |
| Python is free again after | 2.65-2.67 s | 2.32-2.35 s | 0.31-0.36 s |
| Call with 1,000 + 64 tokens | 8.63-8.69 s | - | 7.91-8.20 s |

The relay itself saves only 0.05-0.1 s here, because the RTX needs almost as long as Python for its layers. The time per token does not change, because replay already runs the steps on the workers.
