# Several Programs on One Worker

- **Related:** [step trace replay](0009-step-trace-replay.md)

## 1. Problem

A worker keeps its data in shards. The controller chooses the ID of each shard, and the worker stores all shards by this ID only. Each controller started to count at 1. So two programs on the same worker used the same IDs, and one program overwrote the data of the other.

*Example:* program A puts a tensor of ones on the worker, and program B puts a tensor of twos there. Both use ID 1. Program A then reads twos, without an error.

The session lease did not help. It knows the owner of each shard, but it uses this only to free the shards of a dead program.

## 2. Solution

Each controller starts to count at a random number from 1 to 2^52. After that it counts up by one, as before.

- Step trace replay needs IDs that grow by a fixed amount in each step. This stays true.
- The dashboard reads the IDs as numbers of JavaScript. These are exact up to 2^53, so the start is below 2^52.
- The wire format does not change. Old workers work with new controllers.

## 3. How safe this is

Two controllers that each make N shards at the same time have a common ID with a probability of about 2N / 2^52. *Example:* with one billion shards for each controller, this is less than one in a million. A worker frees the shards of a program when it ends, so only running programs count.

A counter in the worker would be exact. But then each new tensor needs an answer from the worker, and densor sends most commands without a wait.

## 4. Limits

- Two programs share the memory and the time of the GPU. Densor does not divide them fairly.
- An old controller still starts at 1. Two old controllers on one worker still overwrite each other.

## 5. Verification

`tests/test_session_lease.py` starts a second program on the same worker. Both programs must read their own values. Before the change, the first program read the values of the second one.
