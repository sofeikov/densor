# Speculative Decoding With Trace Replay

- **Related:** [replay for `model.generate()`](replay-generate.md), [trace replay with counters](replay-counters.md), [shorter replayed steps](shorter-replay-steps.md)
- **Scope:** `densor.generate` guesses tokens and lets the model check several of them in one step.

## 1. Problem

A model that is split over two machines sends one message through all its workers for each new token. The 20.8 GB test model needs 67 ms for each token, on a Mac M1 Pro and an RTX 5070 Ti. A step with 5 tokens needs 89 ms, not 335 ms, because most of the time does not depend on the number of tokens.

**Speculative decoding** uses this. Something cheap guesses the next `K` tokens, and the model checks all of them in one step. *Example:* the text is `the cat sat on`, and the guesses are `the mat and`. The model gets `on the mat and` and gives its own next token for each position: `the`, `mat`, `.`, and one more. The first two guesses are right, and the third is wrong. The step gives three correct tokens: `the`, `mat`, and `.`.

The result has the same tokens as decoding without guesses. A bad guess costs time, but it never changes the result.

`densor.generate` ignored the two options of `transformers` for this, `prompt_lookup_num_tokens` and `assistant_model`.

## 2. Goals

- Both options work, with greedy decoding, sampling, logits processors, stopping criteria, streaming, and batches.
- The tokens are the tokens of a call without guesses, also with sampling and the same seed.
- No rule for one model family.
- Text without good guesses is not much slower than before.

## 3. API

```python
# Guesses come from the text itself. Good for code edits and for questions about a document.
densor.generate(model, ids, max_new_tokens=200, prompt_lookup_num_tokens=4)

# Guesses come from a small model with the same tokens. Good for all text.
densor.generate(model, ids, max_new_tokens=200, assistant_model=small, num_assistant_tokens=4)
```

`max_matching_ngram_size` works as in `transformers`, with the default 3. `num_assistant_tokens` has the default 4. The default of `transformers` is 20, which is too many for a fixed number of guesses. The number comes from the first of these places that has one: the call, the `generation_config` of the call, and the `generation_config` of the draft model.

## 4. One step

A step always has `K + 1` tokens: the last correct token and `K` guesses. So the commands are the same in each step, and one trace fits all steps. If there are fewer guesses, the last token fills the block, and the model rejects it.

The step has two counters: `length` is the number of correct tokens in the cache, and `physical` is the number of all tokens in it. The step function does this:

1. It cuts the wrong guesses of the step before: `cache.crop(length - physical)`. This is a view and copies nothing.
2. It runs the model for the block.
3. It returns the best token of each position, or the logits if the controller must choose.

The controller then goes through the positions. It chooses the token as in a call without guesses: logits processors, one random number for each token, stopping criteria, streamer. It goes on to the next position only if the chosen token is equal to the guess. So sampling uses the same random numbers as a call without guesses.

**Batch.** All rows have the same cache length. The loop goes on only if the guess is right in each row. *Example:* two rows with 3 and 1 right guesses both get 2 tokens. A row that ended gets padding tokens from the loop, so its guesses are padding tokens too. Without an end token, a stopping criterion can also end a row. Such a row goes on with its own tokens until the last row ends, as in `transformers`.

## 5. Blocks that start earlier

A block can start `r` tokens earlier and calculate `r` known tokens again. It then has `K - r` guesses. This solves two problems with the same trace:

- **The end of the call.** The block must not go beyond the last position of the call. Then the checks for sliding windows, rotary embeddings, and learned positions stay valid. *Example:* a call has `max_length = 100`, and 98 tokens are known. With `K = 4`, a block at token 97 would go to position 101, so the block starts at token 94. If the model has fewer positions than `max_length`, its last position is the limit. From there on, the call goes on with one token in each step. A chat turn can pass only its new tokens, and the older tokens are only in the cache. If a block would start before the new tokens, the call also goes on with one token in each step.
- **The recording.** The recorder needs steps with different counters. If the last two steps cut the same number of tokens, the next step starts one token earlier. The recorder also needs different blocks. If a text repeats one token, the step changes its last guess.

## 6. Sources of guesses

A source has the method `start(ids)`, which gives a reason if it cannot work, and a call that returns `K` guesses for each row. It gets all tokens each time.

### 6.1 Prompt lookup

The source keeps a table of each group of 1 to 3 tokens with its last position. It looks for the last 3 tokens of the text, then for the last 2, then for the last one, and copies the tokens that followed. *Example:* in `a b c d ... a b`, the guess is `c d`. If the match is near the end, the source continues with its own guesses, so a repeated pattern such as `x y x y` goes on.

The source reads only the new tokens in each step, so its time does not depend on the length of the text. It is about 0.01 ms, also for a text of 120,000 tokens.

### 6.2 A small model

The small model, or **draft model**, runs on one worker or on several. A simple loop would need one message for each guess. Instead, one trace has all `K` steps of the draft model: the worker uses the best token of one step as the input of the next one, and the controller gets `K` tokens in one message.

The first of the `K` steps has two tokens: the last two correct tokens. If all guesses were right, the cache of the draft model does not have the last guess, because the model never got it as an input. With two tokens, the block has the same shape in this case too.

The draft model has its own cache and its own trace. Two traces cannot be recorded at the same time, because the shard IDs of one recording must grow by a constant. So the source records its trace in `start`, before the first step of the large model. It runs the draft model a few tokens before the end of the prompt, with different counters.

The draft model does not have to be on densor. A model on the CPU or on a local GPU runs without a trace.

The token numbers of the two models must have the same meaning. densor does not check this. With another tokenizer, the guesses are wrong and the result is still right. A number that is too large for one of the models becomes its largest number.

The draft model needs only the scores of the last token of the prompt, so a long prompt does not need the memory for all scores. If the draft model fails, for example because its worker has too little memory, the call gives a warning and goes on without guesses.

## 7. When the guesses are bad

A step with guesses is slower than a step with one token. *Example:* 89 ms and 67 ms for `K = 4`. If the model accepts almost nothing, the call gets slower.

The loop counts the accepted guesses of the last 32 steps. It stops guessing if they are fewer than one tenth of all guesses and also fewer than 0.3 for each step. The second limit is for a large `K`: a step with `K = 8` costs only 1.5 times a step with one token, so few right guesses are enough. The loop then gives the cache back to Python, cuts it to the correct tokens, and goes on as a call without guesses. This costs one recorded step.

Prompt lookup costs almost nothing, so a stopped call keeps testing it. The controller makes the guesses, does not send them, and compares them with the next tokens. If the last 8 tests had 8 right guesses or more, and more than 32 tokens are left, the call guesses again. *Example:* a model first writes an explanation and then repeats a file with one change. The call uses guesses only for the file.

The call also runs without guesses, with a warning that has the reason, in these cases:

- The batch has padding.
- The cache has layers with a state that cannot go back, for example Mamba.
- The modules of the model keep a state that is not in the cache, or the model does not use the cache.
- The prompt is at most `K` tokens longer than the border of a `longrope` embedding. A block that starts earlier would be on the other side of the border.
- A sliding window of the draft model becomes full during the call, or the draft model has too few positions.
- Replay does not support the steps of the draft model, or the draft model raises an error.

The call decides before its `generation_config`, so `prompt_lookup_num_tokens=0` or `None` in the call switches off the guesses that a configuration asks for. A call with fewer than `K + 2` tokens in total runs without guesses and without a warning. If a guard fails, the call runs its tokens again, as before, and goes on without guesses.

## 8. The cache after the call

`return_dict_in_generate=True` and a cache of the caller need a correct cache at the end: all tokens except the last one. The loop copies the newest tensors from the workers and cuts the wrong guesses. A layer with a sliding window gets its normal size again.

`StepReplay.latest` had a constant growth for each step. It now gets the number of values that all replayed steps added together.

## 9. Compatibility

- A call without the two options sends the same commands as before.
- The messages between the controller and the workers do not change.
- A call with the options gave a warning before. Now it uses them.

## 10. Limits

- **16-bit numbers.** A block of `K + 1` tokens can round differently from single tokens. If two tokens have almost the same score, the choice can change. This also happens in `transformers`.
- **Sampling needs more data.** The controller chooses the tokens, so each step sends the logits of `K + 1` positions. If the last layer is on another machine, this can cost more than the guesses give.
- **A module that changes its own state in place** and does not use the cache gives wrong results with guesses, because the state cannot go back. densor finds only modules that replace their tensors.
- **The number of guesses is fixed** during a call.
- The draft model waits while the large model runs, and the large model waits for the draft model.

## 11. Verification

### 11.1 Speed of a model that does not fit on one device

The model has 20.8 GB in `bfloat16`: `Qwen2.5-7B` with 12 more layers that do not change the result. So it has the size of a larger model and real text. 12 layers run on a Mac M1 Pro and 28 on an RTX 5070 Ti with 16 GB. The draft model is `Qwen2.5-0.5B` on the RTX. Each number is the time for one token in ms after the first token, for 256 new tokens and the second call.

| Text | Prompt | No guesses | Lookup, `K = 4` | Lookup, `K = 8` | Draft, `K = 4` | Draft, `K = 6` |
|---|---|---|---|---|---|---|
| Code edit | 1,298 | 77.0 | 25.1 | 16.9 | 33.6 | 31.8 |
| Summary of a document | 1,709 | 77.1 | 55.3 | 46.0 | 49.7 | 51.9 |
| Prose | 13 | 71.9 | 38.3 | 22.4 | 34.2 | 31.6 |
| New code | 28 | 72.0 | 51.8 | 55.7 | 30.8 | 28.7 |
| Explanation, then code | 623 | 75.2 | 59.4 | | 43.4 | |

The whole call for the code edit takes 23.4 s without guesses, 10.1 s with lookup and `K = 4`, and 7.9 s with `K = 8`. The first 3.7 s of each are the prompt.

With sampling (temperature 0.7, `top_p` 0.9, 128 new tokens):

| Text | No guesses | Lookup, `K = 4` | Draft, `K = 4` |
|---|---|---|---|
| Code edit | 82.1 | 31.9 | 45.3 |
| Prose | 78.9 | 85.0 | 67.0 |

Lookup finds almost nothing in sampled prose, so this call is 8% slower.

- A draft model in the same step position costs 40 ms for `K = 4` on the RTX. On the Mac it is slower.
- A call with a draft model records its first steps in about 1.4 s. A call with lookup needs 0.4 s for this.
- Prose repeats itself in greedy decoding, so lookup looks better there than in normal use.

### 11.2 Same tokens

- The tables have 22 runs with guesses. In 14 of them, all tokens are equal to the run without guesses. In the 8 others, the text goes on in another way after one token: 4 for the document, 1 for prose, 1 for the explanation, and 2 for sampled prose. In the greedy runs, the scores of the two best tokens at this place are equal or differ by one step between `bfloat16` numbers. This is the limit of section 10: one pass over the same text also differs from single tokens by up to 0.56 in some scores.
- Small models in `float32` on CPU workers have no such ties. A randomized test made about 1,800 calls and compared them, with and without guesses, with plain `transformers`: nine model types, prompt lookup, draft models, a source with wrong guesses, sampling, processors, end tokens, criteria, chat turns, and full sliding windows. Tokens, scores, logits, and caches are equal in all cases.
- 106 model families with small random weights: 103 run in plain `transformers`, and 101 of them give equal tokens, with and without guesses. The two others use complex numbers, which densor does not have. 74 families replay their steps with guesses. 16 have a state that cannot go back and run without guesses.
