# How to repeat the measurements

Rules for every result in this repository:

- Report the median of at least three runs. Two runs of the same setup can differ by 20%.
- Use a different prompt in each run. A repeated prompt lets the n-gram drafter copy the earlier answer.
- Name the model, the context size and the kind of figure: one stream, drafted edits, or the sum of several streams.
- Record GPU memory, shared GPU memory, free RAM and page file growth with the speed.
- Close other applications. `nvidia-smi` must show about 0 MiB in use before a run.

Run each command from the repository root.

| Question | Command | Result file |
|---|---|---|
| Speed and recall with a full window | `python -m benchmarks.bench_filled_context --ctx 32768 --cpu-layers 26 --fill 30000` | `filled_context.json` |
| Speed for new text | `python -m benchmarks.bench_new_text_drafter --label test --warm --settle --model <gguf> --extra -ncmoe 26` | `new_text_drafter.json` |
| Speed for edits of a file | `python -m benchmarks.bench_resident_code_edit` | `resident_code_edit.json` |
| Coding agent tasks (needs a running engine) | `python -m benchmarks.bench_agent_tasks --label test --base-url http://127.0.0.1:8080/v1` | `agent_tasks.json` |
| First answer after a cold start | `python -m benchmarks.bench_cold_start` | `cold_start.json` |
| Share of agent output that repeats earlier text | `python -m benchmarks.copy_fraction` | `copy_fraction.json` |
| 1M window | `python -m benchmarks.bench_kv_tier_1m --label test` | `kv_tier_1m.json` |

Each script accepts `--help`. The scripts write to `benchmarks/results/`, and most add a row to the existing file.
