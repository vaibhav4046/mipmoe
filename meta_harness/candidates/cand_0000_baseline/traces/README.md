# Raw traces

`run_eval.py` writes one `task_<id>.jsonl` file here per search task. Each line
is a full raw record: every request payload, the raw backend response, timing
and token usage, plus a final grading line. Traces are never summaries.
