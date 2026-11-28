# Harbor Evaluation

Evaluate an agent harness on a [Harbor](https://github.com/laude-institute/harbor) benchmark through tokin. Each
sample runs in its own e2b sandbox with its own tokin session, saved beside the trial.

## Run

On a Linux x86_64 host, from the repository root.

**1. Install** tokin with its `harbor` extra:

```bash
pip install "tokin[harbor]"
```

**2. Serve** a model with sglang, and tokin in front of it:

```bash
python -m sglang.launch_server --model-path Qwen/Qwen3.6-35B-A3B --port 30000
tokin serve --model-path Qwen/Qwen3.6-35B-A3B --engine-url http://localhost:30000
```

**3. Evaluate**, with an e2b key:

```bash
export E2B_API_KEY=...
python examples/harbor_eval/run.py --benchmark terminal-bench-2.1 --agent pi --samples 4
```

| Option | Values |
|---|---|
| `--benchmark` | `terminal-bench-2.1`, `swebench-verified` |
| `--agent` | `mini-swe-agent`, `pi`, `opencode`, `codex`, `stirrup`, `hermes` |
| `--samples` | samples per task, pass@k up to it |

`--help` lists the rest. Running the same command again resumes.

Codex compacts its history at 90% of the context it is told, 262,144 tokens by default; against an engine serving
another, pass it: `--agent-kwargs '{"context_window": 65536}'`.

Stirrup uses `code_exec` and `finish`, with a 262,144-token context and 8,192 output tokens per turn. For a smaller
engine, pass both limits: `--agent-kwargs '{"context_window": 4096, "max_tokens": 512}'`.

[Hermes Agent](https://github.com/NousResearch/hermes-agent) uses `terminal,file` tools. Its context window defaults to
262,144 tokens and must be at least 64,000; match the engine with `--agent-kwargs '{"context_window": 65536}'`.
Harbor-supplied MCP servers, skill directories, and native config are refused.

## How it works

- **Sandbox:** each sandbox reaches tokin through a reverse tunnel (`sandbox.py`).
- **Harnesses:** each is installed from a prebuilt archive rather than in every sandbox (`agents/`). An archive
  changes how its harness is installed, not what it does, apart from the patches commented in its module.
  Stirrup has no CLI; its archive includes a runner configuring the native agent loop with a task-workspace shell tool.

## Output

```
harbor-eval/<benchmark>/<agent>/
├── results.jsonl                  one row per sample
├── metrics.json                   pass@k
└── trials/<task>__<k>__<session>/ Harbor's trial, with session.safetensors
```

## Results

Qwen3.6-35B-A3B:

| | `mini-swe-agent` | `opencode` | `pi` | `codex` |
|---|:---:|:---:|:---:|:---:|
| Terminal-Bench 2.1, pass@1 | 0.451 | 0.454 | 0.438 | 0.441 |
| Terminal-Bench 2.1, pass@4 | 0.616 | 0.655 | 0.625 | 0.663 |
| SWE-bench Verified, pass@1 | 0.689 | 0.666 | 0.690 | 0.658 |

Terminal-Bench 2.1 is 89 tasks × 4 samples and SWE-bench Verified 500 tasks × 1, both with:

```bash
--params '{"temperature": 1.0, "top_p": 1.0, "max_tokens": 65536}' --memory-scale 2
```

tokin (with TITO) does not move these scores: against the same gateway re-rendering each turn from text, Qwen3.6's
2,568 paired samples on Terminal-Bench 2.1 and SWE-bench Verified give tokin minus re-rendering +0.001 [−0.015, +0.017]. What it removes
is the gap to training: every token a trainer reads back is one the model sampled.
