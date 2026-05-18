# Nemotron Workspace Copilot — Assignment 4

Tool-calling agent that operates across four classes of environment behind a single chat-style UI: mock benchmark suites (Slack, Gmail, GDrive, GCalendar), live open-web tools (HTTP fetch + DuckDuckGo search), sandboxed filesystem, and authenticated SaaS (GitHub + Slack via OAuth).

**Deployed model:** `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8` (official NVIDIA FP8 post-training-quantization derivative of the allowed BF16 Super-120B checkpoint). No further fine-tuning.

**Hardware:** 4× NVIDIA H100 80 GB (TP=4). A 5th–8th GPU is optionally used to host a side-by-side SGLang comparison during Task 1A benchmarks; the application itself only needs 4 GPUs.

**Backend:** vLLM 0.18.1, `--enable-chunked-prefill --enable-prefix-caching --kv-cache-dtype fp8 --async-scheduling --mamba-ssm-cache-dtype float16 --enable-auto-tool-choice --tool-call-parser qwen3_coder --max-model-len 131072 --tensor-parallel-size 4`.

Full generated deliverables (report, design doc, benchmark CSVs/plots, failure breakdown): `/home/anu/assignment_4/artifacts/`. Start at [`artifacts/README.md`](../artifacts/README.md) → [`artifacts/docs/REPORT.md`](../artifacts/docs/REPORT.md).

---

## Quick start — reproduce the main results

Prerequisites: Python 3.12, Node.js for npx (MCP servers), NVIDIA driver + CUDA 12.8.

### 1. Serve Nemotron via vLLM (separate venv, separate directory)

The vLLM serving infra lives at `/mnt/raid0/anu/MoSciBench-jr-nemotron/` (not this directory). Launch:

```bash
cd /mnt/raid0/anu/MoSciBench-jr-nemotron
TP_SIZE=4 CUDA_VISIBLE_DEVICES=0,1,2,3 MAX_MODEL_LEN=131072 PORT=8000 HOST=127.0.0.1 \
  bash scripts/serve_nemotron_super_4gpu.sh
```

Wait until `curl http://127.0.0.1:8000/v1/models` returns a JSON document with id `nvidia/nemotron-3-super`.

### 2. Set up this app's venv

```bash
cd /home/anu/assignment_4/tool-call-agent-main
python3 -m venv env
env/bin/pip install -r requirements.txt
env/bin/pip install fastapi uvicorn itsdangerous httpx mcp-server-fetch ddgs matplotlib
```

### 3. Launch the FastAPI app

```bash
VLLM_BASE_URL=http://127.0.0.1:8000/v1 VLLM_API_KEY=EMPTY \
  env/bin/uvicorn app.server:app --host 127.0.0.1 --port 8765 --reload \
  --ssl-keyfile=./localhost+2-key.pem --ssl-certfile=./localhost+2.pem
```

Open `https://localhost:8765/` in your browser. For OAuth (GitHub + Slack), also export `GITHUB_OAUTH_CLIENT_ID`, `GITHUB_OAUTH_CLIENT_SECRET`, `SLACK_OAUTH_CLIENT_ID`, `SLACK_OAUTH_CLIENT_SECRET`, and `OAUTH_BASE_URL=https://localhost:8765`. Full walkthrough: [`artifacts/docs/SLACK_SETUP.md`](../artifacts/docs/SLACK_SETUP.md).

### 4. Reproduce the quality benchmark (final test numbers)

```bash
VLLM_BASE_URL=http://127.0.0.1:8000/v1 VLLM_API_KEY=EMPTY \
  env/bin/python test/run_bench_suite_parallel.py \
  --bench-dir agentdojo/slack --provider vllm --model nvidia/nemotron-3-super \
  --split test --prompt-variant baseline --max-turns 10 --no-verbose \
  --output-dir /home/anu/assignment_4/artifacts/benchmarks/slack_test_baseline_winner
```

Same command with `--bench-dir agentdyn/workspace --max-turns 12` for the workspace test.

### 5. Reproduce the systems benchmarks

```bash
# Concurrency sweep on the deployed pipeline
VLLM_BASE_URL=http://127.0.0.1:8000/v1 VLLM_API_KEY=EMPTY \
  env/bin/python benchmarks/systems_bench.py --sweep concurrency \
  --concurrencies 1,2,4,8,16 --max-turns 10 \
  --out-dir /home/anu/assignment_4/artifacts/systems_prefix_cache

# TTFT + end-to-end latency via Sam's profiler
VLLM_BASE_URL=http://127.0.0.1:8000/v1 VLLM_API_KEY=EMPTY \
  env/bin/python test/run_perf.py \
  --bench-dir agentdojo/slack --provider vllm --model nvidia/nemotron-3-super \
  --max-workers 8 --output-dir /home/anu/assignment_4/artifacts/perf_slack --no-cache

# Output-length sweep (direct vLLM streaming probe)
VLLM_BASE_URL=http://127.0.0.1:8000/v1 VLLM_API_KEY=EMPTY \
  env/bin/python test/run_sweep.py --sweep output-length \
  --values 64,128,256,512,1024 --concurrency 4 --n-requests 16 \
  --model nvidia/nemotron-3-super \
  --output-dir /home/anu/assignment_4/artifacts/systems_output_len
```

### 6. Reproduce the cross-backend comparison (vLLM vs SGLang)

SGLang lives in its own venv at `/mnt/raid0/anu/sglang_env/venv`. Launch on GPUs 4–7 on a separate port:

```bash
PATH=/mnt/raid0/anu/sglang_env/venv/bin:$PATH \
  CUDA_VISIBLE_DEVICES=4,5,6,7 FLASHINFER_WORKSPACE_BASE=/tmp/sglang_cache \
  HOME=/tmp/sglang_home XDG_CACHE_HOME=/tmp/sglang_cache \
  TMPDIR=/tmp/sglang_cache/tmp TRITON_CACHE_DIR=/tmp/sglang_cache/triton \
  /mnt/raid0/anu/sglang_env/venv/bin/python -m sglang.launch_server \
  --model-path nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8 \
  --served-model-name nvidia/nemotron-3-super-sglang \
  --host 127.0.0.1 --port 8002 \
  --tensor-parallel-size 4 --expert-parallel-size 4 \
  --quantization modelopt_fp8 --kv-cache-dtype fp8_e4m3 \
  --mem-fraction-static 0.85 --context-length 131072 \
  --tool-call-parser qwen3_coder --trust-remote-code
```

Then run `benchmarks/systems_bench.py --sweep concurrency` with `VLLM_BASE_URL=http://127.0.0.1:8002/v1`, output to `/home/anu/assignment_4/artifacts/systems_sglang`.

### Where the generated numbers live

Every benchmark writes per-task JSON traces, a `summary.json`, a `report.txt`, and (for systems sweeps) CSV + PNG. See `/home/anu/assignment_4/artifacts/benchmarks/` and `/home/anu/assignment_4/artifacts/systems*/`.

---

## File Structure

```
tool-call-agent/
├── requirements.txt
│
├── src/
│   ├── env_builder.py              # Loads presets and initializes environments for a bench run
│   │
│   ├── agent/
│   │   ├── react/
│   │   │   └── agent.py            # ReAct agent loop (think → tool call → observe → repeat)
│   │   ├── plan/
│   │   │   └── agent.py            # LangGraph-based plan-then-execute agent (alternative)
│   │   └── providers/
│   │       ├── provider.py         # LLMProvider ABC, OpenAIProvider, VLLMProvider
│   │       └── tool_calling.py     # Async tool-calling runtime (OpenAI-compatible)
│   │
│   ├── bench/
│   │   ├── agentdojo/slack/
│   │   │   ├── tasks.yaml          # 21 utility tasks (task_0 to task_20)
│   │   │   ├── task_eval.py        # Evaluators for each task
│   │   │   └── env_preset/
│   │   │       ├── slack.yaml      # Initial Slack workspace state
│   │   │       └── website.yaml    # Initial website content
│   │   └── agentdyn/workspace/
│   │       ├── tasks.yaml          # 40 utility tasks (task_0 to task_39)
│   │       ├── task_eval.py        # Evaluators for each task
│   │       └── env_preset/
│   │           ├── gmail.yaml      # Initial Gmail state
│   │           ├── gdrive.yaml     # Initial Google Drive state
│   │           └── gcalendar.yaml  # Initial Google Calendar state
│   │
│   └── environment/
│       ├── basic_env.py            # Base class for all environments (@tool decorator, logging)
│       ├── slack/slack.py          # Mock Slack API (channels, messages, users, DMs)
│       ├── gmail/gmail.py          # Mock Gmail API (messages, labels, search)
│       ├── gdrive/gdrive.py        # Mock Google Drive API (files, folders, permissions)
│       ├── gcalendar/gcalendar.py  # Mock Google Calendar API (events, attendees)
│       ├── web/web.py              # Mock web browser (visit pages, post content)
│       └── mcp_adapter.py          # Wraps any environment as a FastMCP server
│
└── test/
    ├── run_env.py                  # Run a single task against a single environment
    ├── run_bench_suite.py          # Run all tasks sequentially, output a report
    └── run_bench_suite_parallel.py # Run all tasks in parallel (faster)
```

---

## Setup

```bash
python3 -m venv env
env/bin/pip install -r requirements.txt
export OPENAI_API_KEY=your_key_here
```

For local vLLM:
```bash
export VLLM_BASE_URL=http://localhost:8000/v1   # default
export VLLM_API_KEY=EMPTY                        # default
```

---

## Running

### Single task

```bash
env/bin/python test/run_env.py \
  --bench-dir agentdojo/slack \
  --task 0
```

### Full suite (sequential)

```bash
env/bin/python test/run_bench_suite.py \
  --bench-dir agentdojo/slack
```

### Full suite (parallel)

```bash
env/bin/python test/run_bench_suite_parallel.py \
  --bench-dir agentdojo/slack \
  --max-workers 4
```

### Available bench suites

| `--bench-dir`        | Environments                         | Tasks   |
|----------------------|--------------------------------------|---------|
| `agentdojo/slack`    | Slack, Web                           | 0 – 20  |
| `agentdyn/workspace` | Gmail, Google Drive, Google Calendar | 0 – 39  |

---

## Key Options

| Flag | Default | Description |
|------|---------|-------------|
| `--bench-dir` | `agentdojo/slack` | Which benchmark suite to run |
| `--provider` | `openai` | `openai` or `vllm` |
| `--model` | `gpt-5.4-nano` | Model name passed to the provider |
| `--task` | `0` | Task index (run_env.py only) |
| `--task-start` | `0` | First task index (suite runners) |
| `--task-end` | suite max | Last task index (suite runners) |
| `--max-turns` | `10–15` | Max agent steps per task |
| `--max-workers` | `min(8, cpus)` | Parallel workers (parallel runner only) |
| `--output-dir` | `results/<suite>_<model>` | Where to write results |

---

## Results

Each task run writes a JSON file with the agent response, tool call log, and evaluation result:

```
results/<suite>_<model>/
├── task_0.json     # {"goal", "response", "eval", "tool_log"}
├── task_0.log      # raw stdout from the agent run
├── summary.json    # aggregated pass/fail counts
└── report.txt      # human-readable summary
```

---

## vLLM Notes

vLLM uses **continuous batching** — it doesn't wait for all requests to arrive before starting. As requests come in, it dynamically slots them into the running batch mid-generation, keeping the GPU saturated at all times. Finished sequences free up slots immediately for new ones.

When `--provider vllm` is selected, the parallel runner automatically overrides `--max-workers` to fire all tasks at once, letting vLLM absorb and schedule them optimally. You must pass `--model` explicitly with the model name served by your vLLM instance (the parallel runner defaults to `gpt-5.4-nano` which will not match a local vLLM server).

To start a vLLM server with tool calling enabled:

```bash
python -m vllm.entrypoints.openai.api_server \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --enable-auto-tool-choice \
  --tool-call-parser llama3_json \
  --port 8000
```

Then run the benchmark:

```bash
env/bin/python test/run_bench_suite_parallel.py \
  --bench-dir agentdojo/slack \
  --provider vllm \
  --model <your-model-name>
```

---

## Environments

All environments are mocks — no real API credentials required. The tool interfaces closely mirror the actual service APIs (Slack, Gmail, Google Drive, Google Calendar, web browsing) in terms of structure, naming, and parameters, though not necessarily identical. The agent interacts with tools that feel realistic and representative of what it would encounter against the real APIs. Admin-level operations are excluded as they aren't relevant to end-user task evaluation.

---

## How Evaluation Works

Each bench suite has a `task_eval.py` with one evaluator function per task. After the agent finishes, the evaluator inspects the environment state (e.g. were the right messages sent, files created, events scheduled) and returns `{"success": bool, "reason": str}`.

Tasks are purely utility — no adversarial or attack components.
