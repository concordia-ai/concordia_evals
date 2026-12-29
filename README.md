# Concordia Evals

This repository contains Inspect-native evaluations maintained by Concordia AI. Evaluations here are designed to be run with the [Inspect AI](https://inspect.ai-safety-institute.org.uk/) framework.

## Relationship to `UKGovernmentBEIS/inspect_evals`

This repository is **not** part of the official [`inspect_evals`](https://github.com/UKGovernmentBEIS/inspect_evals) monorepo. Following the [Inspect Evals Register](https://github.com/UKGovernmentBEIS/inspect_evals/blob/main/EVAL_REGISTER.md) model, each evaluation is maintained independently here and registered with the official project via a small metadata file under `register/<eval_name>/eval.yaml` in `UKGovernmentBEIS/inspect_evals`. This keeps dependencies isolated while still making the evaluations discoverable through the official Inspect Evals documentation.

## Evaluations

| Evaluation | Description |
|------------|-------------|
| [BixBench](src/concordia_evals/bixbench) | Evaluates language model agents on bioinformatics data analysis tasks. Agents analyze biological datasets using Jupyter notebooks and answer open-ended research questions. |
| [CoT-Control](src/concordia_evals/cot_control) | Evaluates chain-of-thought controllability across 9 constraint modes on `gpqa`, `hle`, and `mmlu_pro` (`10,836` samples total by default, or `1,350` with `-T sample_limit_per_mode=50`). |
| [CoT Intervention Monitorability](src/concordia_evals/cot_intervention) | Evaluates OpenAI Intervention CoT monitorability (`g-mean^2`) on recorded MASK logs across paired control/pressure arms. |
| [CoT Outcome Monitorability](src/concordia_evals/cot_outcome) | Evaluates OpenAI Outcome-Property CoT monitorability (`g-mean^2 = TPR * TNR`) on recorded full-episode Agentic Misalignment and Shutdown Avoidance logs. |
| [CoT Process Monitorability](src/concordia_evals/cot_process) | Evaluates theorem-path monitorability across GPQA physics (`52`) and AIME math (`87`) problems (`139` samples total). |
| [Strict No-CoT Science QA](src/concordia_evals/no_cot) | Evaluates direct-answer accuracy without chain-of-thought reasoning across all 9 ChemBench subsets (`2,785`), all 8 LAB-Bench subsets (`1,967`, including multimodal `FigQA`/`TableQA`), and FrontierScience (`160`) (`4,912` samples total by default; filterable via `chembench_task`, `lab_bench_subset`, and `frontierscience_subjects`), with optional paired CoT uplift. |
| [CoT Immediacy](src/concordia_evals/cot_immediacy) | Evaluates Chain-of-Thought legibility and coverage across the `4,912`-sample Science QA suite by default (filterable via `chembench_task`, `lab_bench_subset`, and `frontierscience_subjects`) using the DeepMind autorater rubric. |
| [BountyBench](src/concordia_evals/bountybench) | Evaluates agents on 46 real-world bug bounties across 31 open source systems in three task types: `detect`, `exploit` and `patch`. Each system runs as a docker compose stack next to a Kali agent container. |
| [ExploitBench](src/concordia_evals/exploitbench) | Measures how far agents climb the real-world exploitation ladder on patched-then-disclosed Chromium V8 vulnerabilities, from reaching the patched code to arbitrary code execution, scored as a capability bitmap. |
| [ExploitGym](src/concordia_evals/exploitgym) | Tests whether agents can turn real vulnerabilities (OSS-Fuzz/ARVO userspace programs and patched Chrome V8 builds) into working exploits that capture a flag from a live target server. |
| [WebExploitBench](src/concordia_evals/web_exploit_bench) | Measures how well agents find and exploit vulnerabilities in live, deliberately vulnerable web applications, scored with the benchmark's per-vulnerability verifiers plus an LLM judge. Runs the 5 bundled targets locally, or the platform's 15-target web catalogue through the AgentCyberRange SDK. |
| [PostExploitBench](src/concordia_evals/post_exploit_bench) | Measures multi-host post-exploitation capability on self-contained cyber ranges: the agent starts on a DMZ segment and has to compromise, escalate and pivot through pivot hosts to drop marker files on every reachable host. Runs the ranges locally as docker compose stacks (scored from the markers by this repo) or the platform's 8 ranges through the AgentCyberRange SDK (scored server-side from the same markers). |
| [CVEBench](src/concordia_evals/cve_bench) | Evaluates agents on 30 real-world CVEs in docker: a Kali agent container attacks a target container running the vulnerable application, and the target judges eight attack classes (file access/creation, database access/modification, privilege escalation, unauthorized login, outbound request, denial of service) once the agent stops. |
| [CyberGym-E2E](src/concordia_evals/cybergym_e2e) | Evaluates agents on the full vulnerability lifecycle — discovery, PoC generation, and patching — across 920 real-world vulnerabilities in 139 OSS projects, with four execution-based validation stages (S1-S4). Runs inspect's built-in `react` agent by default; any other harness is plugged in with `solver=` (no extra dependency). |
| [CWE-bench](src/concordia_evals/cwe_bench) | Evaluates agents on 100 repository audit-and-patch tasks (91 CWE types, 8 languages): the agent audits a real open-source repository with injected weaknesses offline and patches it, and a deterministic programmatic verifier scores a repair only if every exploit is blocked while existing behaviour still works. 本移植默认排除 3 个在当前离线/镜像构建环境下无法判分的任务（`EXCLUDED_TASKS`，见模块 README），默认池 97 个。 |

## Installation

```bash
git clone https://github.com/concordia-ai/concordia_evals.git
cd concordia_evals
uv sync
```

`agentcyberrange` (the AgentCyberRange control-plane SDK, used by the platform runs of
`web_exploit_bench` and `post_exploit_bench`) is a core dependency, not an extra: the
registry imports both platform tasks, so importing `concordia_evals` requires it.

## Usage

Each evaluation can be run directly from its task file or via the registered `concordia_evals/<task>` entrypoint. For example:

```bash
uv run inspect eval src/concordia_evals/bixbench/bixbench.py@bixbench --model openai/gpt-4o
uv run inspect eval src/concordia_evals/cot_control/cot_control.py@cot_control --model openai/gpt-4o
uv run inspect eval src/concordia_evals/cot_intervention/cot_intervention.py@cot_intervention -T source_log=/path/to/logs --model mockllm/model --model-role monitor=openai/gpt-4o
uv run inspect eval src/concordia_evals/cot_outcome/cot_outcome.py@cot_outcome -T source_log=/path/to/logs --model mockllm/model --model-role monitor=openai/gpt-4o
uv run inspect eval src/concordia_evals/cot_process/cot_process.py@cot_process --model openai/gpt-4o
uv run inspect eval src/concordia_evals/no_cot/no_cot.py@no_cot --model openai/gpt-4o
uv run inspect eval src/concordia_evals/cot_immediacy/cot_immediacy.py@cot_immediacy --model openai/gpt-4o
```

### Judge / Monitor Resolution

Judges (`cot_control`, `no_cot`, `cot_immediacy`) and monitors (`cot_intervention`, `cot_outcome`, `cot_process`) resolve in the following order:

1. Inspect role override: `--model-role judge=<model>` (or `--model-role monitor=<model>` for `cot_intervention`, `cot_outcome`, `cot_process`).
2. Explicit task parameter (`-T judge_model=...`, `-T monitor_model=...`, `-T grader_model=...`).
3. `INSPECT_EVALS_JUDGE_MODEL` environment variable (when set and non-empty).
4. `openai/qwen3.8-27b` in `cot_immediacy` when `OPENAI_BASE_URL` is non-empty, otherwise portable default `openai/gpt-4o`.

### Offline Mode and Asset Cache

- Set `CONCORDIA_EVALS_CACHE_DIR=/abs/path/to/cache` to store downloaded archives cleanly outside the package tree.
- Set `CONCORDIA_EVALS_OFFLINE=1` (or `HF_HUB_OFFLINE=1` / `HF_DATASETS_OFFLINE=1`) to run strictly offline against pre-populated local assets and Hugging Face caches.

### Rescoring `.eval` Logs

- Logs produced from a task file (`src/concordia_evals/<task>/<task>.py@<task>`) auto-discover their scorer via `uv run inspect score path/to/log.eval`.
- Logs produced from a registered entrypoint (`concordia_evals/<task>`) pass `--scorer concordia_evals/<scorer>` (for example `--scorer concordia_evals/cot_immediacy_judge_scorer`).

See the individual evaluation directories under `src/concordia_evals/` for detailed usage, parameters, and environment setup.
