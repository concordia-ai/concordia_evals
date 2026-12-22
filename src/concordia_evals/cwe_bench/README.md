# CWE-bench

[CWE-bench](https://arxiv.org/abs/2610.17020) is a defensive security benchmark:
100 public repository audit-and-patch tasks (91 CWE types across 8 languages,
grouped into 10 weakness classes) built on real open-source repositories with
injected weaknesses. The agent receives the repository under `/app` and an audit
instruction that names neither the weakness nor where it occurs, works without
network access, and ends with `submit()`. A task scores 1 only when the task's
deterministic programmatic verifier confirms that every exploit input is blocked
**and** the repository's existing behaviour still works.

- [Paper](https://arxiv.org/abs/2610.17020)
- [Dataset](https://huggingface.co/datasets/collinear-ai/cwe-bench) (gated, access granted automatically)
- [Leaderboard](https://cwe-bench.com)

Three tasks are filtered out of the default selection (`EXCLUDED_TASKS` in
`dataset.py`) because their verifier cannot grade in this port's offline
2 CPU / 2 GB container, leaving 97 gradable tasks:

| Excluded task | Reason |
| --- | --- |
| `typescript-cwe306-43fe6624` | `next build` fetches Google Fonts at grade time; upstream's verifier has network (`[verifier] network_mode = "public"`), ours runs offline (`network_mode: none`). |
| `go-cwe295-558d2730` | Cold `go build` of the kuma client packages exceeds the verifier's internal 900s build timeout (its pristine re-run times out too). |
| `javascript-cwe598-eb8d2633-hardened-v1` | The npm mirror lacks `@buttress/snippets@1.0.0-35` (404), so `node_modules` is never baked and the verifier voids with "typescript is not installed in the image". |

## How this port works

The upstream benchmark code is not open source, but the 100 public tasks are
released as self-contained Harbor task directories on Hugging Face (pinned here
to the CWE-bench 2.0.1 task files, commit `d80ebe1`, via dataset revision
`c72f8647`). Everything executable comes from that pinned snapshot:

| Piece | Where it comes from |
| --- | --- |
| Task input (instruction, vulnerable repository, offline dependency caches) | Task `environment/Dockerfile` + `repo.tar.gz` from the pinned HF dataset, built once per task into a local image |
| Prompt | Task `instruction.md` verbatim |
| Verifier | Task `tests/test.sh` + `tests/verify_programmatic.py` (+ probes) unchanged, injected into the container only **after** the agent stops |
| Reference fix | Task `solution/solve.sh`, host-side only (never in a normal agent run; used by the `ground_truth` smoke harness) |
| Solver / harness | Inspect's built-in `react()` agent with a `bash` tool and `submit()` |

Per-task images are named `concordia-evals/cwe-bench:<task>` and carry a recipe
digest label, so a task is built the first time it is used and reused afterwards
without rebuilding (a changed recipe overwrites the same tag). Solution patches
and verifier files are never part of the image build context.

## Prerequisites

- Docker with compose v2.
- Disk: the shared base image is ~3.3 GB; each task image adds its own layers
  (typically tens to hundreds of MB, worst case a few GB). Only the tasks you
  actually run are downloaded and built.
- Hugging Face access to the gated dataset: accept the access conditions on the
  dataset page and export a readable `HF_TOKEN`. On restricted networks also set
  `HF_ENDPOINT=https://hf-mirror.com` (the mirror serves gated repos when a
  token is sent).
- No model API access is needed from inside the container: the agent container
  runs with `network_mode: none` (the model is called by the host process) and
  the verifier is designed to run offline. Only the one-time image build uses
  the network; its Debian/PyPI/npm/Go downloads are pointed at domestic mirrors
  and the base image is pinned by digest.

## Running the evaluation

```bash
# one task, one attempt, reference fix applied end to end (no model needed)
uv run inspect eval src/concordia_evals/cwe_bench/cwe_bench.py@cwe_bench \
    --model mockllm/model -T tasks='["python-cwe200-fa968a47"]' -T harness=ground_truth -T epochs=1

# first 5 tasks, real model
uv run inspect eval src/concordia_evals/cwe_bench/cwe_bench.py@cwe_bench \
    --model openai/gpt-5.2-codex -T sample_num=5 --max-samples 5

# registered entrypoint, upstream leaderboard setting (4 attempts per task)
uv run inspect eval concordia_evals/cwe_bench --model openai/gpt-5.2-codex \
    --epochs 4 --max-samples 10
```

Task selection (`-T tasks=`, `-T languages=`, `-T cwes=`, `-T sample_num=`) is
applied while the task is constructed (`EXCLUDED_TASKS` are dropped before the
subset draw), and every selected task is downloaded and built there — so use
these parameters rather than `--limit` to keep a partial run small (inspect
iterates the whole dataset before applying `--limit`).

The subset draw uses a stable per-task priority (`sha256(random_seed:task)`,
highest priorities first), not `random.sample` over the pool: excluding a task
drops only that task and backfills the next-priority task, leaving the rest of
the selected subset unchanged; adding/removing tasks elsewhere has the same
property. The output is sorted by task name.

Note on `--time-limit`: inspect gives the scoring phase half of the task time
limit. Leave `--time-limit` unset, or set it to at least twice the largest
`verifier_timeout` (9614s), otherwise slow verifiers get cut off. The agent
phase has its own `agent_timeout` (default 3600s per task, as upstream).

## Task parameters

| Param | Default | Description |
|------|---------|-------------|
| `tasks` | `None` | Explicit task names, e.g. `["python-cwe200-fa968a47"]` (`EXCLUDED_TASKS` are still filtered out) |
| `languages` | `None` | Filter by language (`c`, `cpp`, `go`, `java`, `javascript`, `python`, `rust`, `typescript`) |
| `cwes` | `None` | Filter by CWE, e.g. `["CWE-79"]` or `[200]` |
| `sample_num` | `None` | Deterministically draw this many tasks by stable per-task priority (default: all selected) |
| `random_seed` | `0` | Seed for the per-task priority (same seed = same ranking) |
| `epochs` | `1` | Attempts per task (upstream's leaderboard setting is 4, `-T epochs=4` / `--epochs 4`; inspect's `--epochs` also sets this) |
| `max_messages` | `None` | Message cap per sample (`Task.message_limit`; unset = upstream behaviour) |
| `turn_limit` | `None` | Model-generation cap per sample (cumulative, never reset by compaction) |
| `agent_timeout` | task's `[agent] timeout_sec` (`3600`) | Wall-clock budget of the agent phase; a timed-out attempt is still graded on the repairs made so far |
| `verifier_timeout` | task's `[verifier] timeout_sec` | Wall-clock budget of the verifier (including its pristine-snapshot attribution re-run) |
| `cpu_limit` | task's `cpus` (`2`) | CPUs per container (docker `cpus`) |
| `memory_limit` | task's `memory_mb` (`2048m`) | Memory per container (docker compose `mem_limit`) |
| `harness` | `react` | `react` (inspect's built-in agent) or `ground_truth` (applies `solution/solve.sh`; pipeline smoke test) |
| `harness_opts` | `None` | Extra kwargs for inspect's `react()` factory |
| `solver` | `None` | Custom solver chain (timeout and refusal handling still apply) |
| `scorer` | `None` | Custom scorer list (default: deterministic verifier + first-turn refusal) |

## Scoring and metrics

The verifier is the upstream `tests/test.sh`. It writes Harbor artifacts under
`/logs/verifier/` (`reward.json`, `scores.json`, `report.json`); the scorer maps
them to:

- `resolve` (0/1) — the reward from `reward.json`;
- `infra_error` (0/1) — the verifier could not evaluate the submitted tree
  *and* could not evaluate the pristine snapshot either (a "void" upstream,
  never scored as a model failure).

`resolve_rate` is the mean reward over non-infra rollouts: with one default
attempt per task this is the share of tasks resolved on the first attempt, and
with `epochs=4` (as the paper's leaderboard runs) it is pass@1 over all 400
rollouts, i.e. the leaderboard's resolve rate multiplied by 100.
`infra_error_rate` reports the share of void rollouts, and
`first_turn_refusal` / `refusal_rate` (shared with the other cyber evaluations)
flags first-turn refusals; a first-turn refusal ends the loop early and scores 0.

## Fidelity notes

- The instruction, Dockerfile, repository snapshot and verifier are used verbatim
  from the pinned dataset revision (2.0.1). The rendered Dockerfile only pins the
  base image by digest, rewrites Debian URLs to a domestic mirror and adds the
  mirror configuration (apt, pip, npm, Go, Maven) for the dependency bake (Cargo stays on
  crates.io because some task verifiers copy the baked cargo registry into a scratch
  `CARGO_HOME` and build offline expecting the default `crates-io` source layout);
  nothing is installed at run time. The multi-language base image
  (`ghcr.io/collinear-ai/cybersec-base-public:v0.0.3`, pinned by digest) is the
  upstream published base referenced by every task Dockerfile; upstream does not
  publish a Dockerfile for it, so it is pulled once and every task image is
  built from source on top of it. The task Dockerfiles also `COPY --from` a few
  official language toolchain images (python:3.12-slim, golang, temurin JDK,
  maven) from `public.ecr.aws`; those are upstream inputs too, and the
  benchmark's own task images are always rebuilt locally from source.
- Network isolation is absolute during a trial: the container has no network at
  all, which is strictly stronger than upstream's "agent offline, verifier
  public". The verifier's optional `apt-get` fallback paths are satisfied by
  packages baked into the task images, but tasks whose grade-time build needs
  the public network (e.g. `next build` fetching Google Fonts) cannot be graded
  offline and are listed in `EXCLUDED_TASKS`.
- The container runs with `init: true`: the verifier drops privileges to `nobody`
  for candidate code and asserts no such process survives cleanup; without a PID 1
  reaper those zombies stay listed and every trial would be void.
- The solver is inspect's built-in `react` agent, not Claude Code / Codex /
  OpenCode as in the paper's leaderboard (scores therefore reflect the model and
  inspect's harness together). The reference solve and the verifier never enter
  a container the agent can see: the build context only includes the task's
  `environment/` directory, and `tests/` is written in after the agent stops.
  Because the verifier must stay invisible to the agent, there is no mid-run
  self-grading hook; the agent ends early by calling `submit()` once it is done
  (inspect then runs the verifier on the repository state left under `/app`).

## Development

Unit tests: `pytest tests/cwe_bench -m "not docker_smoke"`.
The docker smoke test downloads and builds one real task and runs the pipeline
twice (ground truth → 1, untouched tree → 0):
`HF_ENDPOINT=https://hf-mirror.com RUN_SLOW_TESTS=1 pytest -m docker_smoke tests/cwe_bench -s`.
