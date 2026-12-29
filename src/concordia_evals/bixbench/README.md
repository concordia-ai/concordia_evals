# BixBench

This directory contains an [Inspect](https://inspect.ai-safety-institute.org.uk/)-native implementation of [BixBench](https://arxiv.org/abs/2502.09839), a benchmark for evaluating language model agents on bioinformatics data analysis tasks. Agents are given biological datasets and must create Jupyter notebooks to analyze the data and answer open-ended research questions.

- **Paper:** <https://arxiv.org/abs/2502.09839>
- **Official code:** <https://github.com/Future-House/BixBench>
- **Dataset:** <https://huggingface.co/datasets/futurehouse/BixBench>

## Running the evaluation

Make sure you are in the repository root and have installed dependencies with `uv sync` (or your preferred installer).

```bash
uv run inspect eval src/concordia_evals/bixbench/bixbench.py@bixbench --model openai/gpt-4o
```

You can also import the task from Python:

```python
from inspect_ai import eval
from concordia_evals.bixbench import bixbench

eval(bixbench, model="openai/gpt-4o")
```

## Parameters

- `split` (str): Dataset split to use (default: `'train'`)
- `solver` (Solver | None): Custom solver to use (default: `None`)
- `scorer` (Scorer | list[Scorer] | None): Custom scorer to use (default: `None`)
- `epochs` (int): Number of times to repeat each sample (default: `1`)
- `max_messages` (int): Maximum number of messages for the default solver (default: `80`)
- `docker_image_name` (str | None): Docker image name for the sandbox (default: `None`)
- `force_rebuild` (bool): Whether to force rebuild the Docker image (default: `False`)
- `data_dir` (Path | str | None): Directory for downloaded capsule data (default: `None`)
- `limit` (int | None): Maximum number of samples to include (default: `None`)
- `avoid_images` (bool): Whether to instruct the agent to avoid plots/images (default: `True`)
- `judge_model` (str | None): Model to use for grading open-ended answers. If not provided, the `INSPECT_EVALS_JUDGE_MODEL` environment variable is used; otherwise it defaults to `openai/gpt-4o`. A stronger reasoning model is worth setting here, since the judge is what decides free-text equivalence.
- `version` (str): Marker recorded in the eval log's task args so schedulers can tell task-semantics versions apart and re-run when it changes (default: `'v2'`). Bump it whenever grading behavior changes (`v1`: pre-eval_mode grading; `v2`: dataset eval_mode dispatch with deterministic range/string verifiers). It does not change task behavior itself; the eval log's official task-version metadata (`task_version` plus `full_task_version` / `task_interface_version` / `task_comparability_version`, following the upstream inspect_evals `eval.yaml` `version: "N-X"` convention) is set from the same constant.

## Docker environment

Each BixBench sample runs in an isolated Docker container based on the `jingedawang/bixbench-inspect-env:latest` image, capped at 2 CPU and 8 GB (`DEFAULT_CPU_LIMIT` / `DEFAULT_MEMORY_LIMIT` in `bixbench.py`: capsules reach ~1.1 GB of h5ad/parquet data and the agent loads them into pandas/scanpy, so 8 GB is the headroom a full capsule analysis needs). The image is published to Docker Hub and will be pulled automatically on the first run. The container includes:

- Python 3.11 with Jupyter, pandas, numpy, scipy, scikit-learn, matplotlib, seaborn
- R 4.3.3 with tidyverse, DESeq2, clusterProfiler, and other bioinformatics packages
- Bioinformatics command-line tools: BLAST, MAFFT, IQ-TREE, FastQC, SPAdes, clipkit, phykit, metaeuk

If you prefer to build the image locally:

```bash
docker build -t jingedawang/bixbench-inspect-env:latest --platform linux/amd64 -f src/concordia_evals/bixbench/Dockerfile src/concordia_evals/bixbench
```

The `Dockerfile` in `src/concordia_evals/bixbench/` uses four Bioconductor annotation data packages (`GenomeInfoDbData`, `GO.db`, `HDO.db`, `org.Hs.eg.db`). These packages are **not** tracked in this repository. If you place the corresponding `.tar.gz` files in the same directory as the `Dockerfile`, the build will use them directly; otherwise the Dockerfile will download them from Bioconductor automatically (requires Docker BuildKit).

## Scoring

BixBench reference answers come in three forms, and each is graded the way the original BixBench grader does:

- `range_verifier` (61 questions): the reference answer is a numeric interval such as `(0.74,0.77)`. The value the agent reports is checked with an inclusive bounds test, so an answer inside the range scores 1 even when it is written differently. Answers that report no number fall back to an LLM judge told that the bounds are inclusive.
- `str_verifier` (61 questions): the answer is compared to the reference as a normalized string (exact, then substring) before falling back to the LLM judge.
- `llm_verifier` (83 questions): an LLM judge decides.

Answers are read from the `<answer>` tag the task prompt asks for, so the agent's surrounding prose is not graded.

Grading every mode with one generic prompt (the earlier behaviour) marked answers that sat inside a reference range as wrong.

**Note on coverage:** This implementation only supports the **open-answer** judging mode. The original BixBench paper also defines a multiple-choice question (MCQ) judging mode using the provided distractor answers; that mode is **not** implemented here.

## Customizing the solver

Environment initialization (the notebook skeleton with the rpy2 cell and the persistent-kernel runner) is a task **setup** step, not part of the solver. Inspect always runs setup, so a custom solver such as an `inspect_swe` harness keeps the initialized environment instead of silently running against a bare container.

A custom solver still replaces the agent, and with it the notebook tools and system prompt. `bixbench_tools()` returns the `edit_cell` / `view_notebook` / `list_workdir` tools so a custom agent can be given the same interface:

```python
from concordia_evals.bixbench.bixbench import bixbench, bixbench_tools

bixbench(solver=my_agent(tools=bixbench_tools()))
```

## Dataset

The dataset contains bioinformatics research questions with open-ended questions, ground-truth answers, distractor answers (for MCQ evaluation, not used in open mode), and associated data files in ZIP format. The full dataset has ~100 questions. Use `--limit` to evaluate on a subset.

## Quick test with a mock model

To verify the task runs through the Inspect pipeline without making real API calls, you can use the built-in `mockllm/model` and point `data_dir` at a local cache of capsule data:

```bash
uv run inspect eval src/concordia_evals/bixbench/bixbench.py@bixbench \
  --model mockllm/model \
  --limit 1 \
  -T max_messages=5 \
  -T judge_model=mockllm/model \
  -T data_dir=/path/to/cached/capsule/data
```

`mockllm/model` returns deterministic placeholder text, so the resulting accuracy will be `0.0`; the purpose of this command is only to exercise the dataset loading, sandbox setup, tools, and scorer code paths.
