# **library-reuse-rl**

<div>
    <!-- badges from : https://shields.io/ -->
    <!-- logos available : https://simpleicons.org/ -->
    <a href="https://creativecommons.org/licenses/by/4.0/">
        <img alt="CC-BY-4.0 License" src="https://img.shields.io/badge/Licence-CC_BY_4.0-yellow?style=for-the-badge&logo=docs&logoColor=white" />
    </a>
    <a href="https://www.python.org/">
        <img alt="Python 3" src="https://img.shields.io/badge/Python_3-blue?style=for-the-badge&logo=python&logoColor=white" />
    </a>
</div>

Companion repository for the paper ***Reinforcement Learning with Library-Use Rewards***
(under review).

## *about*

LLMs often write code by hand when a mature library already does the job. This project asks
whether reinforcement learning can teach a model to reuse suitable libraries instead, without
simply teaching it to add more dependencies.

It contributes two things, both built and evaluated in this repository:

- **LURE** (Library-Use Rewards): rewards for GRPO that check whether a response imports and
  uses a third-party library. They are computed from the response's text alone: no code
  execution, no tests and no LLM judge. Correctness is deliberately left out of the reward.
- **LibReuseBench**: a benchmark of 216 *test* tasks, each solvable both with and without a
  third-party library, and 84 *control* tasks, where a library is unnecessary. It scores
  correctness (*pass@1*) and library use (*lib@1*) separately, along with code size and
  maintainability.

In the paper, three 7-8B reasoning models (Qwen3-8B, OLMo-3-7B-Think and
Seed-Coder-8B-Reasoning) are each trained with three rewards and two seeds. Training raises
LibReuseBench library use (from 15.8% to 36-40% for Qwen3-8B, 2.2% to 28-33% for OLMo-3-7B
and 9.1% to about 81% for Seed-Coder), keeps correctness and general coding ability, and cuts
generated tokens by 21-49%.

## *released packages*

| Artefact | What it is | Where | Source | Licence |
| --- | --- | --- | --- | --- |
| LibReuseBench | the benchmark data | [Hugging Face](https://huggingface.co/datasets/itsluketwist/LibReuseBench) | [`benchmark/`](benchmark/) | Apache 2.0 |
| `libreusebench` | the benchmark's evaluator | [PyPI](https://pypi.org/project/libreusebench/) | [`benchmark/libreusebench/`](benchmark/libreusebench/) | Apache 2.0 |
| `lure` | the reward functions and response parser | [PyPI](https://pypi.org/project/lure/) | [`reward/`](reward/) | MIT |

The rest of this repository is under CC BY 4.0. LibReuseBench is evaluation-only data: please
don't train on it (its files carry a canary string).

## *from paper to code*

Every number in the paper is computed from results committed in [`output/`](output/), by
the notebooks below. Figures and LaTeX tables are written to
[`output/figures/`](output/figures/).

| Paper | Made by | From |
| --- | --- | --- |
| Table 1 (frontier models) | [`notebooks/main_paper_results.ipynb`](notebooks/main_paper_results.ipynb) | `output/baselines/{model}/` |
| Figure 2 (learning and transfer) | [`notebooks/main_paper_results.ipynb`](notebooks/main_paper_results.ipynb) | `output/{model}/{run-id}/` |
| Table 2 (main results) and Table 9 (per seed) | [`notebooks/main_paper_results.ipynb`](notebooks/main_paper_results.ipynb) | `output/{model}/{run-id}/`, `output/baselines/` |
| Figure 3 (training and prompting) | [`notebooks/main_paper_results.ipynb`](notebooks/main_paper_results.ipynb) | as Table 2 |
| Figure 4 (library use and correctness) | [`notebooks/main_paper_results.ipynb`](notebooks/main_paper_results.ipynb) | as Table 2 |
| Table 3 (benchmark construction) | [`benchmark/pipeline/`](benchmark/pipeline/) | [`benchmark/HISTORY.md`](benchmark/HISTORY.md), [`benchmark/artefacts/`](benchmark/artefacts/) |
| Table 4 (training data) | [`data/build/library/`](data/build/library/) | [`data/train/library_usage/`](data/train/library_usage/) |
| Tables 5 and 6 (model details) | [`notebooks/model_details.ipynb`](notebooks/model_details.ipynb) | [`config/models.yaml`](config/models.yaml) |
| Figure 5 (training length) | [`notebooks/ablation/epoch_ablation.ipynb`](notebooks/ablation/epoch_ablation.ipynb) | [`output/03_epoch_ablation/`](output/03_epoch_ablation/) |
| Figure 6 (reward shaping) | [`notebooks/ablation/shaping_ablation.ipynb`](notebooks/ablation/shaping_ablation.ipynb) | [`output/04_shaping_ablation/`](output/04_shaping_ablation/) |
| Table 7 (agent harnesses) | [`notebooks/ablation/harness_ablation.ipynb`](notebooks/ablation/harness_ablation.ipynb) | [`output/05_harness_ablation/`](output/05_harness_ablation/README.md) |
| Table 8 and Figure 7 (Qwen3-14B) | [`notebooks/main_paper_results.ipynb`](notebooks/main_paper_results.ipynb) (last section) | [`output/qwen3-14b/`](output/qwen3-14b/) |

The figure files are numbered as in the paper, where Figure 1 is the method's flowchart,
so Figure 2 is saved as `figure_2_*.png`.

**The trained models.** Each run has a short id, and its training logs and per-epoch
evaluations are in `output/{model}/{model}-{id}/`. The paper reports each run's final
(fourth) epoch.

| Model | Import reward | Usage reward | Target reward |
| --- | --- | --- | --- |
| Qwen3-8B | `f2ca`, `00ea` | `3079`, `1e13` | `f57b`, `9c3b` |
| OLMo-3-7B-Think | `e93f`, `c156` | `cb85`, `0157` | `15e4`, `2dd3` |
| Seed-Coder-8B-Reasoning | `50e9`, `d5ec` | `eee7`, `6171` | `5ad0`, `2bef` |
| Qwen3-14B (appendix) | - | `4a44` | - |

Pairs are seed 42, then seed 67. Each run's exact settings (reward, seed, learning rate,
dataset) are recorded in [`config/trained_models.yaml`](config/trained_models.yaml).

## *installation*

The project uses Python 3.12 and is managed with `uv` (see the
[*uv docs*](https://docs.astral.sh/uv/getting-started/installation/)).

```shell
git clone https://github.com/itsluketwist/library-reuse-rl
cd library-reuse-rl
```

**Locally**, the core install covers the benchmark, the training-data build, the analysis
notebooks and the tests. The GPU stack is skipped automatically off Linux.

```shell
uv sync --locked
source .venv/bin/activate
```

**For training and local-model evaluation**, install the `hpc` extra (torch, vLLM, TRL,
transformers), which runs on Linux with CUDA only. We trained on Isambard-AI (NVIDIA GH200,
Arm). There, install inside a GPU allocation and check the stack:

```shell
uv sync --locked --extra hpc
python scripts/check_gpu_stack.py                               # cuda, triton, training step, vllm
torchrun --nproc-per-node=4 scripts/check_gpu_stack.py --nccl   # in a 4-gpu allocation
```

The `hpc` pins use CUDA 12.9 builds of torch and vLLM, as the nodes' driver can't run CUDA 13
builds (see the comments in `pyproject.toml`).
[`scripts/setup_job.sh`](scripts/setup_job.sh) points each job's storage at the right place:
model downloads (`HF_HOME`, set in `.env`) and checkpoints in project storage, caches in
scratch, and only small results in `$HOME`.

## *reproducing the experiments*

### *training*

Training is full-weight GRPO: the model is sharded across one node's four GPUs with FSDP2,
and vLLM, on the same GPUs, generates the rollouts. A paper run, for example Qwen3-8B with the
usage reward and seed 42:

```shell
accelerate launch --config_file config/accelerate_configs/fsdp2.yaml --num_processes 4 \
    --module src.run_grpo \
    --model qwen3-8b \
    --dataset data/train/library_usage \
    --reward-profile lu-usage \
    --library-prompt-style base \
    --learning-rate 3e-6 \
    --seed 42
```

- **Rewards.** The paper's three rewards are the profiles `lu-import-matched`, `lu-usage` and
  `lu-target` in [`config/rewards.yaml`](config/rewards.yaml) (see [*rewards*](#rewards)).
- **Recipe.** Everything else (4 epochs, 16 rollouts per prompt, 32 prompts per step, KL 0.01,
  up to 8,192 tokens per rollout) is in [`config/training.yaml`](config/training.yaml).
- **Defaults.** Pass every flag above: the script's defaults (`--reward-profile full`, a
  library-listing system prompt) belong to earlier experiments.

On Slurm, use [`scripts/submit_grpo.sh`](scripts/submit_grpo.sh) instead. Edit the
configuration block at its top (the models, the `dataset|reward|prompt-style|learning-rate`
jobs and the seed), then run `bash scripts/submit_grpo.sh`. It also queues the evaluation of
each epoch's checkpoint. A run saves a checkpoint per epoch, registered in
`config/trained_models.yaml` as `{run-id}-epoch{n}`, and resumes from the last one if Slurm's
time limit stops it.

### *evaluation*

The paper's evaluation setting is 5 samples per task, temperature 1.0, up to 16,384 tokens,
and no system prompt. The `appropriate` prompt style appends *"Use an external library when
appropriate."* to each task.

```shell
run_eval \
    --model qwen3-8b \
    --datasets libreusebench_test,libreusebench_control,humaneval_plus,livecodebench \
    --decoding-profile default_16k \
    --n-samples 5 \
    --prompt-style base
```

- **Models.** `--model` takes a base model from [`config/models.yaml`](config/models.yaml) or
  a checkpoint from `config/trained_models.yaml` (e.g. `qwen3-8b-3079-epoch4`).
- **Slurm.** On Slurm, use [`scripts/submit_eval.sh`](scripts/submit_eval.sh). To run on the
  current node instead, use [`scripts/run_eval_local.sh`](scripts/run_eval_local.sh).
- **Hosted models.** Frontier models are evaluated over their providers' OpenAI-compatible
  APIs, with `provider: api` entries in `config/models.yaml` and keys in `.env` (copy
  [`.env.example`](.env.example)). Run them locally, not on Slurm.
  - Mistral Large 4, GLM-5.3 and DeepSeek V4.1 Flash were run with the `default_32k` profile
    and high reasoning effort.
  - A request that still fails after a retry is not scored. The run stops with a warning,
    and running it again carries on from there.

LibReuseBench's evaluator runs each response's code against the hidden tests. It installs the
packages the response imports into a fresh, disposable environment under
`.libreuseeval-venvs/`, and records the versions it installed. LiveCodeBench is scored by the
same evaluator, and HumanEval+ runs each task's own `check()` in the same kind of environment.
Both run the code block that defines the requested function. When an answer writes it twice,
once with a library and once by hand, the library version is run, and library use counts a
library in any block that defines a function other than a test.

**Where results go.**
- Results for a base model are in `output/baselines/{model}/`.
- Results for a training run's epoch are in `output/{model}/{run-id}/epoch{n}/`.
- Each evaluation saves two files, both committed. `{dataset}-{decoding}-{prompt}.json` holds
  the settings and the summary. `{dataset}-{decoding}-{prompt}.generations.jsonl` holds every
  response with its scores.

### *checking a setup*

Before a real run, the staged checks in [`scripts/submit_debug.sh`](scripts/submit_debug.sh)
each submit one short job:

```shell
bash scripts/submit_debug.sh smoke   # 4 gpus, ~10 minutes - training end to end, small model
bash scripts/submit_debug.sh eval    # 1 gpu, ~10 minutes - the evaluation path
bash scripts/submit_debug.sh scale   # 4 gpus, ~30 minutes - memory and timings at 8b
bash scripts/submit_debug.sh clean   # no job - deletes the checks' checkpoints and results
```

`run_grpo --debug` and `run_eval --debug` run the same checks directly, on a handful of
samples with a tiny model. Their results go to the git-ignored `output/debug/`.

## *rewards*

Each reward is a named profile in [`config/rewards.yaml`](config/rewards.yaml). A profile
gives a weight to each reward component, and a response earns a component's weight when it
meets it. The paper's three rewards each have a maximum of 2.0:

| Component | Met when | Import | Usage | Target |
| --- | --- | --- | --- | --- |
| `correct_format` | the response has reasoning, then a non-empty answer, and wasn't cut off | 0.25 | 0.25 | 0.25 |
| `passes_syntax_check` | the answer's Python code parses | 0.25 | 0.25 | 0.25 |
| `external_lib_imported` | the code imports a third-party library | 1.5 | 0.5 | 0 |
| `external_lib_used` | the code also uses that library | 0 | 1.0 | 0 |
| `target_lib_imported` | as imported, for a library on the task's target list | 0 | 0 | 0.5 |
| `target_lib_used` | as used, for a library on the task's target list | 0 | 0 | 1.0 |

The import reward's profile is `lu-import-matched`: its shaping weights were matched to the
other two after the first ablations. The ablation profiles are in the same file, each with
its run id.

The reward is [lure](reward/README.md)'s `LibraryReward`, weighted by the profile, so
training uses exactly the released package. Lure also parses responses for every evaluator,
so training and evaluation judge code and its libraries in the same way. Lure's
`create_trl_component_rewards` gives TRL one reward function per component, so each one is
logged separately during training (e.g. `rewards/external_lib_used/mean`).
- **To add a reward profile**, add an entry to `config/rewards.yaml` using lure's component
  names (`lure.COMPONENTS`).
- **To add a component**, add it to lure (`COMPONENTS` and `components_from_parsed` in
  [`reward/lure/reward.py`](reward/lure/reward.py)), and then use it in a profile.

## *structure*

- [`benchmark/`](benchmark/) - LibReuseBench: the evaluator package (`libreusebench/`), the
  construction pipeline (`pipeline/`), every intermediate artefact (`artefacts/`) and the
  build history (`HISTORY.md`). `v1/` is an earlier, archived design.
- [`reward/`](reward/) - lure, the reward and response-parsing package, installed editable
  here.
- [`data/`](data/) - the training data (`train/library_usage/`) and its construction
  (`build/library/`: taxonomy, tasks, templates, cached model-written wordings, and the two
  small projects used for repository-grounded prompts). See [`data/README.md`](data/README.md).
- [`config/`](config/) - the model registry, the training recipe, the reward profiles and the
  evaluation datasets.
- [`src/`](src/) - the training (`run_grpo.py`, `grpo/`) and evaluation (`run_eval.py`,
  `eval/`) code. `response/` measures generated code, and `utils/` holds shared
  helpers.
- [`notebooks/`](notebooks/) - the paper's figures and tables at the top level, with
  `ablation/` and `analysis/` for the appendix and further analysis.
- [`output/`](output/) - every evaluation result and training log, plus the paper figures in
  `figures/`. Checkpoints are too large for the repository.
- [`scripts/`](scripts/) - Slurm launchers, install checks and result summaries.
- [`setup/`](setup/) - library lists an optional system prompt can name (see
  `libraries_requirements_file` in `src/grpo/config.py`), not used in the paper.
- [`tests/`](tests/) - unit tests, mirroring `src/`.

## *development*

```shell
# run tests
pytest tests/

# run linting
pre-commit run --all-files

# update the lockfile (uv.lock) after changing pyproject.toml
uv lock --upgrade
```

## *authors*

Lukas Twist, Shuyin Ouyang, Helen Yannakoudakis and Jie M. Zhang, all at King's College London.

## *citation*

If you use this code, LibReuseBench or lure, please cite:

```bibtex
@misc{twist2026reinforcement,
  title        = {Reinforcement Learning with Library-Use Rewards},
  author       = {Twist, Lukas and Ouyang, Shuyin and Yannakoudakis, Helen and Zhang, Jie M.},
  year         = {2026},
  howpublished = {\url{https://github.com/itsluketwist/library-reuse-rl}},
}
```
