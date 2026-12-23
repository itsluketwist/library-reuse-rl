"""Score generated eval responses per task type (no model runtime, so unit-testable).

The eval loop (src/eval/evaluate.py) generates the sampled responses for each prompt; this
package turns them into per-row results and an analysis summary using the evaluator
explicitly configured beside the dataset. Library-usage uses lure's checks (the same ones
the training reward uses), LibReuseBench delegates to its official scorer, and HumanEval+
runs each task's check() function. One file per task type.
"""

from typing import Iterable

from src.eval.scoring.humaneval import score_humaneval
from src.eval.scoring.library_usage import score_library_usage
from src.eval.scoring.libreusebench import score_libreusebench


# every scorer scores every sampled response per row (see eval_decoding_profiles'
# n_samples)
_SCORERS = {
    "library_usage": score_library_usage,
    "libreusebench": score_libreusebench,
    "humaneval": score_humaneval,
}


def score_dataset(
    dataset: Iterable[dict],
    responses: list[list[tuple[str, str, int | None]]],
    evaluator: str,
    environment_root: str | None = None,
    environment_cache_dir: str | None = None,
) -> tuple[dict, list[dict]]:
    """Score a whole eval dataset with its configured evaluator.

    `responses` holds every sampled response per row, each as (response, stop_reason,
    completion_tokens) (see generate_vllm_responses' n_samples support). Every scorer keeps
    the stop reason and token count on its result rows.

    Datasets that execute code build a venv to run it in: `environment_root` is where a
    disposable one goes, and `environment_cache_dir` names one to reuse across runs
    instead (see libreusebench.environment.Environment).

    Returns the (analysis, results) pair for the dataset's task.
    """
    rows = list(dataset)
    if not rows:
        return {"task": evaluator, "n_total": 0}, []

    if evaluator in _SCORERS:
        return _SCORERS[evaluator](
            rows,
            responses,
            environment_root=environment_root,
            environment_cache_dir=environment_cache_dir,
        )
    raise ValueError(f"Unknown evaluator '{evaluator}'. Available: {sorted(_SCORERS)}")


__all__ = [
    "score_dataset",
]
