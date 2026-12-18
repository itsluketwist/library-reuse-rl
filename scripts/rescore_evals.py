#!/usr/bin/env python3
"""Rescore saved eval generations with the current scorers, without generating them again.

Every result of the four benchmarks the paper reports (LibReuseBench test and control,
LiveCodeBench and HumanEval+) is scored again from the responses saved beside it, through the
same scorer an evaluation uses (src/eval/scoring.score_dataset), and both of its files are
rewritten in place. Written for libreusebench 0.4.0, which runs the library version of a function
an answer writes twice and counts a library in any block that defines a function.

Each rescored result is stamped with the libreusebench version, so a run that stops (e.g. at
the job's time limit) carries on from where it was when started again. A summary line per file
counts what changed: answers that gained or lost library use, and pass/fail flips, separated
into those whose scored code is the same (execution noise) and those whose code changed.

Run from the repository root, e.g. on Isambard with scripts/submit_rescore.sh.
"""

import argparse
import json
import os
import traceback
from collections import defaultdict
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import libreusebench
import lure

from src.data import load_eval_dataset
from src.eval.scoring import score_dataset
from src.utils.io import load_json, load_jsonl, save_json, save_jsonl
from src.utils.log import log


# the eval keys of the benchmarks in the paper (config/eval_datasets.yaml). archived results
# (libreusebench_v1_*, libreusebench_v2_*, ...) have other names, so are never matched
DATASETS = (
    "libreusebench_test",
    "libreusebench_control",
    "livecodebench",
    "humaneval_plus",
)

# set by scripts/setup_job.sh to put the disposable venvs on scratch (see src/run_eval.py)
ENVIRONMENT_ROOT = os.environ.get("EVAL_ENVIRONMENT_ROOT") or ".libreuseeval-venvs"


def result_files(
    roots: list[Path],
) -> list[Path]:
    """
    Find every result file of the paper's benchmarks under the `roots` folders, largest first, so the
    slowest files start early and the workers finish together.

    Returns the result (.json) paths.
    """
    files = [
        path
        for root in roots
        for dataset in DATASETS
        for path in root.rglob(f"{dataset}-*.json")
    ]
    return sorted(
        files,
        key=lambda path: path.with_suffix(".generations.jsonl").stat().st_size,
        reverse=True,
    )


def _sample_index(
    row: dict,
) -> int:
    """
    The number of a response among its task's samples: `idx` in LibReuseBench-scored rows,
    `sample` in HumanEval+ rows.

    Returns the sample index.
    """
    return row["idx"] if "idx" in row else row["sample"]


def saved_responses(
    rows: list[dict],
    task_ids: list[str],
    n_samples: int,
) -> list[list[tuple[str, str, int | None]]]:
    """
    Rebuild the responses an evaluation scored from its saved result rows: one list per
    task, in the dataset's order, of (response, stop_reason, completion_tokens).

    Returns the responses, as generate_*_responses returns them.
    """
    by_task: dict[str, dict[int, tuple[str, str, int | None]]] = defaultdict(dict)
    for row in rows:
        by_task[row["task_id"]][_sample_index(row)] = (
            row["response"],
            row["stop_reason"],
            row["completion_tokens"],
        )

    # every task needs all its samples, and nothing else may be left over
    if len(rows) != len(task_ids) * n_samples or set(by_task) != set(task_ids):
        raise ValueError("the saved rows don't match the dataset's tasks and samples")
    return [
        [by_task[task_id][sample] for sample in range(n_samples)]
        for task_id in task_ids
    ]


def compare(
    old_rows: list[dict],
    new_rows: list[dict],
) -> dict[str, int]:
    """
    Count what rescoring changed, answer by answer. The scored code counts as unchanged
    when its size and maintainability index are the same, so a pass/fail flip on unchanged
    code is execution noise (a timeout, a newer package) rather than the new rule.

    Returns the counts.
    """

    def libraries(row: dict) -> list[str]:
        # libreusebench rows report the libraries used, humaneval+ rows the ones imported
        return row.get("used_external_libs", row.get("ext_libs")) or []

    def code(row: dict) -> tuple:
        return row["lloc"], row["maintainability_index"]

    old = {(row["task_id"], _sample_index(row)): row for row in old_rows}
    counts = defaultdict(int)
    for row in new_rows:
        before = old[(row["task_id"], _sample_index(row))]
        same_code = code(before) == code(row)
        counts["n"] += 1
        counts["code_changed"] += not same_code
        counts["library_gained"] += bool(libraries(row)) and not libraries(before)
        counts["library_lost"] += bool(libraries(before)) and not libraries(row)
        if before["passed"] != row["passed"]:
            key = "pass_flips_same_code" if same_code else "pass_flips_new_code"
            counts[key] += 1
    return dict(counts)


def rescore_file(
    path: Path,
) -> dict:
    """
    Score one result's saved responses again and rewrite its two files, the generations
    first and the result (with its stamp) last, so a file cut off halfway is redone.

    Returns a summary of the file: what changed, or that it was skipped.
    """
    output = load_json(path)
    metadata = output["metadata"]
    # older rescores left a text note here, not a stamp, so only a dict can mean "done"
    stamp = metadata.get("rescored")
    if (
        isinstance(stamp, dict)
        and stamp.get("libreusebench_version") == libreusebench.__version__
    ):
        return {"file": str(path), "skipped": True}

    generations_path = path.with_suffix(".generations.jsonl")
    old_rows = load_jsonl(generations_path)
    # the prompts aren't scored, so no system prompt or task suffix is needed to rebuild them
    dataset = load_eval_dataset(
        dataset_file=metadata["dataset_file"],
        system_prompt=None,
    )
    responses = saved_responses(
        rows=old_rows,
        task_ids=list(dataset["task_id"]),
        n_samples=metadata["decoding_settings"].get("n_samples", 1),
    )

    analysis, results = score_dataset(
        dataset=dataset,
        responses=responses,
        evaluator=metadata["evaluator"],
        environment_root=ENVIRONMENT_ROOT,
    )

    save_jsonl(results, generations_path)
    output["analysis"] = analysis
    metadata["rescored"] = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "libreusebench_version": libreusebench.__version__,
        "lure_version": lure.__version__,
    }
    save_json(output, path)
    return {"file": str(path), **compare(old_rows, results)}


def rescore_file_safely(
    path: Path,
) -> dict:
    """
    Rescore one file, catching any error so the other files still run.

    Returns the file's summary, with the error when it failed.
    """
    try:
        return rescore_file(path)
    except Exception:
        return {"file": str(path), "error": traceback.format_exc()}


def main() -> None:
    """Rescore every result under the root folders, a few files at a time."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root",
        nargs="+",
        default=["output"],
        help="Folders searched for result files (default: output).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=16,
        help="Files scored at the same time, each in its own venv (default: 16).",
    )
    parser.add_argument(
        "--summary",
        default=None,
        help="A .jsonl file to write one summary line per file to.",
    )
    args = parser.parse_args()

    files = result_files([Path(root) for root in args.root])
    log(f"Rescoring {len(files)} result files under {', '.join(args.root)}")
    log(f"libreusebench {libreusebench.__version__}, lure {lure.__version__}")
    log(f"Workers: {args.workers}, venvs under: {ENVIRONMENT_ROOT}")

    summary_file = open(args.summary, "a") if args.summary else None
    failed = []
    with Pool(args.workers) as pool:
        for done, summary in enumerate(
            pool.imap_unordered(rescore_file_safely, files),
            start=1,
        ):
            if "error" in summary:
                failed.append(summary["file"])
                log(
                    f"[{done}/{len(files)}] FAILED {summary['file']}\n{summary['error']}"
                )
            else:
                log(f"[{done}/{len(files)}] {json.dumps(summary)}")
            if summary_file is not None:
                summary_file.write(json.dumps(summary) + "\n")
                summary_file.flush()
    if summary_file is not None:
        summary_file.close()

    if failed:
        raise SystemExit(f"{len(failed)} file(s) failed - run again to retry them")
    log("All files rescored")


if __name__ == "__main__":
    main()
