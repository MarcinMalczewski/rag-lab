"""Recalculate saved evaluation scores on the sample data and check `compare`.

Usage: uv run python scripts/verify_scores.py <run name prefix>

The scores are computed here from the saved retrieved chunks, deliberately
without using `rag_lab.evaluation`, so a mistake there is not repeated. Only
reads the database. Exits with status 1 on any difference.
"""

import json
import math
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from rag_lab.provenance import Evaluation, ProvenanceStore
from rag_lab.settings import get_settings
from rag_lab.setups import CHUNKING_PROFILES

SAMPLE = Path(__file__).parents[1] / "data" / "sample"
TOKEN = re.compile(r"\w+|[^\w\s]")
# Columns of the compare table after "n", in order.
COLUMNS = ("coverage", "recall", "precision", "hit_rate", "mrr", "ndcg")


def load(name: str) -> dict[str, dict[str, Any]]:
    lines = (SAMPLE / name).read_text(encoding="utf-8").splitlines()
    return {row["id"]: row for row in map(json.loads, lines)}


DOCUMENTS = {i: row["text"] for i, row in load("documents.jsonl").items()}
QUESTIONS = load("questions.jsonl")


def windows(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    """Character ranges of the token windows of a document."""
    spans = [match.span() for match in TOKEN.finditer(text)]
    found: list[tuple[int, int]] = []
    start = 0
    while start < len(spans):
        end = min(start + size, len(spans))
        found.append((spans[start][0], spans[end - 1][1]))
        if end == len(spans):
            break
        start += size - overlap
    return found


def overlaps(chunk: dict[str, Any], span: dict[str, Any]) -> bool:
    return bool(
        chunk["document_id"] == span["document_id"]
        and chunk["start_char"] < span["end_char"]
        and span["start_char"] < chunk["end_char"]
    )


def dcg(flags: list[bool]) -> float:
    return sum(1 / math.log2(i + 2) for i, flag in enumerate(flags) if flag)


def scores(
    got: list[dict[str, Any]],
    answer: list[dict[str, Any]],
    chunks: dict[str, list[tuple[int, int]]],
    tokens: int,
) -> dict[str, float]:
    flags = [any(overlaps(c, s) for s in answer) for c in got]
    characters = {
        (s["document_id"], i)
        for s in answer
        for i in range(s["start_char"], s["end_char"])
    }
    covered = sum(
        any(c["document_id"] == d and c["start_char"] <= i < c["end_char"] for c in got)
        for d, i in characters
    )
    relevant_chunks = sum(
        any(
            overlaps({"document_id": d, "start_char": a, "end_char": b}, s)
            for s in answer
        )
        for d in {s["document_id"] for s in answer}
        for a, b in chunks[d]
    )
    first = next((rank for rank, flag in enumerate(flags, 1) if flag), None)
    return {
        "coverage": covered / len(characters),
        "recall": sum(any(overlaps(c, s) for c in got) for s in answer) / len(answer),
        "precision": sum(flags) / len(flags),
        "hit_rate": float(first is not None),
        "mrr": 1 / first if first else 0.0,
        "ndcg": dcg(flags) / dcg([True] * min(len(got), relevant_chunks)),
        "retrieved_tokens": float(tokens),
    }


def check(evaluation: Evaluation) -> list[str]:
    """Return every difference between the saved and recalculated results."""
    # By the id's ending, so evaluations of replaced setups can still be checked.
    profile = next(
        c for c in CHUNKING_PROFILES if evaluation.setup_id.endswith(f"-{c.id}")
    )
    assert profile.chunk_size_tokens is not None
    assert profile.chunk_overlap_tokens is not None
    chunks = {
        i: windows(text, profile.chunk_size_tokens, profile.chunk_overlap_tokens)
        for i, text in DOCUMENTS.items()
    }
    budget = evaluation.token_budget
    problems: list[str] = []
    groups: dict[str, list[dict[str, float]]] = defaultdict(list)
    for detail in evaluation.details:
        question = QUESTIONS[detail["question_id"]]
        where = f"{evaluation.setup_id} {question['id']}"
        got = detail["retrieved"]
        tokens = sum(
            len(
                TOKEN.findall(
                    DOCUMENTS[c["document_id"]][c["start_char"] : c["end_char"]]
                )
            )
            for c in got
        )
        if tokens != detail["retrieved_tokens"]:
            problems.append(f"{where}: tokens {tokens}")
        if budget is not None and tokens != budget:
            problems.append(f"{where}: used {tokens} of a {budget} token budget")
        ranking = [c["score"] for c in got]
        if ranking != sorted(ranking, reverse=True):
            problems.append(f"{where}: results are not in score order")
        for position, chunk in enumerate(got):
            whole = chunks[chunk["document_id"]]
            exact = (chunk["start_char"], chunk["end_char"]) in whole
            # Only the last result of a budgeted search may be cut short.
            cut = (
                budget is not None
                and position == len(got) - 1
                and any(
                    a == chunk["start_char"] and chunk["end_char"] <= b
                    for a, b in whole
                )
            )
            if not (exact or cut):
                problems.append(f"{where}: result {position + 1} is not a chunk")
        if not question["relevant"]:
            continue
        mine = scores(got, question["relevant"], chunks, tokens)
        for key in ("coverage", "recall", "precision", "ndcg"):
            if not math.isclose(mine[key], detail[key], abs_tol=1e-9):
                problems.append(f"{where}: {key} {detail[key]} != {mine[key]}")
        groups[question["group"]].append(mine)
        groups["all"].append(mine)
    for group, rows in groups.items():
        summary = evaluation.summary
        saved = summary["overall"] if group == "all" else summary["groups"][group]
        for key in rows[0]:
            mean = sum(row[key] for row in rows) / len(rows)
            if not math.isclose(mean, saved[key], abs_tol=1e-9):
                problems.append(
                    f"{evaluation.setup_id} {group}: {key} {saved[key]} != {mean}"
                )
    return problems


def check_compare(evaluations: list[Evaluation]) -> tuple[int, list[str]]:
    """Check that every row `compare` prints shows the saved numbers."""
    ids = [e.evaluation_id for e in evaluations]
    printed = subprocess.run(
        ["uv", "run", "--no-sync", "raglab", "compare", "--eval-ids", *ids],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "COLUMNS": "170"},
    ).stdout
    group = ""
    rows = 0
    problems: list[str] = []
    for line in printed[printed.index("Comparison") :].splitlines():
        cells = line.split()
        if cells and re.fullmatch(r"all|[A-Z]", cells[0]):
            group = cells.pop(0)
        if len(cells) != len(COLUMNS) + 3 or not cells[0].isdigit():
            continue
        summary = evaluations[int(cells[0]) - 1].summary
        saved = summary["overall"] if group == "all" else summary["groups"][group]
        expected = [str(saved["questions"])]
        expected += [f"{saved[key]:.2f}" for key in COLUMNS]
        expected += [f"{saved['retrieved_tokens']:.0f}"]
        rows += 1
        if cells[1:] != expected:
            problems.append(f"compare, group {group}, #{cells[0]}: {cells[1:]}")
    if not rows:
        problems.append("compare printed no score rows")
    return rows, problems


def main(prefix: str) -> int:
    settings = get_settings()
    with ProvenanceStore(settings.postgres_dsn, settings.provenance_schema) as store:
        evaluations = [
            e for e in store.list_evaluations() if (e.run_name or "").startswith(prefix)
        ]
    if not evaluations:
        print(f"No evaluations of runs named '{prefix}*'.")
        return 1
    problems = [problem for e in evaluations for problem in check(e)]
    print(f"Evaluations recalculated: {len(evaluations)}")
    budgeted = [e for e in evaluations if e.token_budget is not None]
    if len(budgeted) > 1:
        rows, differences = check_compare(budgeted)
        problems += differences
        print(f"Compare rows checked: {rows}")
    for problem in problems:
        print(problem)
    print(f"Differences: {len(problems)}")
    return 1 if problems else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    raise SystemExit(main(sys.argv[1]))
