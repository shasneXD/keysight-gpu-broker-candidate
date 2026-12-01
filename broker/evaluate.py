"""Evaluate retrieval against separate JSONL relevance labels."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from .retrieval import FailureIndex


DATA_DIRECTORY = Path(__file__).resolve().parents[1] / "data"
CUTOFFS = (3, 5)


@dataclass(frozen=True)
class LabelledQuery:
    qid: str
    query: str
    expected_ids: tuple[str, ...]


def read_queries(path: Path) -> list[LabelledQuery]:
    queries = []
    seen = set()
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
                qid = row["qid"]
                query = row["query"]
                expected_ids = row["expected_ids"]
                if any(not isinstance(value, str) or not value.strip() for value in (qid, query)):
                    raise ValueError("qid and query must be nonempty strings")
                if not isinstance(expected_ids, list) or any(
                    not isinstance(value, str) or not value.strip() for value in expected_ids
                ):
                    raise ValueError("expected_ids must be a list of nonempty strings")
                if len(set(expected_ids)) != len(expected_ids):
                    raise ValueError("expected_ids contains duplicate IDs")
                if qid in seen:
                    raise ValueError(f"duplicate qid {qid!r}")
            except (KeyError, ValueError) as error:
                raise ValueError(f"{path}:{number}: {error}") from error
            seen.add(qid)
            queries.append(LabelledQuery(qid, query, tuple(expected_ids)))
    if not queries:
        raise ValueError(f"{path}: no labelled queries")
    return queries


def evaluate(index: FailureIndex, queries: list[LabelledQuery]) -> dict:
    """Score answerable queries with fixed denominators and count abstentions."""
    precision = {k: [] for k in CUTOFFS}
    no_match_correct = 0
    no_match_incorrect = 0
    details = []
    for item in queries:
        returned = [hit["id"] for hit in index.search(item.query, k=max(CUTOFFS))]
        expected = set(item.expected_ids)
        detail = {
            "qid": item.qid,
            "query": item.query,
            "expected_ids": list(item.expected_ids),
            "returned_ids": returned,
        }
        if expected:
            for k in CUTOFFS:
                value = len(expected.intersection(returned[:k])) / k
                detail[f"precision_at_{k}"] = value
                precision[k].append(value)
        else:
            detail["no_match_correct"] = not returned
            if returned:
                no_match_incorrect += 1
            else:
                no_match_correct += 1
        details.append(detail)

    return {
        "answerable_queries": len(precision[CUTOFFS[0]]),
        **{f"macro_precision_at_{k}": mean(scores) if scores else None for k, scores in precision.items()},
        "no_match": {
            "queries": no_match_correct + no_match_incorrect,
            "correctly_empty": no_match_correct,
            "incorrectly_nonempty": no_match_incorrect,
        },
        "queries": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DATA_DIRECTORY / "01b_failure_logs.jsonl")
    parser.add_argument("--queries", type=Path, default=DATA_DIRECTORY / "01c_retrieval_queries.jsonl")
    parser.add_argument("--mode", choices=("baseline", "normalized", "both"), default="both")
    arguments = parser.parse_args()
    modes = ("baseline", "normalized") if arguments.mode == "both" else (arguments.mode,)
    try:
        queries = read_queries(arguments.queries)
        metrics = {
            mode: evaluate(FailureIndex.from_jsonl(arguments.corpus, mode=mode), queries)
            for mode in modes
        }
    except (OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(json.dumps(metrics, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
