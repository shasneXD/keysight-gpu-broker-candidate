"""Run the independently authored probes against the frozen retrieval mode."""

import argparse
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from .evaluate import DATA_DIRECTORY
from .retrieval import FailureIndex


GROUP_COUNTS = {"paraphrase": 1, "ambiguous": 2, "irrelevant": 0}


def read_probes(path: Path) -> list[dict]:
    probes = []
    qids = set()
    with path.open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                probe = json.loads(line)
                qid, kind, query, groups = (probe[key] for key in ("qid", "kind", "query", "cause_groups"))
                if not isinstance(qid, str) or not qid.strip() or qid in qids:
                    raise ValueError("qid must be unique and nonempty")
                if not isinstance(query, str) or not query.strip():
                    raise ValueError("query must be nonempty")
                if not isinstance(groups, list) or len(groups) != GROUP_COUNTS[kind]:
                    raise ValueError(f"Expected {GROUP_COUNTS[kind]} cause groups")
                if any(not isinstance(group, list) or not group or any(
                    not isinstance(item, str) or not item.strip() for item in group
                ) for group in groups):
                    raise ValueError("Each cause group needs at least one ID")
                all_ids = [item for group in groups for item in group]
                if len(all_ids) != len(set(all_ids)):
                    raise ValueError("Cause groups must have distinct IDs")
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{number}: {error}") from error
            qids.add(qid)
            probes.append(probe)
    if probes and set(GROUP_COUNTS) == {probe["kind"] for probe in probes}:
        return probes
    raise ValueError("Probes must cover paraphrase, ambiguity, and irrelevance")


def evaluate_probes(index: FailureIndex, probes: list[dict]) -> dict:
    details = []
    paraphrase = []
    ambiguous = Counter()
    irrelevant = Counter()
    for probe in probes:
        returned = [hit["id"] for hit in index.search(probe["query"], k=5)]
        groups = [set(group) for group in probe["cause_groups"]]
        groups_hit = sum(bool(group.intersection(returned)) for group in groups)
        detail = {**probe, "returned_ids": returned, "cause_groups_hit": groups_hit}
        if probe["kind"] == "paraphrase":
            for k in (3, 5):
                detail[f"precision_at_{k}"] = len(groups[0].intersection(returned[:k])) / k
            paraphrase.append(detail)
        elif probe["kind"] == "ambiguous":
            outcomes = {0: "no_cause_group", 1: "one_cause_group", 2: "both_cause_groups"}
            detail["result"] = outcomes[groups_hit] if returned else "abstained"
            ambiguous[detail["result"]] += 1
        else:
            detail["result"] = "incorrectly_nonempty" if returned else "correctly_empty"
            irrelevant[detail["result"]] += 1
        details.append(detail)

    return {
        "paraphrase": {
            "queries": len(paraphrase),
            "queries_with_a_relevant_hit": sum(bool(item["cause_groups_hit"]) for item in paraphrase),
            "macro_precision_at_3": mean(item["precision_at_3"] for item in paraphrase),
            "macro_precision_at_5": mean(item["precision_at_5"] for item in paraphrase),
        },
        "ambiguous": {
            "queries": sum(ambiguous.values()),
            **{key: ambiguous[key] for key in (
                "both_cause_groups", "one_cause_group", "no_cause_group", "abstained",
            )},
        },
        "irrelevant": {
            "queries": sum(irrelevant.values()),
            "correctly_empty": irrelevant["correctly_empty"],
            "incorrectly_nonempty": irrelevant["incorrectly_nonempty"],
        },
        "cases": details,
    }


def evaluate_ambiguity(index: FailureIndex, probes: list[dict]) -> dict:
    counts = {kind: Counter() for kind in GROUP_COUNTS}
    details = []
    for probe in probes:
        response = index.retrieve(probe["query"], k=5)
        alternatives = response.get("ambiguity", {}).get("alternatives", [])
        representatives = {hit["id"] for hit in alternatives}
        groups_hit = sum(bool(representatives.intersection(group)) for group in probe["cause_groups"])
        score = counts[probe["kind"]]
        score["queries"] += 1
        if alternatives:
            score["flagged"] += 1
            if probe["kind"] == "ambiguous":
                score[("neither_group", "one_group", "both_groups")[groups_hit]] += 1
        details.append({
            "qid": probe["qid"],
            "kind": probe["kind"],
            "evidence": probe.get("evidence"),
            "alternative_ids": sorted(representatives),
            "cause_groups_hit": groups_hit,
        })
    summaries = {
        kind: {"queries": tally["queries"], "flagged": tally["flagged"]}
        for kind, tally in counts.items()
    }
    for outcome in ("both_groups", "one_group", "neither_group"):
        summaries["ambiguous"][outcome] = counts["ambiguous"][outcome]
    return {**summaries, "cases": details}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DATA_DIRECTORY / "01b_failure_logs.jsonl")
    parser.add_argument("--probes", type=Path, default=DATA_DIRECTORY / "final_retrieval_probes.jsonl")
    parser.add_argument("--check-ambiguity", action="store_true", help="Score API ambiguity alternatives")
    arguments = parser.parse_args()
    try:
        index = FailureIndex.from_jsonl(arguments.corpus, mode="normalized")
        probes = read_probes(arguments.probes)
        report = evaluate_probes(index, probes)
        if arguments.check_ambiguity:
            report["ambiguity_responses"] = evaluate_ambiguity(index, probes)
    except (OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
