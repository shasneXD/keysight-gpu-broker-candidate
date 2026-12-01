"""Lexical search over past failure logs and their recorded resolutions."""

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

_WORD = re.compile(r"[^\W_]+")
_STOP_WORDS = frozenset(
    "a an and are at be been by did do does for from had has have how i in is it "
    "me my of on or our so that the their this to was we were what when where why "
    "will with would you your".split()
)
_GENERIC_WORDS = _STOP_WORDS | frozenset(
    "error errors fail failed fails failure failurelog fix issue job jobs log logs "
    "message out problem run running then while".split()
)
_ROUTINE_PREFIXES = (
    "debug env ",
    "debug heartbeat ok",
    "debug request headers:",
    "info epoch ",
    "info loaded config ",
    "info retrying",
    "info scheduler:",
    "warn deprecated flag ",
    "warn slow dataloader:",
)
_QUOTED_ROUTINE = re.compile(
    r"""(["'`])\s*(?:{}).*?\1""".format("|".join(map(re.escape, _ROUTINE_PREFIXES)))
)
_SCHEDULER_PLACEMENT = re.compile(
    r"\b(?:info\s+)?scheduler:\s*job\s+[\w.-]+\s+"
    r"(?:placed|scheduled)\s+on\s+node\s+[\w.-]+"
)
_ASCII_QUOTES = str.maketrans("‘’“”", "''\"\"")

# Recognize interchangeable wording for technical signals while retaining the
# original words. These patterns never produce corpus IDs or result groups.
_ALIASES = tuple(
    (term, re.compile(pattern))
    for term, pattern in (
        (
            "memory_limit",
            r"\b(?:oom(?:killed)?|out[ -]?of[ -]?(?:gpu[ -]+)?memory(?:error)?|"
            r"memory (?:exhausted|limit)|(?:insufficient|not enough) (?:gpu )?memory|"
            r"memory allocation fail\w*)\b",
        ),
        (
            "image_fetch",
            r"\b(?:image pull|pull(?:ing|ed)? (?:the |a |an )?(?:container )?image|"
            r"pull access denied|(?:download|fetch)\w* (?:the |a |an )?(?:container )?image|"
            r"(?:container )?registry (?:credentials?|auth\w*|login)|pull (?:secret|credentials?))\b",
        ),
        (
            "missing_path",
            r"\b(?:filenotfounderror|no such file or directory|"
            r"missing (?:file|path|directory|dataset|shard)|"
            r"(?:file|path|directory|dataset|shard) (?:is )?(?:missing|not found|does not exist))\b",
        ),
        (
            "access_denied",
            r"\b(?:permissionerror|permission denied|access denied|not permitted|"
            r"do(?:es)? not have (?:read )?(?:access|permission))\b",
        ),
        (
            "dataset_access",
            r"\b(?:(?:dataset|data file|parquet|shard)\b.{0,32}"
            r"\b(?:path|permissions?|unreadable|denied|missing|not found)|"
            r"(?:read|open|access|find)\w* (?:the |an? )?(?:training |input )?"
            r"(?:dataset|data files?|parquet|shards?|training data))\b",
        ),
        (
            "nonfinite",
            r"\b(?:non[ -]?finite|not finite|nan|inf|infinit(?:e|y)|not[ -]a[ -]number|"
            r"(?:loss|gradients?)\b.{0,24}\b(?:explod\w*|diverg\w*|overflow\w*)|"
            r"overflow\w* (?:in |of )?(?:loss|gradients?))\b",
        ),
        (
            "gpu_collective",
            r"\b(?:\w*nccl|all[ -]?reduce|collective operations?|"
            r"(?:synchroniz\w*|communicat\w*) (?:between|across) (?:the )?(?:gpus|ranks|workers))\b",
        ),
        (
            "full_disk",
            r"\b(?:no space left on device|(?:disk|storage|scratch)(?: space)? (?:is )?full|"
            r"disk usage at 100%|out of (?:disk|storage) space|"
            r"(?:disk|storage|scratch) (?:has )?(?:run|ran) out of space)\b",
        ),
        (
            "preemption",
            r"\b(?:preempt\w*|interruptible|spot (?:instance|node)|"
            r"reclaim\w*|node (?:was )?(?:taken back|marked lost))\b",
        ),
        (
            "expired_token",
            r"\b(?:(?:token|jwt|credential) (?:has |is |was )?expired|"
            r"expired (?:bearer |service |access )?(?:token|jwt))\b",
        ),
        (
            "gpu_library_compatibility",
            r"\b(?:libcudnn|cublas\w*|undefined symbol|shared object file|"
            r"(?:driver|cuda|framework) (?:version )?(?:mismatch|incompatib\w*|too old)|"
            r"requires cuda|(?:nvidia |gpu )?driver.{0,20}too old)\b",
        ),
    )
)

# Two cues must occur in the same sentence or log line. A component name
# alone does not indicate that it caused the failure.
_CUE_PAIRS = tuple(
    (term, re.compile(context), re.compile(symptom))
    for term, context, symptom in (
        (
            "memory_limit",
            r"\b(?:accelerators?|cuda|device memory|gpus?|graphics cards?|video memory|vram)\b",
            r"\b(?:(?:cannot|can't|couldn't|could not|unable to|failed to) "
            r"(?:allocate|reserve|fit|hold)|(?:too big|too large) to fit|"
            r"(?:no|not enough|too little|needs? more) (?:free |remaining )?"
            r"(?:room|memory|capacity|bytes)|(?:allocat\w*|reserv\w*)\b.{0,24}"
            r"\b(?:fail\w*|reject\w*|denied))\b",
        ),
        (
            "dataset_access",
            r"\b(?:data sets?|datasets?|data partitions?|parquet|shards?|training data|"
            r"input (?:files?|data|folders?|director(?:y|ies))|"
            r"(?:mounted|shared) (?:input |data )?(?:files?|folders?|director(?:y|ies)|volumes?))\b",
            r"\b(?:(?:cannot|can't|couldn't|could not|unable to|failed to) "
            r"(?:access|find|load|locate|open|reach|read|see)|missing|inaccessible|"
            r"unreadable|permission denied|access (?:denied|refused))\b",
        ),
        (
            "nonfinite",
            r"\b(?:loss(?:es)?|objectives?|gradients?|cost function|optimization metric)\b",
            r"\b(?:blew up|blow\w* up|shot up|unbounded|skyrocket\w*|spik\w*|"
            r"without (?:bound|limit)|out of control|off the scale|"
            r"(?:jumps?|jumped) (?:sharply|orders? of magnitude))\b",
        ),
        (
            "full_disk",
            r"\b(?:disks?|scratch|storage|staging (?:area|disk|drive|volume)|"
            r"temp(?:orary)? (?:space|storage|drive|disk|volume|folder))\b",
            r"\b(?:fill\w* up|filled to capacity|ran out of (?:space|room)|no (?:space|room) left|"
            r"capacity exhausted|(?:out|short) of (?:space|room|bytes))\b",
        ),
        (
            "gpu_library_compatibility",
            r"\b(?:cuda|cudnn|cublas|torch|nvidia|gpus?|shared librar\w*|"
            r"(?:dynamic|runtime) linker)\b",
            r"\b(?:(?:cannot|can't|couldn't|could not|unable to|failed to) "
            r"(?:load|import|resolve|link|open)|(?:missing|unresolved|incompatible) "
            r"(?:symbols?|librar\w*|modules?|dependenc\w*))\b",
        ),
    )
)
_CLAUSE_BOUNDARY = re.compile(r"[\n!?;]+|(?<=[a-z])\.\s+")
_CONTEXT_WORDS = frozenset("api data gpu model node system training worker".split())

# Cosine values are similarities, not probabilities. Require direct evidence
# before applying the weaker related-resolution score.
_MIN_SIMILARITY = 0.22
_MIN_SCORE_FRACTION = 0.35
_RELATED_RESOLUTION_WEIGHT = 0.85
_CONCEPT_PREFIX = "concept:"
# A diagnostic phrase is stronger evidence than a single incidental token.
_CONCEPT_WEIGHT = 2.0


@dataclass(frozen=True)
class _Failure:
    id: str
    team: str
    log: str
    resolution: str | None


def _read_failures(path: str | Path) -> list[_Failure]:
    failures = []
    seen = set()
    with Path(path).open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                failure_id, team, log, resolution = (
                    data[key] for key in ("id", "team", "log", "resolution")
                )
                if any(
                    not isinstance(value, str) or not value.strip()
                    for value in (failure_id, team, log)
                ):
                    raise ValueError("id, team and log must be nonempty strings")
                if resolution is not None and not isinstance(resolution, str):
                    raise ValueError("resolution must be a string or null")
                if failure_id in seen:
                    raise ValueError(f"Duplicate ID {failure_id!r}")
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            seen.add(failure_id)
            failures.append(_Failure(
                failure_id, team, log,
                resolution if resolution and resolution.strip() else None,
            ))
    return failures


def _tokens(text: str, *, normalized: bool) -> Counter:
    text = text.casefold()
    if not normalized:
        return Counter(word for word in _WORD.findall(text) if word not in _STOP_WORDS)

    text = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith(_ROUTINE_PREFIXES)
    ).translate(_ASCII_QUOTES)
    text = _QUOTED_ROUTINE.sub(" ", text)
    text = _SCHEDULER_PLACEMENT.sub(" ", text)
    words = Counter(word for word in _WORD.findall(text) if word not in _GENERIC_WORDS)
    concepts = {term for term, pattern in _ALIASES if pattern.search(text)}
    clauses = _CLAUSE_BOUNDARY.split(text)
    concepts.update(
        term for term, context, symptom in _CUE_PAIRS
        if any(context.search(clause) and symptom.search(clause) for clause in clauses)
    )
    words.update(_CONCEPT_PREFIX + term for term in sorted(concepts))
    return words


def _vector(counts: Counter, idf: dict[str, float], *, unknown_idf: float) -> dict[str, float]:
    weights = {
        term: (
            (1 + math.log(count))
            * idf.get(term, unknown_idf)
            * (_CONCEPT_WEIGHT if term.startswith(_CONCEPT_PREFIX) else 1.0)
        )
        for term, count in counts.items()
        if term in idf or unknown_idf
    }
    norm = math.sqrt(math.fsum(weight * weight for weight in weights.values()))
    return {term: weight / norm for term, weight in weights.items()}


def _has_direct_evidence(query_terms: set[str], document: dict[str, float]) -> bool:
    shared = query_terms.intersection(document)
    if any(term.startswith(_CONCEPT_PREFIX) for term in shared):
        return True
    meaningful = {term for term in shared - _CONTEXT_WORDS if not term.isdecimal()}
    # Keep deliberate one-word keyword lookups, and reject one accidental
    # overlap in a longer question.
    return len(meaningful) >= min(2, len(query_terms))


class FailureIndex:
    """An in-memory TF-IDF index suitable for a small corpus.

    Baseline mode uses word-based TF-IDF cosine similarity. Normalized mode
    removes known routine log lines and recognizes diagnostic wording.
    Records need direct evidence or share a recorded resolution with one that does.
    """

    def __init__(self, failures: list[_Failure], *, mode: str = "normalized"):
        if mode not in {"baseline", "normalized"}:
            raise ValueError("mode must be baseline or normalized")
        self._failures = tuple(failures)
        self._normalized = mode == "normalized"
        counts = [
            _tokens(f"{failure.log}\n{failure.resolution or ''}", normalized=self._normalized)
            for failure in self._failures
        ]
        document_frequency = Counter(term for row in counts for term in row)
        self._idf = {
            term: 1 + math.log((1 + len(counts)) / (1 + frequency))
            for term, frequency in document_frequency.items()
        }
        self._vectors = tuple(_vector(row, self._idf, unknown_idf=0) for row in counts)
        self._resolution_groups = tuple(
            failure.resolution.strip().casefold() if failure.resolution else None
            for failure in self._failures
        )

    @classmethod
    def from_jsonl(cls, path: str | Path, *, mode: str = "normalized") -> "FailureIndex":
        return cls(_read_failures(path), mode=mode)

    def search(self, query: str, *, k: int = 5) -> list[dict]:
        if not isinstance(query, str):
            raise ValueError("query must be a string")
        if type(k) is not int or not 1 <= k <= 20:
            raise ValueError("k must be an integer between 1 and 20")

        query_counts = _tokens(query, normalized=self._normalized)
        query_terms = set(query_counts)
        unknown_idf = 0.0
        if self._normalized:
            known_concept = any(
                term.startswith(_CONCEPT_PREFIX) and term in self._idf for term in query_terms
            )
            # Conversational detail adds little when a specific known symptom is present.
            unknown_idf = 0.25 if known_concept else 1.0
        query_vector = _vector(query_counts, self._idf, unknown_idf=unknown_idf)
        if not query_vector:
            return []
        scores = [
            min(1.0, math.fsum(weight * vector.get(term, 0.0)
                               for term, weight in query_vector.items()))
            for vector in self._vectors
        ]
        minimum = 0.0
        if self._normalized:
            scores = [
                score if _has_direct_evidence(query_terms, vector) else 0.0
                for score, vector in zip(scores, self._vectors)
            ]
            best = max(scores, default=0.0)
            if best < _MIN_SIMILARITY:
                return []
            minimum = _MIN_SCORE_FRACTION * best
            scores = self._include_related_resolutions(scores)

        ranked = sorted(
            (i for i, score in enumerate(scores) if score > minimum),
            key=lambda i: (-scores[i], self._failures[i].id),
        )
        return [
            {
                "id": self._failures[i].id,
                "team": self._failures[i].team,
                "log": self._failures[i].log,
                "resolution": self._failures[i].resolution,
                "score": scores[i],
            }
            for i in ranked[:k]
        ]

    def _include_related_resolutions(self, scores: list[float]) -> list[float]:
        group_best: dict[str, float] = {}
        for group, score in zip(self._resolution_groups, scores):
            if group:
                group_best[group] = max(score, group_best.get(group, 0.0))
        return [
            max(score, _RELATED_RESOLUTION_WEIGHT * group_best[group]) if group else score
            for group, score in zip(self._resolution_groups, scores)
        ]
