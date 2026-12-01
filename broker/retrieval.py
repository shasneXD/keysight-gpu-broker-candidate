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

# A cue group lists interchangeable words or short phrases. Every group in
# one rule must be represented within the same token window. The rules map
# wording to concepts and never name a result, team, or fixture.
_CUE_RULES = tuple(
    (concept, tuple(frozenset(group.split("|")) for group in groups))
    for concept, *groups in (
        (
            "memory_limit",
            "memory|vram|ram|framebuffer|gigabytes|memory budget|memory footprint",
            "ran short|ran low|used up|filled up|depleted|exhausted|insufficient|"
            "couldn't fit|can't hold|not enough|need more|needs more|allocation failed|"
            "no remaining room|hit the limit|capped|would not fit|too big|too large",
        ),
        (
            "memory_limit",
            "accelerator|accelerators|cuda|gpu|gpus|graphics card|graphics cards",
            "allocate|allocating|allocation|reserve|fit|hold|room|capacity|tensor|tensors",
            "can't|cannot|couldn't|could not|unable|failed|rejected|denied|"
            "too big|too large|no room|not enough|too little|needs more|no remaining room",
        ),
        (
            "dataset_access",
            "dataset|datasets|data set|training data|data partition|parquet|shard|shards|"
            "input file|input files|input folder|input directory|shared folder|mounted input",
            "missing|absent|vanished|inaccessible|unreadable|denied|refused|not found|"
            "no access|no permission|does not exist|doesn't exist|not available|"
            "can't|cannot|couldn't|unable to|failed to",
        ),
        (
            "dataset_access",
            "file|files|folder|directory|mount|volume|share|path",
            "read|reading|open|opening|locate|find|see|access|load",
            "missing|absent|unreadable|inaccessible|denied|refused|"
            "can't|cannot|couldn't|could not|unable to|no such",
        ),
        (
            "nonfinite",
            "loss|losses|objective|objectives|gradient|gradients|cost function|"
            "optimization metric|derivative|derivatives|optimizer",
            "blew up|blows up|shot up|shoots up|unbounded|skyrocketed|skyrocketing|"
            "spiked|spiking|surged|ballooned|spiraled|spiralling|spiraling|exploded|"
            "diverged|without bound|without limit|out of control|off the scale|"
            "off the chart|through the roof|keeps climbing|keeps increasing|"
            "never settles|absurd values|huge numbers|orders of magnitude",
        ),
        (
            "nonfinite",
            "measure|measurement|score|value|values|number|numbers|error",
            "minimise|minimize|optimise|optimize|fitting|learning|training",
            "shoots up|shot up|surged|soared|spiking|skyrocketing|"
            "without bound|keeps climbing|keeps increasing|never settles|through the roof",
        ),
        (
            "gpu_collective",
            "worker|workers|rank|ranks|peer|peers|replica|replicas|machines|"
            "gpus|devices|distributed|parallel|participants|processes",
            "collective|barrier|reduce|sync|synchronize|synchronise|communicate|"
            "talking|exchange|exchange results|rendezvous|same step|waiting for|"
            "wait for|reply|respond|reach|gather|everyone",
            "timeout|timed out|hang|hangs|hung|stuck|stalled|stalling|forever|"
            "indefinitely|blocked|abort|aborted|can't|cannot|never|"
            "no response|lost connection|dropped|frozen|stopped",
        ),
        (
            "full_disk",
            "disk|disks|drive|drives|volume|storage|scratch|staging|filesystem|"
            "cache|temp folder|temporary folder|output directory",
            "fills up|filled up|filling up|filled to capacity|packed|ran out|"
            "no space|no room|not enough space|not enough room|no free blocks|"
            "short of space|out of space|space ran out|room ran out|"
            "capacity exhausted|storage exhausted",
        ),
        (
            "full_disk",
            "checkpoint|checkpoints|archive|artifacts|output|logs",
            "write|writing|save|saving|export|copy|serialize|record",
            "no space|no room|nowhere|not enough space|not enough room|out of space|"
            "no free blocks|not a byte left|won't fit",
        ),
        (
            "image_fetch",
            "registry|container|containers|docker|image tag|image layers|artifact repository",
            "pull|fetch|download|retrieve|acquire|get image|bring down|login|authenticate|"
            "credentials|permission|access|401|403",
            "denied|refused|forbidden|unauthorized|expired|rejected|"
            "can't|cannot|couldn't|unable|failed|not permitted",
        ),
        (
            "gpu_library_compatibility",
            "cuda|cudnn|cublas|torch|nvidia|runtime|toolkit|driver|"
            "linker|framework|shared library|shared libraries|native extension",
            "incompatible|incompatibility|mismatch|different release|doesn't match|"
            "does not match|not supported|unsupported|outdated|too old|"
            "wrong version|needs newer|requires newer|missing symbol|unresolved symbol|"
            "can't load|cannot load|can't import|cannot import|fails to load",
        ),
        (
            "gpu_library_compatibility",
            "runtime|linker|framework|driver|library|libraries|plugin|"
            "extension|dependency|dependencies|binary|module",
            "load|import|resolve|link|symbol|init|initialize|initialise|dependency",
            "missing|unresolved|incompatible|rejected|can't|cannot|couldn't|"
            "could not|failed|unable|won't|not found",
        ),
        (
            "preemption",
            "spot|interruptible|discounted|spare capacity|borrowed|cheaper",
            "node|machine|instance|worker|compute|capacity",
            "withdrawn|taken|reclaimed|recycled|evicted|lost|terminated|revoked|"
            "disappeared|shut down|pulled back|received notice",
        ),
        (
            "expired_token",
            "token|jwt|bearer|credential|credentials|authorization header|session key",
            "expired|expiration|expiry|timed out|past its lifetime|"
            "no longer valid|needs renewing|needs renewal|been invalidated",
        ),
    )
)
_CUE_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)?")
_CUE_WINDOW = 32
_CUE_STEP = 16
_CUE_PHRASE_SIZE = 4
_CONTEXT_WORDS = frozenset("api data gpu model node system training worker".split())

# Cosine values are similarities, not probabilities. Require direct evidence
# before applying the weaker related-resolution score.
_MIN_SIMILARITY = 0.22
_MIN_SCORE_FRACTION = 0.35
_RELATED_RESOLUTION_WEIGHT = 0.85
_CONCEPT_PREFIX = "concept:"
# A diagnostic phrase is stronger evidence than a single incidental token.
_CONCEPT_WEIGHT = 2.0
_CONCEPT_FLOOR = 0.38
_CONCEPT_SCORE_WEIGHT = 0.25
_DIAGNOSTIC_CONCEPTS = frozenset(concept for concept, _ in _CUE_RULES)
_HIGH_CONFIDENCE_TAGS = frozenset(_CONCEPT_PREFIX + concept for concept in _DIAGNOSTIC_CONCEPTS)
_AMBIGUITY_CLAUSE = re.compile(
    r"[\n;!?]+|(?<=[a-z0-9])\.\s+|\b(?:and|or|but|versus|vs\.?|alternatively|plus|also|then|while)\b"
)
_OPTIONAL_ARTICLE = re.compile(r"\b(of|on|in|at|to|for|from|with|across|between)\s+(?:the|an?)\s+")
_RULED_OUT = re.compile(r"\b(?:not|no sign of|ruled out|without)\s+(?:(?:the|an?)\s+)?$")
_AMBIGUITY_MIN_SCORE = 0.40
_AMBIGUITY_MIN_RATIO = 0.80


@dataclass(frozen=True)
class _Failure:
    id: str
    team: str
    log: str
    resolution: str | None


@dataclass(frozen=True)
class _Alternative:
    index: int
    group: str
    signal: str
    score: float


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


def _cue_concepts(text: str) -> set[str]:
    words = _CUE_WORD.findall(text)
    concepts = set()
    for start in range(0, len(words), _CUE_STEP):
        window = words[start:start + _CUE_WINDOW]
        vocabulary = set(window)
        vocabulary.update(
            " ".join(window[index:index + size])
            for size in range(2, _CUE_PHRASE_SIZE + 1)
            for index in range(len(window) - size + 1)
        )
        concepts.update(
            concept for concept, groups in _CUE_RULES
            if all(vocabulary.intersection(group) for group in groups)
        )
    return concepts


def _clean_log(text: str) -> str:
    text = "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith(_ROUTINE_PREFIXES)
    ).translate(_ASCII_QUOTES)
    text = _QUOTED_ROUTINE.sub(" ", text)
    return _SCHEDULER_PLACEMENT.sub(" ", text)


def _tokens(text: str, *, normalized: bool) -> Counter:
    text = text.casefold()
    if not normalized:
        return Counter(word for word in _WORD.findall(text) if word not in _STOP_WORDS)

    text = _clean_log(text)
    words = Counter(word for word in _WORD.findall(text) if word not in _GENERIC_WORDS)
    concepts = {term for term, pattern in _ALIASES if pattern.search(text)}
    # Direct diagnostic language takes precedence over incidental terms in the
    # surrounding context. Try composed cues when there is no direct diagnosis.
    if concepts.isdisjoint(_DIAGNOSTIC_CONCEPTS):
        concepts.update(_cue_concepts(text))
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


def _evidence_score(terms: set[str], document: dict[str, float], cosine: float) -> float:
    shared = terms.intersection(document)
    if shared.intersection(_HIGH_CONFIDENCE_TAGS):
        return max(cosine, _CONCEPT_FLOOR + _CONCEPT_SCORE_WEIGHT * cosine)
    if any(term.startswith(_CONCEPT_PREFIX) for term in shared):
        return cosine
    meaningful = {term for term in shared - _CONTEXT_WORDS if not term.isdecimal()}
    # Keep deliberate one-word keyword lookups, and reject one accidental
    # overlap in a longer question.
    return cosine if len(meaningful) >= min(2, len(terms)) else 0.0


def _cosine(query: dict[str, float], document: dict[str, float]) -> float:
    return min(1.0, math.fsum(weight * document.get(term, 0.0) for term, weight in query.items()))


def _ambiguity_tags(clause: str) -> set[str]:
    alias_text = _OPTIONAL_ARTICLE.sub(r"\1 ", clause)
    aliases = [
        (term, match)
        for term, pattern in _ALIASES if term in _DIAGNOSTIC_CONCEPTS
        for match in pattern.finditer(alias_text)
    ]
    if aliases:
        return {
            _CONCEPT_PREFIX + term
            for term, match in aliases
            if not _RULED_OUT.search(alias_text[max(0, match.start() - 24):match.start()])
        }
    inferred = _cue_concepts(clause)
    # An inferred reading can indicate an independent interpretation when
    # its clause points at one cause, even if another clause has an exact alias.
    return {_CONCEPT_PREFIX + term for term in inferred} if len(inferred) == 1 else set()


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
        # A diagnostic cue can come from either field. The ambiguity path
        # does not infer a new cause by joining two independent fields.
        self._ambiguity_support = (
            tuple(
                frozenset(
                    tag
                    for field in (failure.log, failure.resolution or "")
                    for tag in _tokens(field, normalized=True)
                    if tag in _HIGH_CONFIDENCE_TAGS
                )
                for failure in self._failures
            )
            if self._normalized else ()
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
        scores = [_cosine(query_vector, vector) for vector in self._vectors]
        minimum = 0.0
        if self._normalized:
            scores = [
                _evidence_score(query_terms, vector, score)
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
        return [self._hit(i, scores[i]) for i in ranked[:k]]

    def retrieve(self, query: str, *, k: int = 5) -> dict:
        """Return ordinary hits and, when supported, two alternative remedies."""
        response = {"results": self.search(query, k=k)}
        if self._normalized:
            alternatives = self._ambiguity_alternatives(query)
            if alternatives:
                response["ambiguity"] = {"alternatives": alternatives}
        return response

    def _hit(self, index: int, score: float) -> dict:
        failure = self._failures[index]
        return {
            "id": failure.id,
            "team": failure.team,
            "log": failure.log,
            "resolution": failure.resolution,
            "score": score,
        }

    def _ambiguity_alternatives(self, query: str) -> list[dict]:
        # Identical raw observations can support distinct recorded remedies
        # equally. Their remedies must not influence similarity in this case.
        exact = query.strip().casefold()
        exact_groups: dict[str, int] = {}
        for index, (failure, group) in enumerate(zip(self._failures, self._resolution_groups)):
            if group and failure.log.strip().casefold() == exact:
                existing = exact_groups.get(group)
                if existing is None or failure.id < self._failures[existing].id:
                    exact_groups[group] = index
        cleaned = _clean_log(query.casefold())
        if len(exact_groups) >= 2:
            meaningful = set(_WORD.findall(cleaned)) - _GENERIC_WORDS - _CONTEXT_WORDS
            if len({term for term in meaningful if not term.isdecimal()}) >= 2 or _ambiguity_tags(cleaned):
                matches = sorted(exact_groups.values(), key=lambda i: self._failures[i].id)
                return [self._hit(index, 1.0) for index in matches[:2]]

        clauses = _AMBIGUITY_CLAUSE.split(cleaned)
        signals = [(clause, _ambiguity_tags(clause)) for clause in clauses]
        if len({tag for _, tags in signals for tag in tags if tag in self._idf}) < 2:
            return []

        candidates = []
        for clause, tags in signals:
            if not tags:
                continue
            counts = Counter(word for word in _WORD.findall(clause) if word not in _GENERIC_WORDS)
            counts.update(tags)
            query_vector = _vector(counts, self._idf, unknown_idf=0.25)
            records = zip(self._vectors, self._resolution_groups, self._ambiguity_support)
            for index, (document, group, supported_tags) in enumerate(records):
                shared_tags = tags.intersection(document, supported_tags)
                if not group or not shared_tags:
                    continue
                shared_score = _cosine(query_vector, document)
                direct = max(shared_score, _CONCEPT_FLOOR + _CONCEPT_SCORE_WEIGHT * shared_score)
                if direct >= _AMBIGUITY_MIN_SCORE:
                    candidates.extend(
                        _Alternative(index, group, signal, direct) for signal in sorted(shared_tags)
                    )

        # Compare direct representatives before transfer can magnify a group.
        if not candidates:
            return []
        candidates.sort(key=lambda row: (-row.score, self._failures[row.index].id, row.signal))
        first = candidates[0]
        for other in candidates[1:]:
            if other.score < _AMBIGUITY_MIN_RATIO * first.score:
                break
            if first.group != other.group and first.signal != other.signal:
                return [self._hit(item.index, item.score) for item in (first, other)]
        return []

    def _include_related_resolutions(self, scores: list[float]) -> list[float]:
        group_best: dict[str, float] = {}
        for group, score in zip(self._resolution_groups, scores):
            if group:
                group_best[group] = max(score, group_best.get(group, 0.0))
        return [
            max(score, _RELATED_RESOLUTION_WEIGHT * group_best[group]) if group else score
            for group, score in zip(self._resolution_groups, scores)
        ]
