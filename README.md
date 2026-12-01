# Shared GPU Job Broker

A local HTTP service and deterministic simulator for the fictional Northwind Labs GPU pool. It uses Python 3.10+ and the standard library.

## Experimental scheduling modes

Create a new state file per mode. The chosen mode persists on restart.

```sh
python3 -m broker.api --db balanced.sqlite3 --scheduling-policy balanced
python3 -m broker.api --db latency.sqlite3 --scheduling-policy latency-first
```

- **Balanced** uses shared best-fit placement by default. Queue priority gains half a level per hour of waiting. Lower lifetime team GPU usage and then FIFO break equal scores.
- **Latency-first** orders starts by strict priority and FIFO and runs at most one job per node at a time. Each queued job that claims capacity on a booting node consumes the entire node for that scheduling pass.
- Both modes charge empty-node idle after work to the most recent occupants in proportion to their GPU counts. Boot, minimum-charge top-ups, and unused active capacity remain shared. The provider in this experiment supplies on-demand nodes only. Interruptible launches and reclaim recovery are pending.

### Results on this branch

The scheduling checks cover priority aging, lifetime GPU usage as a tie-breaker, FIFO within priority, dedicated nodes across restart, and idle cost attribution. The full suite passed **72 of 72 tests** on Python 3.14.7.

Both modes use the same normalized lexical ranker. It filters routine log lines, recognizes diagnostic concepts, and returns historical failures with their recorded resolutions. Run the supplied evaluation from the checkout root.

```sh
python3 -B -m broker.evaluate --mode normalized
```

| Supplied queries | Result |
|---|---:|
| Macro P@3 across 18 answerable queries | **1.00** |
| Macro P@5 across 18 answerable queries | **1.00** |
| Correctly empty responses on the six no-match queries | **6/6** |

## Why I kept the five-minute idle timeout

Extending the idle timeout to 15 minutes raised spend from **$3,059.77** to **$3,184.81**, an extra **$125.04 (4.09%)**. NLP benefited most at the 99th percentile, where its wait fell from **1,365 to 479 seconds**. Speech and Platform p95 waits rose. I kept five minutes because the longer timeout bought mixed wait-time gains at a higher cost.

Reproduce both policies with `python3 -B -m broker.replay data/01a_trace.csv`. See the [per-team wait percentiles](#trace-replay).

I kept the shared scheduler as the default. On the same 492 jobs and three provider seeds, the new packing policies left shared utilization effectively flat. Queue-aware sizing improved isolated high-priority waits, but every isolated policy missed the 10-minute p95 target. See the [packing and reservation replay](#packing-and-reservation-replay).

## Verify from a clean checkout

For a bundle handoff, start with `git clone /path/to/submission.bundle reviewer-run`. Run these commands from the checkout root.

```sh
python3 -B -m unittest discover -s tests -v
python3 -B -m broker.replay data/01a_trace.csv
python3 -B -m broker.evaluate --mode both
python3 -B -m broker.probes --probes data/final_retrieval_probes.jsonl
python3 -B -m broker.probes --check-ambiguity --probes data/final_ambiguity_probes.jsonl
```

| Area | What to look for |
|---|---|
| [Broker and HTTP](#scheduling-and-persistence) | Tests cover duplicate submission, failure recovery, GPU placement and the cap, cancellation, per-placement fairness, and identical billing and state when clock advances are split across restarts. |
| [Billing and trace replay](#trace-replay) | 492 valid jobs and two rejected rows, with wait percentiles per team. Provider spend is $3,059.77 with 5-minute idle and $3,184.81 with 15-minute idle. |
| [Packing and wait guardrail](#packing-and-reservation-replay) | 24 matched runs compare queue-aware sizing and reserved backfill across shared and isolated pools. The report gives utilization, spend, each team's p95, and the high-priority guardrail result for every seed. |
| [Supplied retrieval evaluation](#failure-log-retrieval) | Precision@3 and @5 are both 1.0000 on the 18 answerable development queries. All six supplied no-match queries return empty. A raw-input check covers all 59 corpus records and the three unknown resolutions. |
| [Independent retrieval checks](#final-check-of-ambiguity-alternatives) | The full response covers both plausible causes in 4 of 7 fresh ambiguous cases. The ranked results alone cover both in 2 of 7. |

## Run it locally

Start the API from the checkout root.

```sh
python3 -m broker.api --db broker.sqlite3
```

The API listens on `127.0.0.1:8000` by default. Use `--port` to select another port. Simulated time starts at zero and advances on request. Restart with the same database path to resume the clock, jobs, nodes, and costs. Use `--idle-seconds` or `--start-at` when creating a new database to set its idle threshold or initial simulated second.

```sh
curl -fsS http://127.0.0.1:8000/jobs \
  -H 'Content-Type: application/json' \
  -d '{"client_key":"vision-1","team":"vision","gpus":2,"estimated_seconds":180,"priority":"normal"}'
curl -fsS http://127.0.0.1:8000/clock/advance \
  -H 'Content-Type: application/json' -d '{"to":1200}'
curl -fsS http://127.0.0.1:8000/jobs/j000001
curl -fsS 'http://127.0.0.1:8000/cost?start=0&end=1200'
```

The example uses a fresh database. Use the returned job ID when sharing or reusing a database.

| Method and path | Input and result |
|---|---|
| `POST /jobs` | JSON with `team`, `gpus` (1, 2, 4, or 8), positive integer `estimated_seconds`, globally unique `client_key`, and optional `priority` (low, normal, or high). Returns the job and ID. A repeat with the same fields returns the current job. |
| `GET /jobs/{id}` | Returns the current job. |
| `POST /jobs/{id}/cancel` | Cancels a queued or running job and returns it. Repeating a successful cancellation returns the same job. |
| `POST /jobs/{id}/complete` | Completes a running job with JSON containing optional `outcome` (`succeeded` by default or `failed`). |
| `GET /queue` | Returns queued jobs in current priority and fairness order. Placement also depends on node availability and the configured policy. |
| `GET /nodes` | Returns observed node state with ID, node type, status, launch time, idle-since time, and end time. A boot failure becomes visible at its simulated provider report time. |
| `GET /cost?start=SECONDS&end=SECONDS` | Returns per-team GPU-hours and charge, provider spend and its breakdown, and shared overhead split by source for the requested window. |
| `GET /clock` | Returns the current simulated second as `now`. |
| `POST /clock/advance` | Advances to absolute simulated second `to` from the JSON body and returns the clock. |
| `POST /retrieve` | Accepts a raw failure log or a question as JSON `query` and optional integer `k` (1–20, default 5). Returns ranked historical failures with `id`, `team`, `log`, `resolution`, and `score`. When two distinct recorded remedies have comparable direct evidence, it adds one representative for each under `ambiguity.alternatives`. |

Success responses use HTTP 200. Invalid fields return 400, unknown jobs or routes return 404, and an idempotency conflict or invalid job transition returns 409. JSON requests without a length, over 1 MiB, or with another media type return 411, 413, or 415 respectively.

## Scheduling and persistence

- A job needs its entire GPU allocation on one node. The broker packs ready nodes by tightest fit, accounts for available GPUs on nodes still booting, and launches the smallest suitable node when neither fits. Booting nodes count against the 10-node cap.
- At each scheduling event, the queue is sorted by priority, least GPUs currently running for the team, shortest estimated duration, then arrival order. After a job starts, the broker updates that team's running GPU count and reorders the remaining candidates. The broker can backfill jobs that fit when an earlier job is blocked. Running jobs finish or release capacity on cancellation. The policy favors urgent work and gives less-loaded teams a chance within a priority, but sustained higher-priority or shorter work can increase waits for other jobs.
- The seeded fake provider models 4–8 minute boot delays, 30-minute capacity-outage blocks, and a 3% probability of accepted launches that report failure after 15 minutes. The broker retries rejected launches after 60 simulated seconds. An idle ready node is released once its idle time exceeds the configured threshold, five minutes by default.
- SQLite serializes each mutation of the clock and domain state in one transaction. Retaining all finished jobs and nodes makes the billing report reproducible after restart. The single snapshot keeps consistency simple for this trace size; its read and write cost grows with history.
- The default can share a node across teams in this synthetic exercise. The optional team-isolation policy assigns a node to one team for its lifetime.

## Billing

Windows use half-open intervals `[start, end)` in integer simulated seconds. An open node accrues through the persisted clock. The provider spend comprises boot, active, idle, and minimum charges at 1.00, 4.50, or 8.50 currency units per node-hour for 1, 4, and 8 GPUs respectively. The report treats those units as USD. Accepted failed boots are billable. A capacity rejection provisions no node.

Each team pays the fraction of the hourly rate corresponding to the GPUs its job holds while running. GPU-hours use the requested GPU count multiplied by elapsed hours, including runtime before failure or cancellation. The `shared_overhead_breakdown` field separates boot, empty-node idle, unused GPU slots on active nodes, and the minimum top-up. The combined shared overhead and team charges reconcile with provider spend. The final billable second carries any top-up to the 10-minute minimum once the node closes. Adjacent windows therefore add to the combined window.

## Trace replay

```sh
python3 -m broker.replay data/01a_trace.csv
```

The replay accepted 492 of 494 rows. It excluded CSV lines 88 and 393 for requests of 3 and 16 GPUs. It normalized 15 explicit time-zone offsets to UTC and sorted by UTC instant, using the physical source line to break ties. The trace gives no job identifier, so it retains all 13 exact repeats as independent submissions with distinct line-based client keys.

The queue uses estimates to order work. The simulator ends each replay job at its recorded actual duration and outcome. Both policies reproduced 443 successes, 31 failures, and 18 cancellations. The run continues through the last node release. Costs include startup and idle intervals.

Waits are seconds from submission to start, including failed and cancelled jobs that ran. Percentiles use nearest rank.

| Team | Jobs | 5-minute idle p50 / p95 / p99 | 15-minute idle p50 / p95 / p99 |
|---|---:|---:|---:|
| forecast | 64 | 0 / 379 / 454 | 0 / 327 / 479 |
| nlp | 83 | 60 / 448 / 1,365 | 0 / 443 / 479 |
| platform | 25 | 0 / 451 / 6,212 | 0 / 780 / 6,196 |
| speech | 56 | 316 / 722 / 5,079 | 319 / 1,314 / 4,800 |
| vision | 264 | 2,760 / 7,739 / 8,135 | 2,521 / 7,647 / 8,065 |

Keeping nodes warm reduced the number of terminated nodes from 132 to 108. Vision p95 improved by 92 seconds. Both replays use seed 0. Capacity outages depend on simulated time, while individual boots depend on launch attempt, so a change in launches can change which jobs encounter a given boot delay.

In the default replay, unused slots on nodes doing work accounted for **$657.49** of shared overhead. Empty-node idle cost **$66.61**. The first amount is sensitive to placement and packing. The second is sensitive to the idle reaper.

### Controlled scheduling comparison

```sh
python3 -B -m broker.replay --compare-upgrades data/01a_trace.csv
```

Every run uses the same 492 valid jobs, retains the same 13 exact repeats, uses the original prices, and reaps after five minutes of idle time. Each policy runs with provider seeds 0, 1, and 2. Isolation and aging are tested independently. Utilization divides job GPU-hours by leased GPU-hours, including boot and idle time.

| Policy | Median provider spend | Median utilization | Median high-priority p95 | Median starts by 10 min |
|---|---:|---:|---:|---:|
| Default | $3,059.77 | 73.89% | 449 s | 323 |
| Team isolation only | $2,878.00 | 79.75% | 977 s | 281 |
| 30-minute priority aging only | $3,063.54 | 73.80% | 450 s | 321 |

| Policy | Forecast p95 | NLP p95 | Platform p95 | Speech p95 | Vision p95 |
|---|---:|---:|---:|---:|---:|
| Default | 379 s | 448 s | 451 s | 1,198 s | 7,720 s |
| Team isolation only | 1,673 s | 1,418 s | 2,105 s | 1,567 s | 14,932 s |
| 30-minute priority aging only | 379 s | 448 s | 5,704 s | 1,198 s | 7,576 s |

Isolation assigns a node to one team for its lifetime. At the cap, the simulator can replace a ready, idle node with a fresh node for a waiting team. Replacing the node occurs at the same simulated second, and a rejected launch leaves the idle node available. Isolation increased utilization on this trace and lengthened every team's median p95. Aging promoted older jobs as intended and reduced Vision p95, while Platform p95 rose sharply. Both policies remain opt-in through `--isolate-teams` and `--aging-seconds 1800` when creating an API database.

Each accepted launch records the GPU count, rate, and minimum billable duration. Legacy simulator nodes keep their original fixed rates. With unchanged prices, the default replay matched the earlier broker. A focused test doubles the catalogue rate across a restart and checks that a completed rental still costs $0.75 while an equivalent new rental costs $1.50.

The restart test covers the simulator's atomic state boundary. Recovery after an external provider accepts a launch and loses its acknowledgement needs separate durable intent, quota reservation, and reconciliation by provider token.

### Packing and reservation replay

```sh
python3 -B -m broker.replay data/01a_trace.csv --compare-packing
```

Each of the 24 runs uses the same 492 accepted jobs, retains all 13 exact repeats, and applies the same prices and five-minute idle timeout. Shared and isolated controls both run on seeds 0, 1, and 2. All six control runs matched the previous broker at `7633806` exactly on these metrics.

- **Queue-aware sizing.** With two node slots left or fewer, project whether queued jobs can use the free slots on eligible ready or booting nodes. Choose a larger node if it fits more of the remaining jobs and fills at least 75% of the proposed node. Isolation limits the projection to the triggering team's jobs and nodes.
- **Reserved backfill.** When launches are blocked by the cap or provider retry, look for one compatible ready node for the oldest eligible 8-GPU job at the highest effective priority among wide jobs with a forecast. Eligible boot capacity can cover the job. A younger job at the same or lower effective priority can use the protected node if its estimate fits before the predicted start, and cannot evict it during an isolated swap. Forecasts use configured estimates, so overruns can delay the reserved start. Running work is never preempted.

Both options are off by default. To try them together, create a new API database with the following command. Add `--isolate-teams` to try the same configuration with team-owned nodes. Policy choices persist with the database.

```sh
python3 -m broker.api --db packing.sqlite3 --queue-sizing --reserved-backfill
```

The guardrail for this experiment requires high-priority p95 **below 600 seconds on each seed**. The brief asks for per-team wait percentiles and total cost and presents a 10-minute start as a stakeholder preference. For the separate starts column, a wait of exactly 600 seconds counts. Spend, utilization, and start counts below are the medians of the three runs. Utilization includes all leased GPU time, including boot, active, and idle periods.

| Pool and policy | Spend | Utilization | High-priority p95 by seed (s) | Starts by 10 min | Seeds passing |
|---|---:|---:|---:|---:|---:|
| Shared, default | $3,059.77 | 73.89% | 450 / 449 / 446 | 323 | 3/3 |
| Shared, sizing | $3,059.77 | 73.89% | 450 / 449 / 446 | 323 | 3/3 |
| Shared, backfill | $3,059.76 | 73.89% | 450 / 449 / 446 | 323 | 3/3 |
| Shared, both | $3,059.76 | 73.89% | 450 / 449 / 446 | 323 | 3/3 |
| Isolated, default | $2,878.00 | 79.75% | 977 / 785 / 1,208 | 281 | 0/3 |
| Isolated, sizing | $2,911.79 | 78.60% | 618 / 628 / 795 | 289 | 0/3 |
| Isolated, backfill | $2,877.47 | 79.75% | 977 / 628 / 1,208 | 280 | 0/3 |
| Isolated, both | $2,920.05 | 78.33% | 692 / 628 / 1,291 | 290 | 0/3 |

| Pool and policy | Forecast p95 (s) | NLP p95 (s) | Platform p95 (s) | Speech p95 (s) | Vision p95 (s) |
|---|---:|---:|---:|---:|---:|
| Shared, all four policies | 379 | 448 | 451 | 1,198 | 7,720 |
| Isolated, default | 1,673 | 1,418 | 2,105 | 1,567 | 14,932 |
| Isolated, sizing | 1,440 | 1,329 | 576 | 2,127 | 8,367 |
| Isolated, backfill | 1,673 | 1,343 | 2,168 | 1,499 | 14,932 |
| Isolated, both | 1,508 | 1,329 | 576 | 2,009 | 8,367 |

Isolated sizing reduced median high-priority p95 from 977 to 628 seconds. At the 977-second observation in the seed 0 control, an urgent 8-GPU Speech job waited 708 seconds before its eventual node was launched, then 269 seconds for that node to boot. Platform's median p95 fell from 2,105 to 576 seconds and Vision's from 14,932 to 8,367 seconds. Speech's p95 rose by 560 seconds, spend rose by $33.79, and utilization fell by 1.15 percentage points. The isolated pool needs further work before adoption under this guardrail. Reservation backfill protects an older wide job in targeted contention tests, with negligible utilization change on the supplied trace.

## Failure-log retrieval

```sh
curl -fsS http://127.0.0.1:8000/retrieve \
  -H 'Content-Type: application/json' \
  -d '{"query":"CUDA allocator ran out of GPU memory","k":3}'
python3 -B -m broker.evaluate --mode both
```

The API builds a local index from the supplied 59-log corpus. It returns the recorded resolution verbatim when present, JSON `null` when the record has no resolution, and an empty list when a query has too little direct evidence. Scores order results and should be read as similarities.

The baseline uses word TF-IDF cosine over each log and resolution. The default mode filters repetitive diagnostic boilerplate, including quoted routine log lines, and doubles the weight of matched diagnostic concepts. It recognizes explicit technical aliases and can infer a concept when all of its cue groups occur within the same 32-token window. For example, a component and a symptom can jointly identify a cause when the user describes the behavior in everyday terms.

Longer queries need a shared concept or at least two meaningful shared words. A recognized concept reduces the weight of unrecognized query words. A shared concept scores at least `0.38 + 0.25 × cosine`. The strongest direct score must reach 0.22.

An exact shared recorded remedy can contribute 85% of its strongest direct match to sibling records. Results must exceed 35% of the strongest direct match. This can surface different error messages with the same recorded fix and can also overgroup unrelated failures that share a remedy. Unknown fixes receive no group score.

The API checks distinct diagnostic signals for ambiguity before any shared-remedy score transfer. A representative's signal must appear in its log or recorded remedy on its own. Both representatives need a direct score of at least 0.40, and the second must score at least 80% of the first. An exact, substantive log with two recorded remedies supplies equal evidence for both. Each alternative shows a historical log and its remedy. The normal ranked list keeps its original order and requested limit.

The supplied queries were development data with labels read by the evaluator. Each precision denominator stays fixed at `k`, including when fewer results come back. Macro precision averages the 18 answerable queries. The six no-match queries are counted separately.

| Configuration | Macro precision@3 | Macro precision@5 | Correctly empty |
|---|---:|---:|---:|
| Word TF-IDF baseline | 0.8148 | 0.7889 | 2 / 6 |
| Normalized lexical index | 1.0000 | 1.0000 | 6 / 6 |

### First independent probe run

```sh
python3 -B -m broker.probes
```

The initial configuration was frozen at `d3ef362` before a separate AI agent authored the 14 queries using the corpus. The agent had access to the corpus and received no ranking outputs or supplied query labels. Run the command above from commit `a290b60` to reproduce this initial experiment. On the supplied set the initial configuration also scored 1.0000 at precision@3, 0.9778 at @5, and 6 of 6 on no-match.

| Probe kind | Observed result for the initial freeze |
|---|---|
| Natural paraphrase | 0 of 5 with a relevant hit. Precision@3 and @5 both 0.0000. |
| Ambiguous | All 4 queries abstained. |
| Irrelevant | 3 of 5 correctly empty. A library-card question and a question about routine log lines returned failures. |

The long paraphrases exposed a vocabulary gap, and the routine-line question exposed a weakness when a user quotes log lines inside prose. These results motivated a second development pass. They are retained as evidence for this first configuration.

### Second independent probe run

```sh
python3 -B -m broker.probes --probes data/revised_retrieval_probes.jsonl
```

The revised configuration was frozen at `c46eda5` before a different agent authored this set from the corpus. The second freeze maintained the same scores on the supplied set as the first. Run the command above from commit `d7caf0d` to reproduce the second experiment.

| Probe kind | Observed result for the second freeze |
|---|---|
| Natural paraphrase | 0 of 6 with a relevant hit. Precision@3 and @5 both 0.0000. |
| Ambiguous | All 4 queries abstained. |
| Irrelevant | All 5 queries correctly returned no hits. |

The second freeze reduced incidental matches on its independent set. Its results still showed a gap on conversational descriptions of the right failure.

### Final independent probe run

```sh
python3 -B -m broker.probes --probes data/final_retrieval_probes.jsonl
```

The final ranker was frozen at `eeb3680` before a third separate agent wrote these 16 queries. Its author worked from the corpus and had no earlier queries or ranking outputs. The first two rounds informed the decision to move from narrower patterns to cue groups. Each result below belongs to its own set and freeze.

| Probe kind | Observed result for the final freeze |
|---|---|
| Natural paraphrase | 7 of 7 with a relevant hit. Macro precision@3 was 0.9524 and @5 was 0.9714. |
| Ambiguous | 3 of 4 abstained. The fourth returned one of its two plausible cause groups. |
| Irrelevant | All 5 queries correctly returned no hits. |

One paraphrase ranked a distractor in its top three. Ambiguous results can favor one plausible explanation, so diagnosis still depends on the details available to the operator. The measurements cover the supplied labels and locally authored probes.

### First check of ambiguity alternatives

After freezing the optional API alternatives at `75ee982`, a separate agent authored 16 new probes using only the corpus. Run the command below from commit `830631a` to reproduce this round. The flat rankings on the supplied and earlier final sets matched their previous reports.

```sh
python3 -B -m broker.probes --check-ambiguity --probes data/ambiguity_retrieval_probes.jsonl
```

The first ambiguity check returned both relevant groups for **2 of 4** mixed-signal queries. It returned one relevant group alongside an unrelated alternative in one case and offered no alternatives in the fourth. The three underspecified questions, four paraphrases, and five irrelevant questions produced no ambiguity flags. Three of the four paraphrases had a relevant ranked result, with macro precision **0.7500** at @3 and @5. The five irrelevant questions returned empty.

### Final check of ambiguity alternatives

The follow-up froze the standalone evidence rule at `28d40ae` before a different agent wrote 16 fresh corpus-only probes.

```sh
python3 -B -m broker.probes --check-ambiguity --probes data/final_ambiguity_probes.jsonl
```

| Probe kind | Observed result |
|---|---|
| Mixed-signal ambiguity | Both plausible groups appeared in the alternatives for 2 of 4. The other two returned no alternatives. |
| Underspecified ambiguity | Both plausible groups appeared in the alternatives for 2 of 3. One query returned no alternatives. |
| Single-cause paraphrase | No ambiguity flags in 4 cases. The ranked results found a relevant hit in 3 of 4, with macro precision 0.7500 at both cutoffs. |
| Irrelevant | All 5 returned empty without an ambiguity flag. |

On the same seven fresh ambiguous queries, the top-five ranking covered both plausible groups in **2 of 7**. The full response, including alternatives, covered both in **4 of 7**. Each flagged pair represented the two labeled groups. A recheck of the earlier set after the refinement found both groups in three of four mixed-signal queries and omitted the earlier misleading alternative. That recheck is separate from the fresh probe results.

## Scope and next steps

The implementation keeps the simulator and retriever self-contained. Interruptible pricing and preemption were the optional cut. The next scheduling experiment would measure the cost and wait impact of keeping compatible capacity warm for urgent jobs in an isolated pool. The next retrieval experiment would expand the independently authored paraphrase set before choosing whether further vocabulary rules are worth maintaining.

## Private handoff

From the repository root, stage an export with the current branch and its full history. The export keeps the bundle refs limited to that branch and `HEAD`.

```sh
export_dir=$(mktemp -d)
git clone --bare --single-branch --no-tags --branch "$(git branch --show-current)" \
  "$(pwd)" "$export_dir/assessment.git"
(
  cd "$export_dir/assessment.git"
  git bundle create submission.bundle --all
  git bundle verify submission.bundle
  git bundle list-heads submission.bundle
)
```

The bundle is at `$export_dir/assessment.git/submission.bundle`. Clone it into a fresh directory and follow the verification and startup commands above. The three recruiter data files are included byte for byte, along with the separately authored probe inputs.

The final verification used a fresh bundle clone. All 67 tests passed on Python 3.12.16 and 3.14.7, and the source parsed with Python 3.10 syntax rules. The two idle-policy replays reproduced their prior waits and spend. The clone also reproduced the 24 packing runs, the supplied retrieval evaluation, the independent probes, and the documented API startup and restart. The bundle's two advertised refs are the candidate branch and `HEAD` at the same commit. Git history and the final tree contain only the assessment code, tests, documentation, and synthetic inputs.

## Timing and tools

Work took place on December 1, 2026. Times below are IST (UTC+05:30).

| Work | Time | Active duration |
|---|---|---:|
| Understanding the brief before the preflight | Candidate-reported duration | 20m |
| AI-assisted preflight | 12:21:48 to 12:23:07 | 1m 19s |
| Implementation and core verification | 12:32:58 to 12:36:49 | 3m 51s |
| Implementation resumed through clean-clone verification | 12:41:16 to 13:07:54 | 26m 38s |
| Total through clean-clone verification, including AI | | **51m 48s** |

I recorded the work intervals and excluded time waiting for the continuation message. The original implementation and substantive verification finished at 13:07:54 IST. Commit `3cf1c34` records that original handoff.

OpenAI Codex implemented the broker, replay, retrieval, and tests, reviewed failures, and drafted the documentation. Separate Codex agents authored probe sets from the supplied corpus after each ranker freeze. I used Python's standard library to read the inputs, run the simulator and evaluation, and exercise the HTTP service. Git recorded the incremental work and produced and checked the delivery bundle.

### Follow-up revision

After the original packaging check and a second audit, the recorded total through 13:11:38 IST was 53m 43s. I charge the entire 7m 43s between that audit and the start of the requested revision toward the cap, since the intervening review and experiments were within that observed interval and their active time was not measured separately.

The revision ran from 13:19:21 to 13:33:37 IST, **14m 16s** through substantive clone verification. Charging the full review interval gives a cumulative upper bound of **1h 15m 42s** at that point. Codex implemented the three changes and added tests, and two separate Codex agents authored the additional probe inputs after their respective freezes. I regenerated and checked the bundle after adding this timing entry.

### Final quality audit

The last audit ran from 13:40:25 to 13:47:04 IST, **6m 39s** through substantive clone verification. I charge the complete interval after the previous packaging check at 13:34:34 IST toward the cap, giving a cumulative upper bound of **1h 29m 9s** through this verification. Codex compared the candidate with the brief, reproduced and fixed the HTTP node reporting issue, added the restart and raw-log checks, and reran the verification commands. I regenerated and checked the bundle after adding this entry.

### Controlled policy upgrade

The upgrade ran from 14:22:34 to 14:27:37 IST, **5m 03s** through clean-clone verification and the comparison against the prior broker. Counting the entire interval since the 13:47:56 packaging checkpoint gives a cumulative upper bound of **2h 09m 42s** at that point. Codex implemented and tested launch-time pricing, isolation, and aging independently of peer code and ran the matched-seed comparison. I regenerated and checked the bundle after recording this entry.

### Packing and reservation follow-up

The follow-up started at 14:35:57 IST. The clean-clone checks and the full packing replay were confirmed complete at 14:53:53 IST, **17m 56s** after the start. Charging the full interval since the 14:27:37 checkpoint gives a cumulative upper bound of **2h 35m 58s** through that confirmation. Codex implemented and tested queue-aware sizing and estimated reservation backfill, ran the paired trace replays, and checked the final artifact. I regenerated and checked the bundle after recording this entry.

## Requirement-by-requirement check

| Requirement | Status | Evidence |
|---|---|---|
| 1. Idempotent job submission | **Verified** | Core and HTTP tests retry the same key and check conflicting payloads. |
| 2. Placement and provider failure | **Verified** | Core tests cover one-node placement, the 10-node cap, provider retry, and accepted boots that fail. |
| 3. Configurable idle reaping | **Verified** | Clock tests cover the idle threshold and a node receiving work again. |
| 4. Lifecycle and cancellation | **Verified** | Core and HTTP tests check queued and running cancellations and release of running capacity. |
| 5. Team fairness | **Verified** | Per-placement reordering has a contention test. The [policy results](#controlled-scheduling-comparison) show the effect on each team's waits. |
| 6. GPU-hours and cost by window | **Verified** | Billing tests reconcile team use, shared overhead, the provider bill, and adjacent windows. |
| 7. Simulator restart safety | **Verified** | A direct comparison checks the same jobs, nodes, finish times, and final bill with and without a restart. |
| 8. Trace replay and comparison | **Verified** | The [replay](#trace-replay) reports accepted and rejected rows, per-team percentiles, spend, and matched policy experiments. |
| 9. HTTP interface | **Verified** | The documented endpoints are covered by HTTP tests and a clean-clone smoke run. |
| Retrieval role track | **Verified** | The supplied evaluation and two independent probe commands run from the clone. Hidden queries remain unverified. |
| Reproducibility and handoff | **Verified** | The documented startup, tests, evaluation, and bundle refs were checked from a clean clone. |
| Optional interruptible nodes | **Not done** | Cut to preserve time for the core, trace, and retrieval. |
