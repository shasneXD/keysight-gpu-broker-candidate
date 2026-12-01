# Shared GPU Job Broker

A local HTTP service and deterministic simulator for the fictional Northwind Labs GPU pool. It uses Python 3.10+ and the standard library.

## Run it locally

From the repository root, run the tests and start the API.

```sh
python3 -B -m unittest discover -s tests -v
python3 -m broker.api --db broker.sqlite3
```

The API listens on `127.0.0.1:8000`. Simulated time starts at zero and advances on request. Restart with the same database path to resume the clock, jobs, nodes, and costs. Use `--idle-seconds` or `--start-at` when creating a new database to set its idle threshold or initial simulated second.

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
| `GET /queue` | Returns queued jobs in current scheduling order. |
| `GET /nodes` | Returns all nodes, including previously failed and terminated nodes. |
| `GET /cost?start=SECONDS&end=SECONDS` | Returns per-team GPU-hours and charge, provider spend and its breakdown, and shared overhead for the requested window. |
| `GET /clock` | Returns the current simulated second as `now`. |
| `POST /clock/advance` | Advances to absolute simulated second `to` from the JSON body and returns the clock. |

Success responses use HTTP 200. Invalid requests return 400, unknown jobs or routes return 404, and an idempotency conflict or invalid job transition returns 409.

## Scheduling and persistence

- A job needs its entire GPU allocation on one node. The broker packs ready nodes by tightest fit, accounts for available GPUs on nodes still booting, and launches the smallest suitable node when neither fits. Booting nodes count against the 10-node cap.
- At each scheduling event, the queue is sorted by priority, least GPUs currently running for the team, shortest estimated duration, then arrival order. The broker can backfill jobs that fit when an earlier job is blocked. Running jobs finish or release capacity on cancellation. The policy favors urgent work and gives less-loaded teams a chance within a priority, but sustained higher-priority or shorter work can increase waits for other jobs.
- The seeded fake provider models 4–8 minute boot delays, 30-minute capacity-outage blocks, and a 3% probability of accepted launches that report failure after 15 minutes. The broker retries rejected launches after 60 simulated seconds. An idle ready node is released once its idle time exceeds the configured threshold, five minutes by default.
- SQLite serializes each mutation of the clock and domain state in one transaction. Retaining all finished jobs and nodes makes the billing report reproducible after restart. The single snapshot keeps consistency simple for this trace size; its read and write cost grows with history.
- Jobs can share a node across teams in this synthetic exercise. The service models placement and cost. Actual execution with team data would need an explicit isolation policy.

## Billing

Windows use half-open intervals `[start, end)` in integer simulated seconds. An open node accrues through the persisted clock. The provider spend comprises boot, active, idle, and minimum charges at 1.00, 4.50, or 8.50 currency units per node-hour for 1, 4, and 8 GPUs respectively. The report treats those units as USD. Accepted failed boots are billable. A capacity rejection provisions no node.

Each team pays the fraction of the hourly rate corresponding to the GPUs its job holds while running. GPU-hours use the requested GPU count multiplied by elapsed hours, including runtime before failure or cancellation. The report places boot, idle, unused GPU capacity, and minimum top-ups in shared overhead so the team and shared charges reconcile with provider spend. The final billable second carries any top-up to the 10-minute minimum once the node closes. Adjacent windows therefore add to the combined window.
