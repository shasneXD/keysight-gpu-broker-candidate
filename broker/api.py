"""Small JSON HTTP interface for the local broker simulation."""

import argparse
import json
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .billing import cost_report
from .core import Broker, IdempotencyConflict, JobStateConflict
from .retrieval import FailureIndex


MAX_REQUEST_BYTES = 1024 * 1024
DEFAULT_CORPUS = Path(__file__).resolve().parents[1] / "data" / "01b_failure_logs.jsonl"


class RequestError(ValueError):
    def __init__(self, status: HTTPStatus, message: str):
        super().__init__(message)
        self.status = status


class BrokerHTTPServer(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], broker: Broker, failure_index: FailureIndex):
        self.broker = broker
        self.failure_index = failure_index
        super().__init__(address, BrokerHandler)


class BrokerHandler(BaseHTTPRequestHandler):
    server: BrokerHTTPServer

    def do_GET(self) -> None:
        self._handle()

    def do_POST(self) -> None:
        self._handle()

    def _handle(self) -> None:
        try:
            payload = self._dispatch()
        except RequestError as error:
            self._write_json(error.status, {"error": str(error)})
        except (IdempotencyConflict, JobStateConflict) as error:
            self._write_json(HTTPStatus.CONFLICT, {"error": str(error)})
        except KeyError:
            self._write_json(HTTPStatus.NOT_FOUND, {"error": "Unknown job"})
        except ValueError as error:
            self._write_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
        else:
            self._write_json(HTTPStatus.OK, payload)

    def _dispatch(self) -> dict:
        url = urlsplit(self.path)
        broker = self.server.broker
        if self.command == "GET":
            if url.path == "/queue":
                return {"jobs": [asdict(job) for job in broker.list_queue()]}
            if url.path == "/nodes":
                return {
                    "nodes": [
                        {
                            "id": node.id,
                            "node_type": node.node_type,
                            "status": node.status,
                            "launched_at": node.launched_at,
                            "idle_since": node.idle_since,
                            "ended_at": node.ended_at,
                        }
                        for node in broker.list_nodes()
                    ]
                }
            if url.path == "/cost":
                params = parse_qs(url.query, keep_blank_values=True, strict_parsing=True)
                if params.keys() != {"start", "end"} or any(len(values) != 1 for values in params.values()):
                    raise ValueError("Supply one start and one end query parameter")
                return cost_report(
                    broker, start=int(params["start"][0]), end=int(params["end"][0]),
                    idle_to_last_occupants=broker.scheduling_policy != "existing",
                )
            if url.path == "/clock":
                return {"now": broker.now}
        elif self.command == "POST":
            if url.path == "/jobs":
                body = self._read_json(
                    required={"team", "gpus", "estimated_seconds", "client_key"},
                    optional={"priority"},
                )
                return asdict(broker.submit(**body))
            if url.path == "/clock/advance":
                body = self._read_json(required={"to"})
                broker.advance_to(body["to"])
                return {"now": broker.now}
            if url.path == "/retrieve":
                body = self._read_json(required={"query"}, optional={"k"})
                return self.server.failure_index.retrieve(**body)

        parts = url.path.split("/")
        if len(parts) >= 3 and parts[1] == "jobs" and parts[2]:
            job_id = parts[2]
            if self.command == "GET" and len(parts) == 3:
                return asdict(broker.get(job_id))
            if self.command == "POST" and len(parts) == 4:
                if parts[3] == "cancel":
                    return asdict(broker.cancel(job_id))
                if parts[3] == "complete":
                    body = self._read_json(required=set(), optional={"outcome"})
                    return asdict(broker.complete(job_id, **body))
        raise RequestError(HTTPStatus.NOT_FOUND, "Unknown endpoint")

    def _read_json(self, *, required: set[str], optional: set[str] | None = None) -> dict:
        if self.headers.get_content_type() != "application/json":
            raise RequestError(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Use application/json")
        size_header = self.headers.get("Content-Length")
        if size_header is None:
            raise RequestError(HTTPStatus.LENGTH_REQUIRED, "Supply Content-Length")
        size = int(size_header)
        if size < 0:
            raise ValueError("Content-Length must be nonnegative")
        if size > MAX_REQUEST_BYTES:
            raise RequestError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Request body exceeds 1 MiB")
        body = json.loads(self.rfile.read(size).decode("utf-8"))
        if not isinstance(body, dict):
            raise ValueError("Request body must be a JSON object")
        missing = required - body.keys()
        unknown = body.keys() - required - (optional or set())
        if missing:
            raise ValueError(f"Missing fields: {', '.join(sorted(missing))}")
        if unknown:
            raise ValueError(f"Unknown fields: {', '.join(sorted(unknown))}")
        return body

    def _write_json(self, status: HTTPStatus, payload: dict) -> None:
        data = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="broker.sqlite3", help="Path to the SQLite state file")
    parser.add_argument("--idle-seconds", type=int, help="Idle timeout for a new state file")
    parser.add_argument("--start-at", type=int, help="Simulated start second for a new state file")
    parser.add_argument("--isolate-teams", action="store_true", default=None, help="Use team-owned nodes in a new state file")
    parser.add_argument("--aging-seconds", type=int, help="Seconds per queue-priority promotion in a new state file")
    parser.add_argument("--queue-sizing", action="store_true", default=None, help="Size new nodes for queued work near the cap")
    parser.add_argument("--reserved-backfill", action="store_true", default=None, help="Protect a blocked 8-GPU job while backfilling short jobs")
    parser.add_argument("--scheduling-policy", choices=("existing", "balanced", "latency-first"), help="Queue and placement rules for a new state file")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS, help="Failure log JSONL to index")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    try:
        failure_index = FailureIndex.from_jsonl(args.corpus, mode="normalized")
        broker = Broker(
            args.db,
            idle_seconds=args.idle_seconds,
            start_at=args.start_at,
            isolate_teams=args.isolate_teams,
            aging_seconds=args.aging_seconds,
            queue_sizing=args.queue_sizing,
            reserved_backfill=args.reserved_backfill,
            scheduling_policy=args.scheduling_policy,
        )
    except (OSError, ValueError) as error:
        parser.exit(2, f"{parser.prog}: {error}\n")
    with BrokerHTTPServer((args.host, args.port), broker, failure_index) as server:
        host, port = server.server_address
        print(f"Broker listening on http://{host}:{port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
