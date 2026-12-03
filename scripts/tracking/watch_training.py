"""Watch training runs while they run (`mojito/training_progress.py` writes them to runs/). Local only.

    uv run python scripts/tracking/watch_training.py            # then open http://127.0.0.1:8770
    uv run python scripts/tracking/watch_training.py --once     # a table of the runs in the terminal, and the newest in full

The server listens on 127.0.0.1, only answers GET, and refuses requests whose Host is not a loopback name or whose Origin is
another site (`mojito/local_server.py`). Needs nothing beyond the standard library.
"""
import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from mojito.local_server import host_is_local, origin_is_local
from mojito.results import repo_path
from mojito.training_progress import default_runs_folder, format_duration, list_runs, read_records, read_status

PAGE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "watch_training.html")
CHARTS = repo_path("site", "assets", "charts.js")
POINTS = 600  # records sent to the page per run


def make_handler(runs_folder):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, body, kind="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _send_file(self, path, kind):
            with open(path, "rb") as file:
                self._send(file.read(), kind + "; charset=utf-8")

        def do_GET(self):
            if not host_is_local(self.headers.get("Host")) or not origin_is_local(self.headers.get("Origin")):
                return self.send_error(403, "local requests only")
            url = urlparse(self.path)
            if url.path in ("/", "/index.html"):
                return self._send_file(PAGE, "text/html")
            if url.path == "/charts.js":
                return self._send_file(CHARTS, "text/javascript")
            if url.path == "/api/runs":
                return self._send(list_runs(runs_folder))
            if url.path == "/api/run":
                wanted = parse_qs(url.query).get("id", [""])[0]
                # only a folder that is really in the runs folder: no path in the id can reach outside it
                if os.path.isdir(runs_folder) and wanted in os.listdir(runs_folder):
                    folder = os.path.join(runs_folder, wanted)
                    status = read_status(folder)
                    if status is not None:
                        return self._send({"status": status, "records": read_records(folder, POINTS)})
            return self.send_error(404)

    return Handler


def print_runs(runs_folder):
    runs = list_runs(runs_folder)
    if not runs:
        print(f"no runs in {runs_folder}")
        return
    for run in runs[:15]:
        latest = run["latest"]
        print(f"{run['shown_state']:9s} {100 * latest['fraction']:5.1f}%  left {format_duration(latest['seconds_left']):>7s}  "
              f"elapsed {format_duration(latest['elapsed']):>7s}  {run['run_id']}")
    newest = runs[0]
    latest = newest["latest"]
    print(f"\n{newest['run_id']}: {newest['shown_state']}, last update {format_duration(newest['seconds_since_update'])} ago")
    if newest.get("error"):
        print(f"  error: {newest['error']}")
    print(f"  done {latest['done']:g} of {latest['total']:g} {newest['unit']}")
    if latest.get("phase"):
        total = latest.get("phase_total")
        print(f"  phase {latest['phase']}" + (f": {latest['phase_done']:g} of {total:g} {latest['phase_unit']}" if total else ""))
    for title in ("metrics", "machine"):
        for key, value in latest.get(title, {}).items():
            print(f"  {key:36s} {'not finite' if value is None else format(value, '.5g')}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8770)
    parser.add_argument("--runs", default=default_runs_folder(), help="folder of runs")
    parser.add_argument("--once", action="store_true", help="print the runs and exit instead of serving the page")
    arguments = parser.parse_args()
    if arguments.once:
        return print_runs(arguments.runs)
    server = ThreadingHTTPServer(("127.0.0.1", arguments.port), make_handler(arguments.runs))
    print(f"open http://127.0.0.1:{arguments.port}   (Ctrl+C to stop; this server is local only)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
