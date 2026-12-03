"""The local training page's server: what it serves, and the requests it refuses."""
import io
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from mojito.results import repo_path
from mojito.training_progress import ProgressTracker

sys.path.insert(0, repo_path("scripts", "tracking"))
import watch_training  # noqa: E402


class TestWatchTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        with ProgressTracker("served_run", total=2, runs_folder=cls.folder.name, stream=io.StringIO()) as tracker:
            tracker.update(done=2, loss=0.5)
        cls.run_id = tracker.run_id
        with open(os.path.join(os.path.dirname(cls.folder.name), "outside.txt"), "w") as file:
            file.write("private")
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), watch_training.make_handler(cls.folder.name))
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.folder.cleanup()

    def get(self, path, **headers):
        request = urllib.request.Request(f"http://127.0.0.1:{self.server.server_address[1]}{path}", headers=headers)
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.read()

    def test_page_charts_and_runs(self):
        self.assertIn(b"Training runs", self.get("/"))
        self.assertIn(b"window.Charts", self.get("/charts.js"))
        self.assertEqual(json.loads(self.get("/api/runs"))[0]["run_id"], self.run_id)
        run = json.loads(self.get(f"/api/run?id={self.run_id}"))
        self.assertEqual(run["status"]["shown_state"], "finished")
        self.assertIn(0.5, [record["metrics"].get("loss") for record in run["records"]])

    def test_refuses_other_hosts_and_origins(self):
        for headers in ({"Host": "evil.example"}, {"Origin": "https://evil.example"}):
            with self.assertRaises(urllib.error.HTTPError) as raised:
                self.get("/api/runs", **headers)
            self.assertEqual(raised.exception.code, 403)

    def test_no_path_outside_the_runs(self):
        for path in ("/api/run?id=..", "/api/run?id=../outside.txt", "/../CLAUDE.md"):
            with self.assertRaises(urllib.error.HTTPError) as raised:
                self.get(path)
            self.assertEqual(raised.exception.code, 404)


if __name__ == "__main__":
    unittest.main()
