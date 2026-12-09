"""Umpire screen (#35): new serve.json files are pushed to open screens within 2 s."""

import http.client
import json
import pathlib
import tempfile
import time
import unittest

from server.publish.store import SERVE_FILE, save_serve
from server.publish.umpire import Verdicts, serve
from tests.server.test_pipeline import run

_, RECORD = run()  # a real pipeline output for one synthetic serve


def save(serves: pathlib.Path, name: str):
    save_serve(RECORD, serves / name)


class VerdictsTest(unittest.TestCase):
    def test_old_serves_are_history_but_the_latest_is_shown(self):
        with tempfile.TemporaryDirectory() as d:
            serves = pathlib.Path(d)
            save(serves, "a")
            time.sleep(0.02)
            save(serves, "b")
            v = Verdicts(serves)
            self.assertEqual([m["folder"] for m in v.messages], ["b"])
            self.assertEqual(v.scan(), 0)  # nothing new

    def test_new_serve_published_once_and_half_written_file_waits(self):
        with tempfile.TemporaryDirectory() as d:
            serves = pathlib.Path(d)
            v = Verdicts(serves)
            (serves / "c").mkdir()
            (serves / "c" / SERVE_FILE).write_text('{"serve_id": "c", "verd')  # mid-write
            self.assertEqual(v.scan(), 0)
            save(serves, "c")
            self.assertEqual(v.scan(), 1)
            self.assertEqual(v.scan(), 0)
            message = v.messages[-1]
            self.assertEqual(message["serve_id"], RECORD.serve_id)
            self.assertEqual(message["verdict"]["result"], RECORD.verdict.result)


class ScreenTest(unittest.TestCase):
    def test_verdict_reaches_an_open_screen_within_2_s(self):
        with tempfile.TemporaryDirectory() as d:
            serves = pathlib.Path(d)
            server = serve(serves, port=0, poll_s=0.05)
            port = server.server_address[1]
            try:
                page = http.client.HTTPConnection("localhost", port, timeout=5)
                page.request("GET", "/")
                self.assertIn(b"scripts/main.js", page.getresponse().read())
                page.request("GET", "/scripts/feed.js")
                self.assertIn(b"EventSource", page.getresponse().read())
                page.request("GET", "/../pyproject.toml")
                self.assertEqual(page.getresponse().status, 404)

                screen = http.client.HTTPConnection("localhost", port, timeout=5)
                screen.request("GET", "/events")
                stream = screen.getresponse()
                self.assertEqual(stream.getheader("Content-Type"), "text/event-stream")
                time.sleep(0.1)
                start = time.monotonic()
                save(serves, "serve001")
                line = stream.fp.readline()
                self.assertLess(time.monotonic() - start, 2.0)
                message = json.loads(line.decode().removeprefix("data: "))
                self.assertEqual(message["folder"], "serve001")
                self.assertEqual(message["verdict"]["result"], RECORD.verdict.result)
                screen.close()
            finally:
                server.shutdown()


if __name__ == "__main__":
    unittest.main()
