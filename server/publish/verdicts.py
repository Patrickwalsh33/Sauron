import json
import pathlib
import threading
import time

from server.publish.store import SERVE_FILE


class Verdicts:
    """Finds new serve.json files and hands each verdict to every waiting screen."""

    def __init__(self, serves: pathlib.Path):
        self.serves = pathlib.Path(serves)
        self.seen: dict[pathlib.Path, float] = {}
        self.messages: list[dict] = []  # every verdict published since start-up, in order
        self.changed = threading.Condition()
        self.scan(publish=False)  # serves already on disk are history, not news...
        if self.seen:  # ...but a screen opened now should still show the latest one
            latest = max(self.seen, key=self.seen.get)
            message = self.read(latest)
            if message:
                self.messages.append(message)

    def read(self, path: pathlib.Path) -> dict | None:
        try:
            serve = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):  # still being written: try again next poll
            return None
        return {
            "serve_id": serve["serve_id"],
            "folder": path.parent.name,
            "verdict": serve["verdict"],
            "saved_s": path.stat().st_mtime,
        }

    def scan(self, publish=True) -> int:
        """Publish verdicts from new or rewritten serve.json files. Returns how many."""
        found = 0
        for path in sorted(self.serves.glob(f"*/{SERVE_FILE}")):
            mtime = path.stat().st_mtime
            if self.seen.get(path) == mtime:
                continue
            message = self.read(path) if publish else None
            if publish and message is None:
                continue  # half-written; not marked seen, so the next scan retries it
            self.seen[path] = mtime
            if message:
                with self.changed:
                    self.messages.append(message)
                    self.changed.notify_all()
                found += 1
        return found

    def watch(self, poll_s: float):
        while True:
            time.sleep(poll_s)
            if self.serves.exists():
                self.scan()
