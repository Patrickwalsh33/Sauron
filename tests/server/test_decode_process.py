"""A live camera decoded in its own process: every picture and raw message comes back, in order."""

import pathlib
import tempfile
import threading
import time
import unittest

import numpy as np
import zmq

from lib.transport import pack
from server.ingest import decode_process
from server.ingest.ingest import ingest
from server.ingest.recording import read_recording
from tests.generators.synthetic_serve import CaptureSettings, ServeScenario
from tests.generators.synthetic_session import write_synthetic_session


class DecodeProcessTest(unittest.TestCase):
    def test_pictures_and_messages_come_back_from_the_process(self):
        with tempfile.TemporaryDirectory() as folder:
            session = write_synthetic_session(
                pathlib.Path(folder), ServeScenario(), CaptureSettings(focal_length_px=525.0)
            )
            jsonl = sorted(session.glob("side_left*.jsonl"))[0]
            sent = list(read_recording(jsonl))[:60]
            publisher = zmq.Context.instance().socket(zmq.PUB)
            port = publisher.bind_to_random_port("tcp://127.0.0.1")
            frames, messages = [], []
            done = threading.Event()

            def on_frame(frame):
                frames.append(frame)
                if len(frames) >= 30:
                    done.set()

            process = decode_process.start(f"tcp://127.0.0.1:{port}", on_frame, messages.append)
            try:
                deadline = time.monotonic() + 30
                while not done.is_set() and time.monotonic() < deadline:
                    for message in sent:  # again until it has joined: PUB drops until then
                        publisher.send_multipart(pack(message.header, message.payload))
                        time.sleep(0.005)
                self.assertTrue(done.is_set(), "no pictures came back")
            finally:
                process.terminate()
                publisher.close(linger=0)
            here = {frame.header.frame_number: frame.image for frame in ingest(iter(sent))}
            for frame in frames:  # the very picture decoding here gives: no slot was rewritten
                self.assertTrue(np.array_equal(frame.image, here[frame.header.frame_number]))
            self.assertGreaterEqual(len(messages), len(frames))


if __name__ == "__main__":
    unittest.main()
