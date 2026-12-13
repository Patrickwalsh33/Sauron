"""Logging is set up from logging.yaml: each enabled target gets the lines at or above its level."""

import logging
import tempfile
import unittest
from pathlib import Path

import yaml

from lib.logs import ColouredFormatter, setup_logging


def write_config(folder: Path, is_console_enabled: bool) -> Path:
    """Return a logging.yaml with a DEBUG file target and an optional WARNING console target."""
    targets = {
        "file": {
            "enabled": True,
            "path": str(folder / "test.log"),
            "level": "DEBUG",
            "format": "%(levelname)s %(message)s",
        },
        "console": {"enabled": is_console_enabled, "level": "WARNING", "format": "%(message)s"},
    }
    path = folder / "logging.yaml"
    path.write_text(yaml.safe_dump({"targets": targets}))
    return path


class SetupLoggingTest(unittest.TestCase):
    def tearDown(self):
        for handler in logging.getLogger().handlers:
            handler.close()
        logging.getLogger().handlers = []

    def test_the_file_gets_every_level_and_the_console_only_its_own(self):
        with tempfile.TemporaryDirectory() as folder:
            setup_logging(write_config(Path(folder), is_console_enabled=True))
            logging.getLogger("sauron.test").debug("flight 0 drop")
            for handler in logging.getLogger().handlers:
                handler.flush()
            self.assertIn("DEBUG flight 0 drop", (Path(folder) / "test.log").read_text())
            levels = sorted(handler.level for handler in logging.getLogger().handlers)
            self.assertEqual(levels, [logging.DEBUG, logging.WARNING])

    def test_a_disabled_target_gets_no_handler(self):
        with tempfile.TemporaryDirectory() as folder:
            setup_logging(write_config(Path(folder), is_console_enabled=False))
            self.assertEqual(len(logging.getLogger().handlers), 1)


class ColouredFormatterTest(unittest.TestCase):
    def test_a_coloured_level_is_wrapped_and_others_are_plain(self):
        formatter = ColouredFormatter("%(message)s", {"ERROR": "red"})
        error = logging.LogRecord("x", logging.ERROR, "", 0, "broke", None, None)
        info = logging.LogRecord("x", logging.INFO, "", 0, "fine", None, None)
        self.assertEqual(formatter.format(error), "\033[31mbroke\033[0m")
        self.assertEqual(formatter.format(info), "fine")
