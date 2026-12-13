"""Sets up logging from config/logging.yaml: a file for the whole story, a coloured console for
what the operator needs. Every module logs with logging.getLogger(__name__)."""

import logging
from dataclasses import dataclass
from pathlib import Path

from lib.config import CONFIG_DIR, read_yaml

ROOT = CONFIG_DIR.parent
ANSI_COLOURS = {"blue": 34, "green": 32, "yellow": 33, "red": 31, "magenta": 35, "cyan": 36}


@dataclass(frozen=True)
class LogTarget:
    """One place the log goes, from logging.yaml."""

    is_enabled: bool
    level: str
    format: str
    path: str | None = None
    colours: dict[str, str] | None = None

    @classmethod
    def from_dict(cls, values: dict) -> "LogTarget":
        """Return the target described by one entry of logging.yaml's targets."""
        return cls(
            values["enabled"],
            values["level"],
            values["format"],
            values.get("path"),
            values.get("colours"),
        )


class ColouredFormatter(logging.Formatter):
    """Colours each line by its level, as logging.yaml's colours say."""

    def __init__(self, line_format: str, colours: dict[str, str]):
        super().__init__(line_format)
        self.codes = {level: ANSI_COLOURS[name] for level, name in colours.items()}

    def format(self, record: logging.LogRecord) -> str:
        """Return the line, coloured for its level when that level has a colour."""
        line = super().format(record)
        code = self.codes.get(record.levelname)
        return f"\033[{code}m{line}\033[0m" if code else line


def file_handler(target: LogTarget) -> logging.Handler:
    """Return a handler appending to the target's file, making its folder first."""
    path = Path(target.path)
    path = path if path.is_absolute() else ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter(target.format))
    return handler


def console_handler(target: LogTarget) -> logging.Handler:
    """Return a handler writing to the terminal, coloured when colours are given."""
    handler = logging.StreamHandler()
    colours = target.colours or {}
    handler.setFormatter(ColouredFormatter(target.format, colours))
    return handler


def setup_logging(path: Path = CONFIG_DIR / "logging.yaml") -> None:
    """Send every logger's records to the targets logging.yaml enables."""
    targets = {
        name: LogTarget.from_dict(values) for name, values in read_yaml(path)["targets"].items()
    }
    makers = {"file": file_handler, "console": console_handler}
    root = logging.getLogger()
    root.handlers = []
    root.setLevel(logging.DEBUG)
    for name, target in targets.items():
        if target.is_enabled:
            handler = makers[name](target)
            handler.setLevel(target.level)
            root.addHandler(handler)
    if not root.handlers:
        root.addHandler(logging.StreamHandler())
        logging.getLogger(__name__).warning(
            "no log targets enabled in %s: logging to the console", path
        )
    for noisy in ("PIL", "matplotlib", "urllib3"):  # libraries that log every step at DEBUG
        logging.getLogger(noisy).setLevel(logging.WARNING)
