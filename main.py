"""Entry point for the padel serve judge: picks a command and hands over to its module."""

import sys

from lib.logs import setup_logging
from server import rejudge, run_session
from server.calib import lens
from server.ingest import ingest
from server.publish import umpire
from server.segment import segment
from server.sync import sync
from tools import label_ball
from tools.calib import height, pose


def render_ball():
    from tools.replay.render_ball import main as render  # needs Pillow (the replay extra)

    render()


def replay_video():
    from tools.replay.video import main as render  # needs Pillow (the replay extra)

    render()


def synthetic_serve():
    from tests.generators.synthetic_serve import main as generate

    generate()


COMMANDS = {
    "synthetic-serve": synthetic_serve,
    "ingest": ingest.main,
    "label-ball": label_ball.main,
    "sync-check": sync.main,
    "segment": segment.main,
    "run": run_session.main,
    "rejudge": rejudge.main,
    "umpire": umpire.main,
    "calibrate-lens": lens.main,
    "calibrate-pose": pose.main,
    "height-check": height.main,
    "render-ball": render_ball,
    "replay-video": replay_video,
}


def main() -> None:
    """Run the command named by the first argument, passing it the remaining arguments."""
    if len(sys.argv) < 2 or sys.argv[1] not in COMMANDS:
        raise SystemExit(f"usage: python main.py {{{','.join(COMMANDS)}}} [arguments]")
    command_name = sys.argv[1]
    # Each command parses sys.argv itself, so drop the command name before handing over.
    sys.argv = [f"main.py {command_name}", *sys.argv[2:]]
    setup_logging()
    COMMANDS[command_name]()


if __name__ == "__main__":
    main()
