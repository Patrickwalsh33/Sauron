"""Judge every saved serve again with the current code and print how each came out, beside its
label if data/serves/labels.yaml has one (serve id: LEGAL, FAULT or NOT_A_SERVE). Nothing is
saved: this is for trying a change to the judge on real serves.

    python main.py rejudge [--serves data/serves]
"""

import argparse
import json
import logging
import pathlib

import yaml

from lib.config import load_judge_config
from lib.contracts import CameraId
from server.ingest.ingest import frames_from
from server.segment.serve_machine import watch_serve


def offsets_of(folder: pathlib.Path) -> dict[CameraId, int]:
    saved = folder / "offsets_ns.json"
    if not saved.exists():
        return {camera_id: 0 for camera_id in CameraId}
    return {CameraId(k): v for k, v in json.loads(saved.read_text()).items()}


def main():
    parser = argparse.ArgumentParser(description="Judge every saved serve again; save nothing")
    parser.add_argument("--serves", type=pathlib.Path, default=pathlib.Path("data/serves"))
    args = parser.parse_args()
    logging.disable(logging.INFO)  # one line a serve, not the judge's own log
    from server.publish.live_judge import LIVE_HIT_FILE, session_judge_maker  # loads torch

    config = load_judge_config()
    make_judge = session_judge_maker(config)
    labels_file = args.serves / "labels.yaml"
    labels = yaml.safe_load(labels_file.read_text()) if labels_file.exists() else {}
    agree = labelled = 0
    for folder in sorted(path.parent for path in args.serves.glob("*/replay")):
        clip = list(frames_from(folder / "replay"))
        live_hit = folder / LIVE_HIT_FILE  # saved since 2026-12-13
        live_hit_ns = json.loads(live_hit.read_text())["t_ns"] if live_hit.exists() else None
        record = make_judge(offsets_of(folder)).judge_clip(folder.name, clip, live_hit_ns)
        verdict = record.verdict
        label = (labels or {}).get(folder.name)
        mark = ""
        if label:
            labelled += 1
            agree += label == verdict.result
            mark = "ok " if label == verdict.result else f"want {label}"
        height = "" if verdict.contact_height_m is None else f"{verdict.contact_height_m:.2f} m"
        why = next((r for r in verdict.reasons if not r.startswith("PASS")), verdict.reasons[0])
        print(f"{folder.name}  {verdict.result:<11} {height:>7}  {mark:<15} {why[:90]}")
        seen = watch_serve(record.detections, config.serve_machine, live_hit_ns)
        start_ns = min(each.t_ns for each in record.detections) if record.detections else 0
        for camera_id, state in seen.furthest.items():
            hit = seen.hits.get(camera_id)
            if hit is None:
                print(f"    {camera_id}: got to {state}")
                continue
            bounce = "" if hit.bounce_t_ns is None else f"{(hit.bounce_t_ns - start_ns) / 1e9:.2f}"
            print(
                f"    {camera_id}: hit at {(hit.contact_t_ns - start_ns) / 1e9:.2f} s "
                f"(bounce {bounce or 'not seen'}, held {hit.was_held}) {'+'.join(hit.evidence)}"
            )
    if labelled:
        print(f"{agree} of {labelled} labelled serves match")
