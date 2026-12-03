"""Quick checks that the shipped model and pipeline work.  Run:  python3 -m pytest -q tests  (or python3 tests/test_smoke.py)"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "model"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from thangaball import ballprep  # noqa: E402
from thangaball.detector import BallInspector  # noqa: E402


def _first(cls):
    return sorted((ROOT / "model" / "data" / "prepared" / cls).glob("*.png"))[0]


def test_find_ball_on_prepared_crop():
    a = cv2.cvtColor(cv2.imread(str(_first("good"))), cv2.COLOR_BGR2RGB)
    b = ballprep.find_ball(a)
    assert b is not None
    # the wide crops are 336 px with the ball centred, radius 98.8 px
    assert abs(b.x - 168) < 10 and abs(b.y - 168) < 10 and abs(b.r - 98.8) < 12


def test_inspector_runs_and_decides():
    insp = BallInspector()
    a = cv2.cvtColor(cv2.imread(str(_first("good"))), cv2.COLOR_BGR2RGB)
    r = insp.inspect_frame(a, {"index": 0, "axis": "X", "ball_deg": 0.0})
    assert r.status in ("OK", "DEFECT") and np.isfinite(r.score)
    v = insp.ball_verdict([r, r], expected_frames=2)
    assert v["verdict"] in ("OK", "REWORK")


def test_no_ball_is_rework():
    insp = BallInspector()
    blank = np.full((400, 400, 3), 90, np.uint8)
    r = insp.inspect_frame(blank)
    assert r.status == "NO_BALL"
    assert insp.ball_verdict([r])["verdict"] == "REWORK"


def test_missing_pictures_is_rework():
    insp = BallInspector()
    a = cv2.cvtColor(cv2.imread(str(_first("good"))), cv2.COLOR_BGR2RGB)
    r = insp.inspect_frame(a)
    assert insp.ball_verdict([r], expected_frames=38)["verdict"] == "REWORK"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
