"""The fourth kind of Lie Detector: a WHITE title bar with dark 'LIE DETECTOR' (runs/v2/20261206_153816_1). The bot
missed its guide panel and its quiz for 47 s and hunted on; the account was sent to the Truth Booth. Fixtures: the
guide panel (788 s), the quiz window (830 s), and a whole frame of the same map without either (773 s)."""
from pathlib import Path

import cv2

from maplebrain.perception.liedetector import LieDetector

ROOT = Path(__file__).resolve().parents[1]
FX = ROOT / "tests" / "fixtures" / "lie_detector_white"


def _ld():
    return LieDetector.load(ROOT / "assets", background=False)


def test_guide_panel_and_quiz_are_seen():
    ld = _ld()
    for name in ("guide_panel.png", "quiz_window.png"):
        assert ld.seen(cv2.imread(str(FX / name))), name


def test_a_frame_without_it_is_not():
    ld = _ld()
    s, _ = ld.score(cv2.imread(str(FX / "no_lie_detector.jpg")))
    assert s < 0.7
