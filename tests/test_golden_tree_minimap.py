"""Yellow in the map picture itself is not our dot. An Empty House (map 10001002) has a golden tree on its minimap:
the dot finder saw two yellow blobs on every frame, gave no position, and the bot stood idle for minutes while the
potion reflex kept drinking (runs/v2/20261206_144047_1). Fixtures: the screen's top-left 220x200 of frames 300 (us
near the tree) and 1200 (us on the left)."""
from pathlib import Path

import cv2
import pytest

from maplebrain.config import Config
from maplebrain.nav.localize import MinimapLocator
from maplebrain.nav.navmap import NavMap
from maplebrain.perception import hud

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets" / "mcw"
FX = ROOT / "tests" / "fixtures" / "golden_tree_minimap"


def _located(name):
    cfg = Config()
    loc = MinimapLocator.for_map(10001002, ASSETS, cfg.nav, NavMap.for_map(10001002, ASSETS, cfg.nav))
    frame = cv2.imread(str(FX / f"{name}.png"))
    assert loc.calibrate(frame)
    return loc, frame


@pytest.mark.parametrize("name, platform", [("on_the_right", 109), ("on_the_left", 93)])
def test_the_tree_is_set_aside_and_our_dot_gives_a_platform(name, platform):
    loc, frame = _located(name)
    box = loc.dot_box()
    assert hud.minimap_dot(frame, box) is None                        # before: two yellow blobs, no answer
    dot = hud.minimap_dot(frame, box, ignore=loc.scenery_yellow(box))
    assert dot is not None and loc.where(dot).platform == platform


def test_the_last_dot_breaks_a_tie():
    loc, frame = _located("on_the_right")
    box = loc.dot_box()
    ours = hud.minimap_dot(frame, box, ignore=loc.scenery_yellow(box))
    assert hud.minimap_dot(frame, box, prev=(ours[0] + 3, ours[1] - 2)) == ours
