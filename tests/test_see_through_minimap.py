"""Classic World's minimap window is see-through: the scenery behind shows through the canvas picture. Recorded on
Snail Hunting Ground I (map 40, runs/v2/20261206_125623_1): over a pale sky the canvas matched 0.29-0.30 for 54 s
(below canvas_score 0.4: no map position, the bot stood idle), over dark foliage 0.41. The window itself was measured
at the same spot in every frame, so a weak match that sits exactly where the window puts the canvas is accepted.
Fixtures: the screen's top-left 260x240 of frames 564 (pale sky) and 1032 (dark foliage)."""
from pathlib import Path

import cv2
import pytest

from maplebrain.config import Config
from maplebrain.nav.localize import MinimapLocator, find_window
from maplebrain.nav.navmap import NavMap

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets" / "mcw"
FX = ROOT / "tests" / "fixtures" / "see_through_minimap"


def _locator():
    cfg = Config()
    return MinimapLocator.for_map(40, ASSETS, cfg.nav, NavMap.for_map(40, ASSETS, cfg.nav))


@pytest.mark.parametrize("name", ["pale_sky", "dark_foliage"])
def test_canvas_is_found_over_any_scenery(name):
    frame = cv2.imread(str(FX / f"{name}.png"))
    loc = _locator()
    assert loc.calibrate(frame)
    win = find_window(frame)
    assert abs(loc.origin[0] - win.x) < 1.5 and abs(loc.origin[1] - win.y) < 1.5


def test_same_spot_and_position_from_both_frames():
    origins = []
    for name in ("pale_sky", "dark_foliage"):
        loc = _locator()
        loc.calibrate(cv2.imread(str(FX / f"{name}.png")))
        origins.append(loc.origin)
    assert abs(origins[0][0] - origins[1][0]) < 1 and abs(origins[0][1] - origins[1][1]) < 1


def test_a_weak_match_away_from_the_window_is_still_refused():
    loc = _locator()
    frame = cv2.imread(str(FX / "pale_sky.png"))
    win = find_window(frame)
    assert not loc._where_window_puts_it(win, win.x + 12, win.y)
    assert not loc._where_window_puts_it(None, win.x, win.y)
