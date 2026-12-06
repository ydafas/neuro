"""brain-v2 LOOT (v2/loot.py): after OUR kill, walk over where the mob died pressing pickup, stop past it, a short
burst more. Only on our platform, only with --loot, never before the drop is on the ground."""
from types import SimpleNamespace

from maplebrain.brain.v2.loot import Loot
from maplebrain.config import Config
from maplebrain.humanize import Humanizer


class FakeDriver:
    def __init__(self):
        self.held, self.taps = set(), []

    def hold(self, keys):
        self.held = set(keys)

    def tap(self, key, secs, after=0.0):
        self.taps.append(key)
        return True

    def busy(self, key=None):
        return False


def _cfg(loot=True):
    cfg = Config()
    cfg.perception.loot = loot
    return cfg


def _me(x, platform=3, state="ground"):
    return SimpleNamespace(x=x, y=500, platform=platform, state=state)


def _loot(loot=True):
    import collections
    return Loot(_cfg(loot), Humanizer(seed=1), collections.Counter(), lambda m: None)


def _kill(x, platform=3):
    return {"id": 7, "x": x, "y": 500, "platform": platform, "state": "dying"}


def _walk_until_done(lt, d, x, now, speed=125.0, dt=0.05, limit=200):
    """Steps loot with a simple walker: holding left/right moves x at `speed` px/s."""
    for _ in range(limit):
        if not lt.active():
            return x, now
        lt.step(now, _me(x), d)
        x += speed * dt * (("right" in d.held) - ("left" in d.held))
        now += dt
    raise AssertionError("loot never finished")


def test_walks_over_the_kill_spot_pressing_pickup_then_bursts():
    lt, d = _loot(), FakeDriver()
    lt.died(10.0, _kill(400), _me(300))
    assert not lt.wants(10.1, _me(300), 120)                  # the death animation: no drop yet
    assert lt.wants(11.5, _me(300), 120) and lt.dir == 1
    x, _ = _walk_until_done(lt, d, 300.0, 11.5)
    assert 400 + 10 <= x <= 400 + 40                          # stopped a little past the spot
    assert d.taps.count("z") >= 4                             # pressed while crossing, then the burst
    assert d.held == set() and lt.stats["loot_done"] == 1 and not lt.spots


def test_standing_on_the_spot_just_presses():
    lt, d = _loot(), FakeDriver()
    lt.died(0.0, _kill(205), _me(200))
    assert lt.wants(2.0, _me(200), 120) and lt.dir == 0
    x, _ = _walk_until_done(lt, d, 200.0, 2.0)
    assert x == 200.0 and "right" not in d.held and d.taps.count("z") >= 2


def test_off_when_looting_is_off_and_never_on_another_platform():
    off, d = _loot(loot=False), FakeDriver()
    off.died(0.0, _kill(400), _me(300))
    assert not off.spots and not off.wants(5.0, _me(300), 600)
    lt = _loot()
    lt.died(0.0, _kill(400, platform=9), _me(300))
    assert not lt.wants(5.0, _me(300, platform=3), 600)       # it fell on another platform: left there
    assert not lt.wants(5.0, _me(300, state="air"), 600)


def test_far_spots_wait_for_an_idle_moment_and_old_ones_are_forgotten():
    lt = _loot()
    lt.died(0.0, _kill(600), _me(300))
    assert not lt.wants(2.0, _me(300), lt.cfg.zones.loot_max)          # 300 px: not while a mob waits elsewhere
    assert lt.wants(2.0, _me(300), lt.cfg.zones.loot_idle_max)         # nothing to fight: go
    lt.end()
    assert not lt.wants(lt.cfg.timing.loot_memory_s + 1, _me(300), 600)  # forgotten


def test_gives_up_when_stuck():
    lt, d = _loot(), FakeDriver()
    lt.died(0.0, _kill(400), _me(300))
    assert lt.wants(2.0, _me(300), 120)
    t = 2.0
    while lt.active() and t < 20:
        lt.step(t, _me(300), d)                                 # never moves (a wall, knocked back)
        t += 0.1
    assert not lt.active() and lt.stats["loot_gave_up"] == 1 and t < 2.0 + lt.cfg.timing.loot_timeout_s + 0.5


def test_one_walk_clears_two_kills_close_together():
    lt, d = _loot(), FakeDriver()
    lt.died(0.0, _kill(400), _me(300))
    lt.died(0.1, _kill(430), _me(300))
    assert lt.wants(2.0, _me(300), 120)
    _walk_until_done(lt, d, 300.0, 2.0)
    assert not lt.spots
