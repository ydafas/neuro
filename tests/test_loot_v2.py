"""brain-v2 LOOT (v2/loot.py): after OUR kill, walk over where the mob died pressing pickup, stop past it, a short
burst more. Only on our platform, only with --loot, never before the drop is on the ground."""
from types import SimpleNamespace

from maplebrain.brain.v2.loot import SPREAD, Loot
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


def test_sweeps_the_whole_row_from_its_near_end_to_its_far_end():
    lt, d = _loot(), FakeDriver()
    lt.died(10.0, _kill(400), _me(300))
    assert lt.wants(10.1, _me(300), 120) and lt.phase == "wait"     # drops not there yet: wait, don't walk off
    assert lt.wants(11.5, _me(300), 120) and lt.phase == "approach"
    xs = []
    x, now = 300.0, 11.5
    for _ in range(300):
        if not lt.active():
            break
        lt.step(now, _me(x), d)
        xs.append((x, lt.phase, len(d.taps)))
        x += 125.0 * 0.05 * (("right" in d.held) - ("left" in d.held))
        now += 0.05
    assert not lt.active() and lt.stats["loot_done"] == 1
    swept = [x for x, ph, _ in xs if ph == "sweep"]
    assert min(swept) <= 400 - SPREAD + 20 and max(swept) >= 400 + SPREAD - 25   # end to end (we slide ~18 px)
    assert d.taps.count("z") >= 8


def _run(lt, d, x, now, limit=300):
    """Steps a loot walk with a simple walker (125 px/s); returns (end x, every held walk direction in order)."""
    dirs = []
    for _ in range(limit):
        if not lt.active():
            break
        lt.step(now, _me(x), d)
        w = ("right" in d.held) - ("left" in d.held)
        if w and (not dirs or dirs[-1] != w):
            dirs.append(w)
        x += 125.0 * 0.05 * w
        now += 0.05
    return x, dirs


def test_one_direction_through_the_row_never_backs_up():
    for start, spot in ((340, 400), (300, 400), (460, 400), (395, 400)):
        lt, d = _loot(), FakeDriver()
        lt.died(0.0, _kill(spot), _me(start))
        assert lt.wants(2.0, _me(start), 300, prefer=1)
        x, dirs = _run(lt, d, float(start), 2.0)
        assert len(dirs) == 1, (start, dirs)                        # no turn, no step back
        assert lt.stats["loot_done"] == 1 and d.taps.count("z") >= 5


def test_standing_on_the_spot_it_sweeps_toward_where_it_goes_next():
    for prefer in (1, -1):
        lt, d = _loot(), FakeDriver()
        lt.died(0.0, _kill(205), _me(200))
        assert lt.wants(2.0, _me(200), 120, prefer=prefer)
        x, dirs = _run(lt, d, 200.0, 2.0)
        assert dirs == [prefer] and abs(x - (205 + prefer * SPREAD)) <= 25


def test_uncredited_death_counts_only_right_next_to_us():
    lt = _loot()
    lt.died(0.0, _kill(400), _me(300), ours=False)
    lt.died(0.0, _kill(900), _me(300), ours=False)                  # 600 px off: someone else's (invisible drops)
    lt.died(0.0, _kill(350, platform=9), _me(300), ours=False)
    assert [p.x for p in lt.spots] == [400]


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
    assert not lt.wants(61.0, _me(300), 600)                            # forgotten


def test_one_walk_clears_two_kills_close_together():
    lt, d = _loot(), FakeDriver()
    lt.died(0.0, _kill(400), _me(300))
    lt.died(0.1, _kill(430), _me(300))
    assert lt.wants(2.0, _me(300), 120)
    _walk_until_done(lt, d, 300.0, 2.0)
    assert not lt.spots


def test_the_row_stops_at_the_platform_end_and_a_stuck_walk_ends():
    """runs/v2/20261206_144649_1: kills by An Empty House's left wall put the sweep's far end inside the wall; the bot
    walked into it for up to 5 s. The row is cut at the platform's end, and a walk that stops moving ends."""
    import collections
    from types import SimpleNamespace as NS
    nav = NS(platforms={3: NS(left=-1209.0, right=-400.0, open_left=False, open_right=True)})
    lt = Loot(_cfg(), Humanizer(seed=1), collections.Counter(), lambda m: None, nav=nav)
    d = FakeDriver()
    lt.died(0.0, _kill(-1150), _me(-1100))
    assert lt.wants(2.0, _me(-1100), 300)
    assert lt.dir == -1 and lt.b == -1209 + 45                     # not -1205 (inside the wall)
    x, now, t_end = -1100.0, 2.0, None
    for _ in range(200):
        if not lt.active():
            t_end = now
            break
        lt.step(now, _me(x), d)
        x = max(x + 125.0 * 0.05 * (("right" in d.held) - ("left" in d.held)), -1172.0)   # the wall
        now += 0.05
    assert t_end is not None and t_end - 2.0 < 2.0 and lt.stats["loot_done"] == 1


def test_a_walk_blocked_from_the_start_gives_up_quickly():
    import collections
    lt, d = _loot(), FakeDriver()
    lt.died(0.0, _kill(600), _me(300))
    assert lt.wants(2.0, _me(300), 400) and lt.phase == "approach"
    now = 2.0
    while lt.active() and now < 4.0:
        lt.step(now, _me(300), d)                                  # a mob or a wall: never moves
        now += 0.05
    assert not lt.active() and now < 2.7 and lt.stats["loot_stuck"] == 1


def test_walking_over_drops_for_another_reason_picks_them_up_and_clears_the_spot():
    """The user loots on the move (runs/play/20261206_145401_1: 90 of 145 pickup presses while walking)."""
    lt, d = _loot(), FakeDriver()
    lt.died(0.0, _kill(400), _me(300))
    x = 300.0
    while x < 520:
        lt.on_the_way(2.0, _me(x), d, walk=1)
        x += 6.0
    assert d.taps.count("z") >= 10 and not lt.spots and lt.stats["loot_passed"] == 1


def test_stepping_into_the_row_and_back_out_doesnt_clear_it():
    lt, d = _loot(), FakeDriver()
    lt.died(0.0, _kill(400), _me(300))
    for x in (350, 360, 370):
        lt.on_the_way(2.0, _me(x), d, walk=1)
    for x in (360, 340, 330):
        lt.on_the_way(2.0, _me(x), d, walk=-1)
    assert len(lt.spots) == 1


def test_no_waiting_for_drops_while_a_mob_is_on_our_platform():
    lt = _loot()
    lt.died(10.0, _kill(400), _me(300))
    assert not lt.wants(10.1, _me(300), 300, mobs_here=True)
    assert lt.wants(10.1, _me(300), 300, mobs_here=False) and lt.phase == "wait"
