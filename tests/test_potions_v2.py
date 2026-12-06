"""Potions that stop working (runs/v2/20261206_150452_1): 15 HP potions healed +100 each, the next 64 healed nothing
(out, the quickslot still read 'filled'); the HP stop never came and the character died. Every drink is checked now."""
import collections
from types import SimpleNamespace

from maplebrain.brain.v2.reflexes import CHECK_S, DUD_LIMIT, RETRY_S, Reflexes
from maplebrain.config import Config
from maplebrain.humanize import Humanizer


class Drv:
    def __init__(self):
        self.taps = []

    def tap(self, key, secs, after=0.0):
        self.taps.append(key)
        return True


def _obs(hp, mp=200, hp_max=600, mp_max=287, slots=True):
    return SimpleNamespace(hp=hp / hp_max, hp_now=hp, hp_max=hp_max, mp=mp / mp_max, mp_now=mp, mp_max=mp_max,
                           hp_potions=slots, mp_potions=slots)


def _reflexes():
    cfg = Config()
    cfg.safety.hp_potion_at, cfg.safety.hp_stop = 0.5, 0.45
    return Reflexes(cfg, Humanizer(seed=1), collections.Counter(), lambda m: None), cfg.keys.hp_potion


def test_working_potions_keep_working():
    r, key = _reflexes()
    d, hp, t = Drv(), 200, 0.0
    while t < 30:
        n = d.taps.count(key)
        assert r.step(t, _obs(hp), d) is None
        if d.taps.count(key) > n:
            hp = min(600, hp + 100)
        hp = max(1, hp - 2)                                    # taking hits
        t += 0.1
    assert d.taps.count(key) >= 2 and not r.gone("hp", t)


def test_potions_that_heal_nothing_count_as_gone_and_the_hp_stop_comes():
    r, key = _reflexes()
    d, t, stop = Drv(), 0.0, None
    while t < 30 and stop is None:
        stop = r.step(t, _obs(200), d)                         # 33 %: every drink heals nothing
        t += 0.1
    assert stop is not None and "not working" in stop
    assert d.taps.count(key) == DUD_LIMIT
    assert t < DUD_LIMIT * (3.0 + CHECK_S) + 1


def test_dead_stops_at_once_even_with_potions():
    r, _ = _reflexes()
    assert r.step(0.0, _obs(0), Drv()) == "HP 0: dead"


def test_a_gone_potion_is_tried_again_later_and_refilled_works():
    r, key = _reflexes()
    d, t = Drv(), 0.0
    r.cfg.safety.hp_stop = 0.0                                 # keep going to see the retry
    while not r.gone("hp", t) and t < 30:
        r.step(t, _obs(280), d)
        t += 0.1
    n = d.taps.count(key)
    t2 = t + 5
    r.step(t2, _obs(280), d)
    assert d.taps.count(key) == n                              # gone: no presses
    t3 = t + RETRY_S + 0.1
    r.step(t3, _obs(280), d)                                   # retry press
    assert d.taps.count(key) == n + 1
    r.step(t3 + 0.5, _obs(380), d)                             # it healed: refilled
    assert not r.gone("hp", t3 + 0.6) and r.duds["hp"] == 0
