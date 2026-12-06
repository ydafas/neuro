"""brain-v2 skills: the attack skill and its MP (reflexes.attack_key), the crowd skill (Slash Blast) and buffs
(v2/buffs.py)."""
import collections
from types import SimpleNamespace

from maplebrain.brain.v2.buffs import Buffs
from maplebrain.brain.v2.reflexes import Reflexes
from maplebrain.config import Config
from maplebrain.humanize import Humanizer


def _cfg(attack="q", basic="ctrl", skill_mp=8, crowd=None, crowd_mp=12, crowd_min=2, buffs=()):
    cfg = Config()
    cfg.keys.attack, cfg.keys.basic_attack = attack, basic
    cfg.combat.skill_mp, cfg.combat.crowd_key = skill_mp, crowd
    cfg.combat.crowd_mp, cfg.combat.crowd_min = crowd_mp, crowd_min
    cfg.combat.buffs = list(buffs)
    return cfg


def _obs(mp_now=100, mp=0.8, mp_potions=True, hp=0.9):
    return SimpleNamespace(hp=hp, hp_now=int(hp * 100), mp=mp, mp_now=mp_now, hp_potions=True, mp_potions=mp_potions)


class Drv:
    def __init__(self):
        self.taps, self.held = [], set()

    def tap(self, key, secs, after=0.0):
        self.taps.append(key)
        return True

    def hold(self, keys):
        self.held = set(keys)


def _reflexes(cfg):
    return Reflexes(cfg, Humanizer(seed=1), collections.Counter(), lambda m: None)


def test_attack_skill_until_mp_runs_short_then_the_normal_attack_and_a_potion():
    r, d = _reflexes(_cfg()), Drv()
    assert r.attack_key(_obs(mp_now=50)) == "q"
    assert r.attack_key(_obs(mp_now=5)) == "ctrl"                      # Power Strike can't fire with 5 MP
    r.step(0.0, _obs(mp_now=5, mp=0.4), d)                             # 40 %: above the drink line, below the cost
    assert r.cfg.keys.mp_potion in d.taps


def test_normal_attack_only_never_drinks_for_a_skill():
    r, d = _reflexes(_cfg(attack="ctrl", basic="ctrl")), Drv()
    assert r.attack_key(_obs(mp_now=0)) == "ctrl"
    r.step(0.0, _obs(mp_now=3, mp=0.4), d)
    assert not d.taps


def test_crowd_skill_with_enough_mobs_and_mp():
    r = _reflexes(_cfg(crowd="w", crowd_mp=12, crowd_min=2))
    assert r.attack_key(_obs(mp_now=50), crowd=1) == "q"
    assert r.attack_key(_obs(mp_now=50), crowd=3) == "w"
    assert r.attack_key(_obs(mp_now=10), crowd=3) == "q"               # no MP for Slash Blast: Power Strike


def _buffs(*items):
    return Buffs(_cfg(buffs=items), Humanizer(seed=1), collections.Counter(), lambda m: None)


def _ground():
    return SimpleNamespace(state="ground")


def _weapon(swing_end=-9.0):
    return SimpleNamespace(swinging=lambda now: now < swing_end, next_at=-9.0)


def test_buffs_cast_one_after_another_then_again_before_they_run_out():
    b, d, w = _buffs({"name": "Iron Body", "key": "f1", "secs": 120, "mp": 6},
                     {"name": "Rage", "key": "f2", "secs": 200, "mp": 0}), Drv(), _weapon()
    t = 0.0
    while t < 400:
        b.step(t, _obs(), _ground(), d, w, travelling=False)
        t = round(t + 0.05, 2)
    assert d.taps[:2] == ["f1", "f2"]                                   # both at the start, one per cast window
    assert 3 <= d.taps.count("f1") <= 4 and 2 <= d.taps.count("f2") <= 3   # every ~111-116 s / ~191-196 s
    assert w.next_at > 0                                                 # the weapon waited for the cast


def test_no_buff_mid_swing_in_the_air_on_a_trip_or_without_mp():
    b, d = _buffs({"name": "Iron Body", "key": "f1", "secs": 120, "mp": 6}), Drv()
    assert not b.step(0.0, _obs(), _ground(), d, _weapon(swing_end=0.5), travelling=False)
    assert not b.step(0.0, _obs(), SimpleNamespace(state="air"), d, _weapon(), travelling=False)
    assert not b.step(0.0, _obs(), _ground(), d, _weapon(), travelling=True)
    assert not b.step(0.0, _obs(mp_now=3), _ground(), d, _weapon(), travelling=False)
    assert not d.taps
    assert b.step(0.0, _obs(), _ground(), d, _weapon(), travelling=False) and d.taps == ["f1"]
    assert b.step(0.3, _obs(), _ground(), d, _weapon(), travelling=False)   # still casting: stand still
    assert d.taps == ["f1"] and d.held == set()
