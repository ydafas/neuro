"""brain-v2 (M2: combat + loot after our kills; no patrol plan yet). This file only WIRES the parts; no rules live here.

Every tick `step(now, obs, s, driver)` (obs = the Perceiver's Obs with tracks in obs.mobs, s = our SelfState,
driver = runtime/keys.KeyDriver or a fake):

    reflexes   (v2/reflexes.py)   potions, HP stop, which attack key
    ledger     (v2/ledger.py)     track history, kills by our last hit, contested mobs, swing outcomes
    scene      (v2/scene.py)      us + every live mob relative to us, once per tick; Facing
    breaks     (v2/breaks.py)     short beats after a fight, a real break every few minutes at a safe spot
    targeting  (v2/targeting.py)  one score per mob = a sum of named terms; keep / switch / none; locked mid-fight
    weapon     (v2/combat.py)     WHEN TO HIT: one press per swing, the next decided after the swing on fresh evidence
    footwork   (v2/combat.py)     fighting here: a rule table (turn / brace / wait / fight / approach / stand)
    trips      (v2/trips.py)      target elsewhere: Travel (M1); nothing to fight: roam (until M3)
    loot       (v2/loot.py)       (--loot) pickup pressed whenever we walk over our drops; a sweep of the row when
                                  nothing else takes us there; our platform only
    buffs      (v2/buffs.py)      recast Combat.buffs before they run out, between swings, on the ground

The attack logic end to end (reach -> scene -> targeting -> here -> weapon/footwork -> ledger): v2/combat.py's doc.

The decision each tick, in order (step):
    a buff due, on the ground, our swing over, not mid-jump                     -> BUFF: its key, stand for the cast
    a beat / break going on, or one starting now (never mid-fight, never in the air) -> BREAK: no keys
    target on our platform, or the one we're engaged on and still in keep reach  -> LOCAL: weapon + footwork
    our swing still going (its mob died / moved off)                            -> LOCAL: stand, weapon only
    (--loot; no mob within Zones.mob_over_loot; once looting: contact + 25)     -> LOOT: one walk through the drops
             drops of our kills on our platform, nearer than the target (_loot_limit); drops due within 1.6 s: wait
    (--loot) the target on our platform, farther out                            -> LOCAL
    target elsewhere                                                            -> TRAVEL; press the attack only while
                                                                                   the trip is walking
    nothing to fight                                                            -> ROAM / IDLE

Modes (ticks log): LOCAL (fighting here) / LOOT / BUFF / TRAVEL (going to the target) / ROAM / IDLE / BREAK.
How to change behaviour: a score term, a rule in a table, a state, or a parameter with its data source - never a
special case in here.
"""
import collections

from .reach import Reach
from .v2.breaks import Breaks
from .v2.buffs import Buffs
from .v2.combat import Footwork, Weapon
from .v2.ledger import Ledger
from .v2.loot import Loot
from .v2.reflexes import Reflexes
from .v2.scene import Facing, Scene
from .v2.targeting import Targeting
from .v2.trips import Trips


class BrainV2:
    def __init__(self, cfg, nav, hz, reach: Reach | None = None, log=None):
        self.cfg, self.nav, self.hz = cfg, nav, hz
        self.reach = reach or Reach(cfg.combat.weapon, attack_speed=cfg.combat.attack_speed)
        self.say = log or (lambda msg: None)
        self.stats = collections.Counter()
        self.face = Facing(hz)
        self.reflexes = Reflexes(cfg, hz, self.stats, self.say)
        self.ledger = Ledger(self.reach, self.stats, self.say)
        self.targeting = Targeting(nav, hz, self.ledger, self.stats, self.say)
        self.weapon = Weapon(cfg, hz, self.reflexes, self.ledger, self.stats, self.face, self.reach.swing_s)
        self.footwork = Footwork(nav, hz, self.face, self.stats)
        self.trips = Trips(nav, hz, {"jump": cfg.keys.jump}, cfg.keys.jump, self.targeting, self.stats, self.say)
        self.breaks = Breaks(nav, hz, self.stats, self.say)
        self.loot = Loot(cfg, hz, self.stats, self.say, nav)
        self.buffs = Buffs(cfg, hz, self.stats, self.say)
        self.mode = "IDLE"
        self.scene = None

    # the parts' state, by the names the tests / tools / logs use
    @property
    def facing(self):
        return self.face.dir

    @facing.setter
    def facing(self, d):
        self.face.dir = d

    @property
    def target(self):
        return self.targeting.target

    @property
    def travel(self):
        return self.trips.travel

    def reset(self, driver):
        """After a pause (focus lost): no trip, no target, not engaged; pick afresh."""
        self.weapon.stop()
        self.trips.end(driver)
        self.loot.end()
        self.targeting.target = None

    def step(self, now, obs, s, driver) -> str | None:
        """One tick. Returns a stop reason (safety) or None."""
        self.weapon.last = None
        stop = self.reflexes.step(now, obs, driver)
        if stop:
            driver.release_all()
            return stop
        if s is None:
            self.weapon.stop()
            driver.hold(set())
            return None
        self.ledger.update(now, obs)
        for m, ours in self.ledger.new_deaths:
            self.loot.died(now, m, s, ours)
        self.face.from_keys(getattr(driver, "want", None) or set(), now)
        sc = self.scene = Scene.build(now, obs, s, self.face.dir, self.reach, self.face.turning(now))
        walking = self.trips.running and self.trips.walking(s)
        if self.buffs.step(now, obs, s, driver, self.weapon, travelling=self.trips.running and not walking):
            if self.trips.running:
                self.trips.end(driver)                   # a walk interrupted for the cast: replanned next tick
                driver.hold(set())
            self.mode = "BUFF"
            return None
        if self.breaks.resting(sc, self.weapon.busy(now), obs.hp_now):
            self.trips.end(driver)
            self.loot.end()
            driver.hold(set())
            self.mode = "BREAK"
            return None
        tg = self.targeting
        tg.lock = self.weapon.engaged                    # None when not engaged (it died / got away / no swing)
        if tg.due(now) and s.state != "air" and (s.state == "ground" or not self.trips.running):
            tg.pick(sc)
        x = tg.current(sc)
        fighting = x is not None and self.weapon.engaged == x.id and sc.in_reach(x, keep=True)
        z = self.cfg.zones                               # a loot walk under way: only a mob about to touch us stops it
        near = z.contact + 25 if self.loot.active() else z.mob_over_loot   # (no flip-flop at the 140 px line)
        close = x is not None and (fighting or (x.here and abs(x.dx) <= near))
        if close or (x is not None and x.here and not self.loot.on):    # fight it from here (engaged: wherever)
            self.trips.end(driver)
            self.loot.end()
            self.mode = "LOCAL"
            self.weapon.step(sc, obs, driver, target=x.id)
            self.footwork.step(sc, x, tg.standoff, driver, swinging=self.weapon.swinging(now))
        elif self.weapon.swinging(now):                  # our swing is still going: stay, no trip
            self.trips.end(driver)
            self.mode = "LOCAL"
            driver.hold(set())
            self.weapon.step(sc, obs, driver, target=x.id if x is not None else None)
        elif self.loot.wants(now, s, self._loot_limit(x), prefer=((x.dx > 0) - (x.dx < 0)) if x is not None
                             else self.face.dir, mobs_here=any(m.here for m in sc.mobs)):
            self.trips.end(driver)                       # our kills' drops on this platform: walk over them first
            self.mode = "LOOT"                           # (a mob within mob_over_loot is fought first, above)
            self.loot.step(now, s, driver)
            self.weapon.step(sc, obs, driver, allowed=False)
        elif x is not None and x.here:                   # the target is on our platform, farther out: go fight it
            self.trips.end(driver)
            self.mode = "LOCAL"
            self.weapon.step(sc, obs, driver, target=x.id)
            self.footwork.step(sc, x, tg.standoff, driver, swinging=self.weapon.swinging(now))
        elif x is not None:                              # go to it, swinging at whatever is in reach on the way
            st = self.trips.go(now, s, driver, ("target", x.id), x.platform, tg.goal_x(x, s))
            if st is not None:
                self.mode = "TRAVEL"
            self.weapon.step(sc, obs, driver, allowed=st == "run" and self.trips.walking(s), target=x.id)
            self.trips.settle(now, st)
        else:                                            # nothing to fight: roam
            mode, st = self.trips.roam(now, s, driver)
            if mode is not None:
                self.mode = mode
            self.weapon.step(sc, obs, driver, allowed=self.trips.travel is None or self.trips.walking(s))
            self.trips.settle(now, st)
        if self.mode != "LOOT":
            self._loot_on_the_way(now, s, driver)
        return None

    def _loot_on_the_way(self, now, s, driver):
        """Whatever we walk for, press pickup over our drops (the user loots while walking: v2/loot.py)."""
        want = getattr(driver, "want", None) or set()
        self.loot.on_the_way(now, s, driver, ("right" in want) - ("left" in want))

    def _loot_limit(self, x) -> float:
        """How far (px) we walk for our drops: anywhere in idle reach with nothing to fight; drops nearer than the
        target on our platform (at least loot_max); half the idle reach before a trip to another platform."""
        z = self.cfg.zones
        if x is None:
            return z.loot_idle_max
        if x.here:
            return max(z.loot_max, abs(x.dx))
        return z.loot_idle_max / 2

    def snapshot(self) -> dict:
        """Per tick, for ticks.jsonl."""
        tr, tg = self.trips.travel, self.targeting
        return {"mode": self.mode, "target": tg.target, "swing": self.weapon.last,
                "cost": None if tg.cost is None else round(tg.cost, 2), "standoff": round(tg.standoff),
                "facing": self.face.dir, "weapon": self.weapon.state, "footwork": self.footwork.state,
                "rest": self.breaks.kind, "loot": self.loot.phase,
                "travel": None if tr is None else {"dst": tr.dst, "move": tr.move.kind if tr.move else None,
                                                   "phase": tr.move.phase if tr.move else None}}
