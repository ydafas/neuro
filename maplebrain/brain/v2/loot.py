"""brain-v2 LOOT: pick up what our kills drop (`--loot`; off = a pet picks up, as before).

No item pictures needed: a mob's drops land in a row within ~SPREAD px of where it died, and the ledger knows where
each death was (the track's map x and platform). In Classic World you only see your own drops, so a death right
next to us counts even when the ledger couldn't credit the last hit to us (NEAR_DEATH).

THE SWEEP (live, runs/v2/20261206_140613_1: pressing Z where we stood picked up only what lay under us; the rest of
a kill's row stayed on the ground): once the death animation is over (`Timing.drop_delay_s`), ONE walk in ONE
direction through the row, like a player (runs/v2/20261206_142455_1: backing up to the row's near end first, then
turning to sweep, was most of the bot's back-and-forth: 'turns, walks a step, walks back' - the user):
    direction  toward the spot (the drops lie ahead: we killed the mob in front of us); standing on the spot
               (within ON_SPOT px), toward the next target (or the way we face): no turn after the sweep
    approach   walk toward the row (outside it), pressing pickup once over it
    sweep      on through to the row's far end (spot + SPREAD), pressing pickup at every chance (the game picks up
               one item per press, whatever lies under us then); the walk key comes up SLIDE px early (we slide on)
    tail       stand, a short burst more (the slide carried us over the last items)
Drops not on the ground yet (the death animation, ~1 s) are WAITED for when the alternative is leaving: the bot
left the platform for the next target 0.5 s before its kill's drops appeared (same run, 26.3 s).

ON THE WAY (the user's own play, runs/play/20261206_145401_1, An Empty House: 90 of 145 pickup presses were made
while walking - to the next mob, along the platform - at 34 presses/min; the bot's separate loot walks took 31 % of
its run): whenever the brain walks for any reason (a trip, roaming, stepping up to a mob) over the row of a spot
whose drops are down, pickup is pressed; walking right across the row clears the spot - no separate loot walk.
Drops are waited for only when there's nothing to fight on our platform.

Rules:
  - only spots on the platform we stand on (no trips for loot); the row is cut at the platform's ends (EDGE px in):
    a kill by a wall put the sweep's far end inside it and the bot walked into the wall for up to 5 s
    (runs/v2/20261206_144649_1, An Empty House's left wall: 6 times in 4 min);
  - a walk that stops moving (STUCK_S without STUCK_PX of progress) ends: the sweep counts as done, an approach is
    given up;
  - the brain asks only when no mob is within Zones.mob_over_loot and our swing is over: fighting comes first;
  - a spot is given up after `Timing.loot_timeout_s` (knocked away, stuck) and forgotten after MEMORY_S;
  - a fight that interrupts the tail (the row already crossed) counts the sweep as done;
  - a finished sweep clears every other spot inside the stretch it covered.
Modes (ticks log): LOOT, timings.v2.loot = wait / approach / sweep / tail. Stats: loot_spots, loot_done (sweeps),
loot_cleared (spots covered), loot_gave_up, loot_presses, loot_waits, loot_stuck, loot_passed / loot_walk_presses
(on the way).
"""
from dataclasses import dataclass

SPREAD = 55                     # px each side of the death spot a kill's drops can lie (a row of 2-5 items, ~25 px
                                # apart, alternating sides; Zones.loot_spread)
SLIDE = 18                      # px we slide on after the walk key comes up at walking speed (live: 16-48 px)
ON_SPOT = 20                    # px: standing this close to the spot, the sweep goes the way we want to go next
NEAR_DEATH = 250                # px: a death this close on our platform is ours even if the ledger didn't credit it
WAIT_S = 1.6                    # s: a spot whose drops appear within this is waited for rather than left
MEMORY_S = 60.0                 # s a spot is remembered: drops lie on the ground for minutes, and in a busy spot the
                                # fights come first (sim: at 20 s, 4-7 of 14-16 spots expired before their turn)
EDGE = 8                        # px inside a platform's open end: the row stops there (don't walk off)
EDGE_WALL = 45                  # px inside an end that's a wall: our body stops ~40 px short of it (An Empty House:
                                # platform 93 ends at -1209, we stood against the wall at -1169..-1174)
STUCK_PX = 4                    # a walk that moves less than this ...
STUCK_S = 0.45                  # ... in this long is stuck (a wall, a mob in the way)
TAIL = (1, 2)                   # presses after stopping
GAP = (0.12, 0.2)               # s between tail presses
SETTLE = (0.1, 0.16)            # s after stopping before the tail
TAP_S = 0.07


@dataclass(eq=False)
class Spot:
    x: float                    # map x where the mob died
    platform: int | None
    ready: float                # its drops are on the ground from then on
    until: float                # forgotten then
    entered: int | None = None  # on the way: the side (+1 right / -1 left) we walked into its row from


class Loot:
    def __init__(self, cfg, hz, stats, say, nav=None):
        self.cfg, self.hz, self.stats, self.say, self.nav = cfg, hz, stats, say, nav
        self.moved_x, self.moved_t = None, 0.0     # stuck check: where / when the walk last made progress
        self.spots: list[Spot] = []
        self.cur: Spot | None = None
        self.phase = None           # wait / approach / sweep / tail
        self.a = self.b = 0.0       # the row's near end (approach goal) and far end (sweep goal)
        self.dir = 0                # sweep direction
        self.since = 0.0
        self.left = 0               # tail presses still to go
        self.next_tap = 0.0

    @property
    def on(self) -> bool:
        return bool(self.cfg.perception.loot)

    def _between(self, lo, hi):
        return self.hz.between(lo, hi) if self.hz is not None else lo

    def died(self, now, m: dict, s, ours: bool = True) -> None:
        """A mob turned dying: its drops will lie around its x. Deaths the ledger didn't credit to us count only
        right next to us on our platform."""
        if not self.on:
            return
        platform = m.get("platform")
        if platform is None and s is not None and abs(m.get("y", 0) - s.y) < 30:
            platform = s.platform                       # dying in a hop / knocked up, on our level
        if not ours and (s is None or platform != s.platform or abs(m["x"] - s.x) > NEAR_DEATH):
            return
        t = self.cfg.timing
        self.spots.append(Spot(m["x"], platform, now + self._between(t.drop_delay_s, t.drop_delay_s + 0.3),
                               now + MEMORY_S))
        self.stats["loot_spots"] += 1

    def active(self) -> bool:
        return self.cur is not None

    def on_the_way(self, now, s, driver, walk: int) -> None:
        """The brain is walking (`walk` = +1 right / -1 left) for its own reasons: press pickup over a ready spot's
        row; crossing the whole row (from one side to past the spot's middle by SPREAD - 15) clears it."""
        if not self.on or not walk or s is None or s.state != "ground" or self.cur is not None:
            return
        for p in [p for p in self.spots if p.platform == s.platform and p.ready <= now]:
            d = s.x - p.x
            if abs(d) > SPREAD:
                if getattr(p, "entered", None) is not None and (d > 0) == (p.entered > 0):
                    p.entered = None                      # left the row the way we came in
                continue
            if getattr(p, "entered", None) is None:
                p.entered = -walk                         # the side we came in from
            if driver.tap(self.cfg.keys.pickup, TAP_S):
                self.stats["loot_presses"] += 1
                self.stats["loot_walk_presses"] += 1
            if walk * d >= SPREAD - 15 and p.entered == -walk:
                self.spots.remove(p)                      # walked right across it
                self.stats["loot_cleared"] += 1
                self.stats["loot_passed"] += 1

    def wants(self, now, s, limit: float, prefer: int = 0, mobs_here: bool = False) -> bool:
        """Should LOOT drive this tick? `limit` = how far (px) a spot may be; `prefer` = the way we'd go next (+1 right,
        -1 left: toward the target, else the way we face), used when we stand right on the spot; `mobs_here` = a live
        mob on our platform (then drops still falling aren't waited for: fight, pick them up on the way)."""
        if not self.on:
            return False
        self.spots = [p for p in self.spots if p.until > now]
        if self.cur is not None and self.cur not in self.spots:
            self.cur = None
        if self.cur is not None:
            return s is not None
        self.phase = None
        if s is None or s.state != "ground" or s.platform is None:
            return False
        here = [p for p in self.spots if p.platform == s.platform and abs(p.x - s.x) <= limit + SPREAD]
        ready = [p for p in here if p.ready <= now]
        if not ready:
            if not mobs_here and any(p.ready - now <= WAIT_S for p in here):
                self.phase = "wait"                      # its drops appear in a moment: don't walk off
                self.stats["loot_waits"] += 1
                return True
            return False
        self.cur = min(ready, key=lambda p: abs(p.x - s.x))
        self._plan(s.x, prefer)
        self.since = now
        return True

    def _plan(self, x, prefer=0):
        """One direction through the row: toward the spot; on the spot, the way we go next. Ends at the far end."""
        sp = self.cur.x
        if abs(sp - x) > ON_SPOT:
            self.dir = 1 if sp > x else -1
        else:
            self.dir = prefer or 1
        self.a, self.b = sp - self.dir * SPREAD, sp + self.dir * SPREAD
        p = self.nav.platforms.get(self.cur.platform) if self.nav is not None else None
        if p is not None:                                # the row ends where the platform does (walls, edges)
            lo = p.left + (EDGE if getattr(p, "open_left", True) else EDGE_WALL)
            hi = p.right - (EDGE if getattr(p, "open_right", True) else EDGE_WALL)
            self.a, self.b = min(max(self.a, lo), hi), min(max(self.b, lo), hi)
        self.phase = "approach" if self.dir * (self.a - x) > 0 else "sweep"     # outside the row: walk up to it
        self.moved_x = None

    def end(self, driver=None) -> None:
        """Stop looting (a fight comes first, a pause). In the tail the row is already crossed: that's done."""
        if self.cur is not None and self.phase == "tail":
            self._done(self.cur)
        self.cur, self.phase = None, None
        if driver is not None:
            driver.hold(set())

    def _done(self, sp):
        self.stats["loot_done"] += 1
        lo, hi = min(self.a, self.b), max(self.a, self.b)
        keep = [p for p in self.spots if p is not sp and not (p.platform == sp.platform and lo + 20 <= p.x <= hi - 20)]
        self.stats["loot_cleared"] += len(self.spots) - len(keep)
        self.spots = keep

    def _press(self, driver):
        if driver.tap(self.cfg.keys.pickup, TAP_S):
            self.stats["loot_presses"] += 1

    def step(self, now, s, driver) -> None:
        if self.phase == "wait":
            driver.hold(set())
            return
        sp = self.cur
        if sp is None:
            return
        if now - self.since > self.cfg.timing.loot_timeout_s or (s is not None and s.state == "ground"
                                                                 and s.platform not in (None, sp.platform)):
            self.stats["loot_gave_up"] += 1
            self.say(f"loot at x {sp.x:.0f}: gave up")
            self.spots.remove(sp)
            self.phase = None
            self.end(driver)
            return
        x = s.x if s is not None else sp.x
        over_row = abs(x - sp.x) <= SPREAD
        if self.phase in ("approach", "sweep"):          # stuck against something: stop walking into it
            if self.moved_x is None or abs(x - self.moved_x) >= STUCK_PX:
                self.moved_x, self.moved_t = x, now
            elif now - self.moved_t > STUCK_S:
                self.stats["loot_stuck"] += 1
                if self.phase == "approach":
                    self.spots.remove(sp)
                    self.phase = None
                    self.end(driver)
                    return
                self.phase, self.left = "tail", int(round(self._between(*TAIL)))
                self.next_tap = now + self._between(*SETTLE)
        walk = {"right" if self.dir > 0 else "left"}
        if self.phase == "approach":                     # up to the row; never back (one direction throughout)
            if self.dir * (self.a - x) <= 0:
                self.phase = "sweep"
            else:
                driver.hold(walk)
                if over_row:
                    self._press(driver)
                return
        if self.phase == "sweep":
            self._press(driver)
            if self.dir * (self.b - x) <= SLIDE:         # the slide carries us the rest of the way
                driver.hold(set())
                self.phase, self.left = "tail", int(round(self._between(*TAIL)))
                self.next_tap = now + self._between(*SETTLE)
            else:
                driver.hold(walk)
            return
        driver.hold(set())                               # tail: stand and press
        if self.left > 0 and now >= self.next_tap and driver.tap(self.cfg.keys.pickup, TAP_S):
            self.left -= 1
            self.stats["loot_presses"] += 1
            self.next_tap = now + self._between(*GAP)
        if self.left <= 0 and not driver.busy(self.cfg.keys.pickup):
            self._done(sp)
            self.cur, self.phase = None, None
