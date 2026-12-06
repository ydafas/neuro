"""brain-v2 LOOT: pick up what our kills drop (`--loot`; off = a pet picks up, as before).

No item pictures needed: a mob's drops land within `Zones.loot_spread` (~55 px) of where it died (pkg_human3: -20,
+15, +60 px), and the ledger knows where each of OUR kills died (the track's map x and platform). Once its death
animation is over (`Timing.drop_delay_s`), with nothing to fight right here, we walk to the spot pressing pickup as we
cross the drops, stop a little past the spot (a varied `PAST` px, covering the far side of the spread) and press a
short burst more. The game picks up one item per press, so the presses repeat; pressing on bare ground does nothing.

Rules:
  - only spots on the platform we stand on (no trips for loot; a drop on another platform is left);
  - with a target elsewhere, only spots within `Zones.loot_max` (120 px); with nothing to fight, `loot_idle_max`;
  - a spot is given up after `Timing.loot_timeout_s` (knocked away, stuck) and forgotten after `loot_memory_s`;
  - done spots also clear any other spot within the spread (one walk covered both);
  - the brain only asks when nothing is in reach and our swing is over: fighting always comes first.
Modes (ticks log): LOOT. Stats: loot_spots, loot_done (walks), loot_cleared (spots covered), loot_gave_up, loot_presses.
"""
from dataclasses import dataclass

PAST = (15, 30)                 # px: stop this far past the spot (the far side of the spread)
BURST = (2, 3)                  # presses after stopping
GAP = (0.15, 0.26)              # s between burst presses
SETTLE = (0.12, 0.2)            # s after stopping before the burst (the slide ends)
TAP_S = 0.08


def _sign(v):
    return (v > 0) - (v < 0)


@dataclass
class Spot:
    x: float                    # map x where the mob died
    platform: int | None
    ready: float                # its drops are on the ground from then on
    until: float                # forgotten then


class Loot:
    def __init__(self, cfg, hz, stats, say):
        self.cfg, self.hz, self.stats, self.say = cfg, hz, stats, say
        self.spots: list[Spot] = []
        self.cur: Spot | None = None
        self.phase = None           # walk / burst
        self.dir = 0                # +1 walking right, -1 left, 0 already there
        self.past = PAST[0]
        self.since = 0.0
        self.left = 0               # burst presses still to go
        self.next_tap = 0.0

    @property
    def on(self) -> bool:
        return bool(self.cfg.perception.loot)

    def _between(self, lo, hi):
        return self.hz.between(lo, hi) if self.hz is not None else lo

    def died(self, now, m: dict, s) -> None:
        """One of OUR kills turned dying: its drops will lie around its x."""
        if not self.on:
            return
        platform = m.get("platform")
        if platform is None and s is not None and abs(m.get("y", 0) - s.y) < 30:
            platform = s.platform                       # dying in a hop / knocked up, on our level
        t = self.cfg.timing
        self.spots.append(Spot(m["x"], platform, now + self._between(t.drop_delay_s, t.drop_delay_s + 0.3),
                               now + t.loot_memory_s))
        self.stats["loot_spots"] += 1

    def active(self) -> bool:
        return self.cur is not None

    def wants(self, now, s, limit: float) -> bool:
        """Should LOOT drive this tick? `limit` = how far (px) a spot may be (loot_max / loot_idle_max)."""
        if not self.on:
            return False
        self.spots = [p for p in self.spots if p.until > now]
        if self.cur is not None and self.cur not in self.spots:
            self.cur = None
        if self.cur is not None:
            return s is not None
        if s is None or s.state != "ground" or s.platform is None:
            return False
        near = [p for p in self.spots if p.platform == s.platform and p.ready <= now and abs(p.x - s.x) <= limit]
        if not near:
            return False
        self.cur = min(near, key=lambda p: abs(p.x - s.x))
        dx = self.cur.x - s.x
        self.dir = 0 if abs(dx) <= self.cfg.zones.loot_reach else _sign(dx)
        self.past = self._between(*PAST)
        self.phase, self.since = "walk", now
        return True

    def end(self, driver=None) -> None:
        self.cur, self.phase = None, None
        if driver is not None:
            driver.hold(set())

    def step(self, now, s, driver) -> None:
        sp, z = self.cur, self.cfg.zones
        if sp is None:
            return
        if now - self.since > self.cfg.timing.loot_timeout_s or (s is not None and s.platform not in (None, sp.platform)
                                                                 and s.state == "ground"):
            self.stats["loot_gave_up"] += 1
            self.say(f"loot at x {sp.x:.0f}: gave up")
            self.spots.remove(sp)
            self.end(driver)
            return
        pick = self.cfg.keys.pickup
        if self.phase == "walk":
            dx = sp.x - s.x if s is not None else 0.0
            if abs(dx) <= z.loot_spread and driver.tap(pick, TAP_S):     # pick up while crossing the drops
                self.stats["loot_presses"] += 1
            if self.dir == 0 or (self.dir > 0 and dx <= -self.past) or (self.dir < 0 and dx >= self.past):
                driver.hold(set())
                self.phase, self.left = "burst", int(round(self._between(*BURST)))
                self.next_tap = now + self._between(*SETTLE)
            else:
                driver.hold({"right" if self.dir > 0 else "left"})
            return
        driver.hold(set())                                               # burst: stand and press
        if self.left > 0 and now >= self.next_tap and driver.tap(pick, TAP_S):
            self.left -= 1
            self.stats["loot_presses"] += 1
            self.next_tap = now + self._between(*GAP)
        if self.left <= 0 and not driver.busy(pick):
            self.stats["loot_done"] += 1
            keep = [p for p in self.spots if p is not sp and not (p.platform == sp.platform
                                                                  and abs(p.x - sp.x) <= z.loot_spread)]
            self.stats["loot_cleared"] += len(self.spots) - len(keep)
            self.spots = keep
            self.end()
