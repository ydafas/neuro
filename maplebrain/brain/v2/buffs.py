"""brain-v2 BUFFS: recast our buffs (Iron Body, Rage, Magic Guard ...) before they run out.

Config `Combat.buffs` = [{"name", "key", "secs", "mp"}] (the settings window / --buff NAME:KEY:SECS[:MP]). Each buff
is cast at the start of a hunt (one after the other) and again `secs` minus a varied margin later. A cast only goes out when it can't
cost a swing or a jump:
  - on the ground, not on a rope or in the air, and no travel move under way except walking;
  - our swing is over (a key-down during a swing is ignored by the game);
  - MP affords it (exact MP from the HUD; unknown MP: cast anyway).
After the press the brain stands still for CAST_S (the cast animation; keys pressed then are dropped) and the
weapon's next decision waits for it. One buff per CAST window: several due at once go one after the other.
Nothing on screen confirms a cast, so a missed one (knocked back mid-press) shows only as the buff running out
early; the varied margin recasts well before the end. A pause (game not focused) doesn't restart the timers: the
game's clock keeps running, and recasting everything after every alt-tab would waste MP.
Stats: buffs_cast. Mode (ticks log): BUFF.
"""

CAST_S = (0.75, 0.95)            # s the cast animation takes (keys pressed meanwhile are dropped)
MARGIN_S = (4.0, 9.0)            # s before a buff runs out that it's recast (varied: not on the same beat each time)
TAP_S = 0.09


class Buffs:
    def __init__(self, cfg, hz, stats, say):
        self.cfg, self.hz, self.stats, self.say = cfg, hz, stats, say
        self.list = [b for b in (cfg.combat.buffs or []) if b.get("key") and float(b.get("secs", 0)) > 0]
        self.due = {i: 0.0 for i in range(len(self.list))}     # buff index -> recast from then on
        self.until = -9.0                                       # casting: stand still until then

    def _between(self, lo, hi):
        return self.hz.between(lo, hi) if self.hz is not None else lo

    def casting(self, now) -> bool:
        return now < self.until

    def step(self, now, obs, s, driver, weapon, travelling: bool) -> bool:
        """Cast one due buff if it's safe now. True = casting (the brain stands still and presses nothing else)."""
        if self.casting(now):
            driver.hold(set())
            return True
        if not self.list or s is None or s.state != "ground" or travelling or weapon.swinging(now):
            return False
        due = [i for i, t in self.due.items() if t <= now]
        if not due:
            return False
        i = min(due, key=lambda j: self.due[j])
        b = self.list[i]
        if obs.mp_now is not None and obs.mp_now < int(b.get("mp", 0) or 0):
            return False                                        # no MP for it: the MP potion reflex comes first
        if not driver.tap(b["key"], TAP_S):
            return False
        driver.hold(set())
        cast = self._between(*CAST_S)
        self.until = now + cast
        weapon.next_at = max(weapon.next_at, self.until)        # no attack press inside the cast
        secs = float(b["secs"])
        self.due[i] = now + max(secs - self._between(*MARGIN_S), min(secs, 5.0))
        self.stats["buffs_cast"] += 1
        self.say(f"buff {b.get('name') or b['key']} ({b['key']}), next in {self.due[i] - now:.0f}s")
        return True
