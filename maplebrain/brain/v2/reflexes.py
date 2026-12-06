"""brain-v2 reflexes, first every tick: HP / MP potions (varied cooldowns), the stops, and which attack key to use
(the plain attack when MP can't pay for the skill and there are no MP potions - the user's default: potions are
expensive).

POTIONS THAT DON'T WORK (runs/v2/20261206_150452_1): the first 15 HP potion presses healed +100 each, the next 64
healed nothing - the potions had run out, but the quickslot still read 'filled', so the HP stop (no potions + HP low)
never came; the bot fought 7-9 mobs at 2-8 % HP, died, and walked about dead for 50 s. Now every drink is checked:
no gain (EFFECT HP / MP within CHECK_S) DUD_LIMIT times in a row -> that potion counts as gone (said once); with it
gone the stops apply. A gone potion is tried again every RETRY_S (refilled slot). HP 0 = dead: stop at once.
"""

CHECK_S = 1.4                   # s after a drink to see its effect (the HUD numbers update within ~0.5 s)
DUD_LIMIT = 3                   # drinks in a row with no effect -> the potion is gone
RETRY_S = 30.0                  # a gone potion is tried again this often (the slot may have been refilled)


class Reflexes:
    def __init__(self, cfg, hz, stats, say):
        self.cfg, self.hz, self.stats, self.say = cfg, hz, stats, say
        self.potion_t = {"hp": 0.0, "mp": 0.0}
        self.pending = {}                       # kind -> (t drunk, value before) awaiting its effect
        self.duds = {"hp": 0, "mp": 0}           # drinks in a row with no effect
        self.gone_at = {"hp": None, "mp": None}  # when the potion was declared gone

    def gone(self, kind, now) -> bool:
        t = self.gone_at[kind]
        return t is not None and now - t < RETRY_S

    def have(self, kind, now, slot) -> bool:
        """Potions of `kind` usable: the quickslot isn't empty and drinking still works."""
        return bool(slot) and not self.gone(kind, now)

    def _check(self, now, obs):
        """Did the last drink of each kind do anything?"""
        for kind, cur, mx in (("hp", obs.hp_now, getattr(obs, "hp_max", None)),
                              ("mp", obs.mp_now, getattr(obs, "mp_max", None))):
            if kind not in self.pending or cur is None:
                continue
            t, before = self.pending[kind]
            effect = max(10, 0.04 * mx) if mx else 10
            if cur - before >= effect:                   # it worked
                del self.pending[kind]
                self.duds[kind], self.gone_at[kind] = 0, None
            elif now - t > CHECK_S:                      # nothing: a dud
                del self.pending[kind]
                self.duds[kind] += 1
                if self.duds[kind] >= DUD_LIMIT and self.gone_at[kind] is None:
                    self.gone_at[kind] = now
                    self.stats[f"{kind}_potions_gone"] += 1
                    self.say(f"{kind.upper()} potions seem to be out: {DUD_LIMIT} drinks, no {kind.upper()} gained "
                             f"(the quickslot still looks filled)")
                elif self.duds[kind] >= DUD_LIMIT:
                    self.gone_at[kind] = now             # the retry failed too

    def step(self, now, obs, driver) -> str | None:
        """Drink when needed; returns a stop reason (dead, HP low with no working potions) or None."""
        c, k = self.cfg.safety, self.cfg.keys
        self._check(now, obs)
        if obs.hp_now is not None and obs.hp_now <= 0:
            return "HP 0: dead"
        if obs.hp_now is not None and obs.hp < c.hp_stop and not self.have("hp", now, obs.hp_potions):
            why = "HP potions not working (out?)" if obs.hp_potions else "no HP potions"
            return f"HP {obs.hp:.0%} and {why}"
        for kind, share, at, slot, key in (("hp", obs.hp, c.hp_potion_at, obs.hp_potions, k.hp_potion),
                                           ("mp", obs.mp, c.mp_potion_at, obs.mp_potions, k.mp_potion)):
            cur = obs.hp_now if kind == "hp" else obs.mp_now
            short = kind == "mp" and self.skill_short(obs)       # MP under the skill's cost counts as low too: else
            retry = self.gone_at[kind] is not None and not self.gone(kind, now)   # stuck between them
            if cur is not None and (share < at or short) and slot and (not self.gone(kind, now) or retry) \
                    and now >= self.potion_t[kind] and kind not in self.pending:
                driver.tap(key, self.hz.between(0.06, 0.12))
                self.potion_t[kind] = now + self.hz.between(1.5, 3.0)
                self.pending[kind] = (now, cur)
                if retry:
                    self.duds[kind] = DUD_LIMIT - 1          # one more dud and it's gone again
                self.stats[f"{kind}_potions"] += 1
                self.say(f"{kind.upper()} {share:.0%} -> {kind.upper()} potion ({key})")
        return None

    def skill_short(self, obs) -> bool:
        """The attack is a skill (its key isn't the plain attack's) and the exact MP can't pay for it."""
        k = self.cfg.keys
        return k.attack != k.basic_attack and obs.mp_now is not None and obs.mp_now < self.cfg.combat.skill_mp

    def attack_key(self, obs, crowd: int = 0) -> str:
        """The key for the next swing. `crowd` = live mobs in reach: the crowd skill (Slash Blast) from crowd_min on,
        if MP affords it. MP under the skill's cost -> the plain attack (with MP potions the reflex drinks meanwhile;
        a skill pressed without the MP for it does nothing in the game)."""
        c, k = self.cfg.combat, self.cfg.keys
        if c.crowd_key and crowd >= c.crowd_min and (obs.mp_now is None or obs.mp_now >= c.crowd_mp):
            return c.crowd_key
        if self.skill_short(obs):
            return k.basic_attack
        return k.attack
