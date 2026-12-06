"""brain-v2 reflexes, first every tick: HP / MP potions (varied cooldowns), the HP stop, and which attack key to use
(the plain attack when MP can't pay for the skill and there are no MP potions - the user's default: potions are
expensive)."""


class Reflexes:
    def __init__(self, cfg, hz, stats, say):
        self.cfg, self.hz, self.stats, self.say = cfg, hz, stats, say
        self.potion_t = {"hp": 0.0, "mp": 0.0}

    def step(self, now, obs, driver) -> str | None:
        """Drink when needed; returns a stop reason (HP low, no potions) or None."""
        c, k = self.cfg.safety, self.cfg.keys
        if obs.hp_now is not None and obs.hp < c.hp_stop and not obs.hp_potions:
            return f"HP {obs.hp:.0%} and no HP potions"
        for kind, share, at, have, key in (("hp", obs.hp, c.hp_potion_at, obs.hp_potions, k.hp_potion),
                                           ("mp", obs.mp, c.mp_potion_at, obs.mp_potions, k.mp_potion)):
            known = (obs.hp_now if kind == "hp" else obs.mp_now) is not None
            short = kind == "mp" and self.skill_short(obs)       # MP under the skill's cost counts as low too: else
            if known and (share < at or short) and have and now >= self.potion_t[kind]:   # stuck between them
                driver.tap(key, self.hz.between(0.06, 0.12))
                self.potion_t[kind] = now + self.hz.between(1.5, 3.0)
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
