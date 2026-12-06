"""python -m maplebrain run <out_dir> [--seconds 60] [--attack KEY] [--jump shift]
   python -m maplebrain assets build [--export DIR]   (game data from the client export, see assets/README.md)

Must run elevated (the game is elevated; Windows drops simulated keys from a lower-integrity process).
"""
import argparse
import sys
from pathlib import Path

from .config import _player as PLAYER, PLAYER_KEYS, PLAYER_WEAPON, Combat, Keys, Perception


def parse_buffs(items) -> list:
    """["IronBody:f1:120:6", ...] -> [{"name", "key", "secs", "mp"}] (MP optional)."""
    out = []
    for item in items or []:
        parts = item.split(":")
        if len(parts) not in (3, 4):
            raise SystemExit(f"--buff wants NAME:KEY:SECS[:MP], got {item!r}")
        out.append({"name": parts[0], "key": parts[1].lower(), "secs": float(parts[2]),
                    "mp": int(parts[3]) if len(parts) == 4 else 0})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="maplebrain")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="hunt live (elevated)")
    r.add_argument("out", type=Path)
    r.add_argument("--seconds", type=float, default=60)
    r.add_argument("--attack", default=PLAYER["skill"] or PLAYER["attack"], help="the attack key: a skill (Power Strike) or the normal attack")
    r.add_argument("--basic-attack", default=PLAYER["attack"], help="the normal attack, used while MP can't pay for the --attack skill")
    r.add_argument("--skill-mp", type=int, default=PLAYER["skill_mp"] or None, help="MP the --attack skill costs (default: config Combat.skill_mp)")
    r.add_argument("--crowd-skill", default=PLAYER["crowd_skill"] or None, help="a skill for several mobs (Slash Blast), used when --crowd-min mobs are in reach")
    r.add_argument("--crowd-mp", type=int, default=PLAYER["crowd_mp"], help="MP the crowd skill costs")
    r.add_argument("--crowd-min", type=int, default=PLAYER["crowd_min"], help="mobs in reach for the crowd skill")
    r.add_argument("--buff", action="append", default=None, metavar="NAME:KEY:SECS[:MP]", help="a buff to keep up, e.g. IronBody:f1:120:6 (repeat for more; default: the saved settings)")
    r.add_argument("--jump", default=PLAYER_KEYS["jump"])
    r.add_argument("--pickup", default=PLAYER_KEYS["pickup"])
    r.add_argument("--hp-potion", default=PLAYER_KEYS["hp_potion"], help="HP potion key (a quickslot key: insert/home/pageup/delete/end/pagedown/shift/ctrl)")
    r.add_argument("--mp-potion", default=PLAYER_KEYS["mp_potion"], help="MP potion key (a quickslot key)")
    r.add_argument("--hp-potion-at", type=float, default=PLAYER["hp_potion_at"], help="drink below this HP share")
    r.add_argument("--mp-potion-at", type=float, default=PLAYER["mp_potion_at"], help="drink below this MP share")
    r.add_argument("--hp-stop", type=float, default=PLAYER["hp_stop"])
    r.add_argument("--map", type=int, default=None, help="Classic World map id (42 = Snail Hunting Ground III); "
                   "default: recognised from the minimap at the start")
    r.add_argument("--loot", action=argparse.BooleanOptionalAction, default=PLAYER["loot"], help="pick up our kills' drops (--no-loot: a pet does it)")
    r.add_argument("--loot-sight", action="store_true", help="experimental: loot what's seen on the ground")
    r.add_argument("--gpu", action="store_true", help="find mobs on the GPU (whole screen; needs torch + CUDA)")
    r.add_argument("--tracker", action="store_true", help="the brain uses the tracker's tracks (needs --gpu)")
    r.add_argument("--brain", choices=["v1", "v2"], default="v1", help="v2 = brain-v2 combat (implies --gpu)")
    r.add_argument("--weapon", default=PLAYER_WEAPON, help="brain v2: weapon type for the reach (poleArm, spear, ...)")
    r.add_argument("--attack-speed", type=int, default=PLAYER["attack_speed"], help="brain v2: the weapon's attackSpeed, sets the swing "
                   "length (default: the usual one for the type in the client data; a Booster takes 2 off)")
    r.add_argument("--mob-score", type=float, default=None, help="a new mob needs a sighting this good (default "
                   f"{Perception.sprite_score}); mobs already tracked are followed at any score")
    r.add_argument("--no-focus", action="store_true", help="don't bring the game to front; wait for you to")
    r.add_argument("--frames-every", type=int, default=3, help="save every Nth frame (1 = all, for tracker tests)")
    v = sub.add_parser("serve", help=f"stay loaded; {Keys.start.upper()} starts hunting, {Keys.stop.upper()} stops (elevated, game focused)")
    v.add_argument("out", type=Path, nargs="?", default=Path("runs/manual"), help="one folder per hunt in here")
    v.add_argument("--attack", default=PLAYER["skill"] or PLAYER["attack"], help="the attack key: a skill (Power Strike) or the normal attack")
    v.add_argument("--basic-attack", default=PLAYER["attack"], help="the normal attack, used while MP can't pay for the --attack skill")
    v.add_argument("--skill-mp", type=int, default=PLAYER["skill_mp"] or None, help="MP the --attack skill costs (default: config Combat.skill_mp)")
    v.add_argument("--crowd-skill", default=PLAYER["crowd_skill"] or None, help="a skill for several mobs (Slash Blast), used when --crowd-min mobs are in reach")
    v.add_argument("--crowd-mp", type=int, default=PLAYER["crowd_mp"], help="MP the crowd skill costs")
    v.add_argument("--crowd-min", type=int, default=PLAYER["crowd_min"], help="mobs in reach for the crowd skill")
    v.add_argument("--buff", action="append", default=None, metavar="NAME:KEY:SECS[:MP]", help="a buff to keep up, e.g. IronBody:f1:120:6 (repeat for more; default: the saved settings)")
    v.add_argument("--jump", default=PLAYER_KEYS["jump"])
    v.add_argument("--pickup", default=PLAYER_KEYS["pickup"])
    v.add_argument("--hp-potion", default=PLAYER_KEYS["hp_potion"], help="HP potion key (a quickslot key: insert/home/pageup/delete/end/pagedown/shift/ctrl)")
    v.add_argument("--mp-potion", default=PLAYER_KEYS["mp_potion"], help="MP potion key (a quickslot key)")
    v.add_argument("--hp-potion-at", type=float, default=PLAYER["hp_potion_at"], help="drink below this HP share")
    v.add_argument("--mp-potion-at", type=float, default=PLAYER["mp_potion_at"], help="drink below this MP share")
    v.add_argument("--hp-stop", type=float, default=PLAYER["hp_stop"])
    v.add_argument("--map", type=int, default=None, help="fix the map; default: recognised from the minimap on every start")
    v.add_argument("--loot", action=argparse.BooleanOptionalAction, default=PLAYER["loot"], help="pick up our kills' drops (--no-loot: a pet does it)")
    v.add_argument("--loot-sight", action="store_true", help="experimental: loot what's seen on the ground")
    v.add_argument("--gpu", action="store_true", help="find mobs on the GPU (whole screen; needs torch + CUDA)")
    v.add_argument("--tracker", action="store_true", help="the brain uses the tracker's tracks (needs --gpu)")
    v.add_argument("--brain", choices=["v1", "v2"], default="v1", help="v2 = brain-v2 combat (implies --gpu)")
    v.add_argument("--weapon", default=PLAYER_WEAPON, help="brain v2: weapon type for the reach (poleArm, spear, ...)")
    v.add_argument("--attack-speed", type=int, default=PLAYER["attack_speed"], help="brain v2: the weapon's attackSpeed, sets the swing "
                   "length (default: the usual one for the type in the client data; a Booster takes 2 off)")
    v.add_argument("--mob-score", type=float, default=None, help="a new mob needs a sighting this good (default "
                   f"{Perception.sprite_score}); mobs already tracked are followed at any score")
    v.add_argument("--start-key", default=PLAYER["start"])
    v.add_argument("--stop-key", default=PLAYER["stop"])
    v.add_argument("--frames", action=argparse.BooleanOptionalAction, default=PLAYER["frames"], help="also save every 3rd frame (~50 MB per 10 min)")
    v.add_argument("--frames-every", type=int, default=None, help="save every Nth frame (implies --frames; 1 = all)")
    v.add_argument("--observe", action="store_true", help="record only: you play, the bot presses no keys")
    g = sub.add_parser("goto", help="brain-v2 movement test: travel to a platform, or a tour of random goals "
                       "(elevated; implies --gpu)")
    g.add_argument("out", type=Path)
    g.add_argument("--to", type=float, nargs="+", default=None, metavar=("PLATFORM", "X"),
                   help="one trip to this platform id (and x on it), then stop")
    g.add_argument("--seconds", type=float, default=180)
    g.add_argument("--jump", default=PLAYER_KEYS["jump"])
    g.add_argument("--hp-stop", type=float, default=PLAYER["hp_stop"])
    g.add_argument("--map", type=int, default=None)
    g.add_argument("--seed", type=int, default=None)
    g.add_argument("--no-focus", action="store_true")
    g.add_argument("--frames-every", type=int, default=3)
    lm = sub.add_parser("livemap", help="console map of the running hunt (tracks; needs --gpu), redrawn in place")
    lm.add_argument("dir", type=Path, nargs="?", default=Path("runs/manual"),
                    help="a run folder, or a folder of hunts (the newest is followed)")
    lm.add_argument("--every", type=float, default=0.3)
    lm.add_argument("--width", type=int, default=None, help="columns (default: the console's)")
    lm.add_argument("--replay", action="store_true", help="play a recorded run back at real speed")
    lm.add_argument("--speed", type=float, default=1.0)
    lm.add_argument("--t0", type=float, default=0.0, help="--replay: start at this second")
    lm.add_argument("--map", type=int, default=None, help="the map id (default: from the hunt logs)")
    w = sub.add_parser("watch", help="no hunt: siren if the Lie Detector shows up (keep running between runs)")
    w.add_argument("out", type=Path, nargs="?", default=Path("runs/watch"))
    w.add_argument("--seconds", type=float, default=4 * 3600)
    s = sub.add_parser("assets", help="rebuild assets/mcw from the client export (tools/cwdata/export.ps1; "
                       "see assets/README.md)")
    s.add_argument("action", choices=["build"])
    s.add_argument("--export", type=Path, default=None, help="the export folder (default: export.ps1's)")
    a = ap.parse_args(argv)
    if a.cmd == "livemap":
        from .livemap import follow, replay
        if a.replay:
            return replay(a.dir, a.speed, a.every, a.width, a.t0, a.map)
        return follow(a.dir, a.every, a.width, a.map)
    if a.cmd == "watch":
        from .runtime.runner import watch
        return watch(a.out, a.seconds)
    if a.cmd == "goto":
        from .config import Config
        from .keyboard import validate
        from .runtime.goto import goto
        validate(a.jump)
        cfg = Config()
        cfg.keys.jump, cfg.safety.hp_stop, cfg.perception.map_id = a.jump, a.hp_stop, a.map
        to = (int(a.to[0]), a.to[1] if len(a.to) > 1 else None) if a.to else None
        return goto(a.out, cfg, a.seconds, to, focus=not a.no_focus, frames_every=a.frames_every, seed=a.seed)
    if a.cmd == "assets":
        from .gamedata import EXPORT, build
        build(a.export or EXPORT)
        return 0
    if a.cmd in ("run", "serve"):
        from .config import Config
        from .keyboard import validate
        from .runtime.runner import VK, run, serve
        buffs = parse_buffs(a.buff) if a.buff is not None else list(PLAYER["buffs"])
        for k in (a.attack, a.basic_attack, a.jump, a.pickup, a.hp_potion, a.mp_potion,
                  *([a.crowd_skill] if a.crowd_skill else []), *(b["key"] for b in buffs)):
            validate(k)
        cfg = Config()
        cfg.keys.attack, cfg.keys.jump, cfg.keys.pickup, cfg.safety.hp_stop = a.attack, a.jump, a.pickup, a.hp_stop
        cfg.keys.basic_attack = a.basic_attack
        cfg.keys.hp_potion, cfg.keys.mp_potion = a.hp_potion, a.mp_potion
        cfg.safety.hp_potion_at, cfg.safety.mp_potion_at = a.hp_potion_at, a.mp_potion_at
        if a.skill_mp is not None:
            cfg.combat.skill_mp = a.skill_mp
        cfg.combat.crowd_key, cfg.combat.crowd_mp, cfg.combat.crowd_min = a.crowd_skill, a.crowd_mp, a.crowd_min
        cfg.combat.buffs = buffs
        cfg.perception.map_id = a.map
        cfg.perception.loot = a.loot
        cfg.perception.loot_by_sight = a.loot and a.loot_sight
        cfg.perception.gpu = a.gpu or a.brain == "v2"
        cfg.brain, cfg.combat.weapon, cfg.combat.attack_speed = a.brain, a.weapon, a.attack_speed
        if a.mob_score is not None:
            cfg.perception.sprite_score = a.mob_score
        if a.brain == "v2":
            from .brain.reach import Reach
            try:
                Reach(a.weapon)
            except KeyError as e:
                ap.error(str(e))
        if a.tracker and not a.gpu:
            ap.error("--tracker needs --gpu")
        cfg.perception.tracker = a.tracker
        if a.cmd == "run":
            return run(a.out, a.seconds, cfg, focus=not a.no_focus, frames_every=a.frames_every)
        for k in (a.start_key, a.stop_key):
            if k not in VK:
                ap.error(f"hotkeys must be F1-F12, got {k!r}")
        cfg.keys.start, cfg.keys.stop = a.start_key, a.stop_key
        every = a.frames_every if a.frames_every is not None else (3 if a.frames else 0)
        return serve(a.out, cfg, frames=every, observe=a.observe)
    return 2


if __name__ == "__main__":
    sys.exit(main())
