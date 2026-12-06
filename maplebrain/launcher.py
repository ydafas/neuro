"""Settings window: weapon, keys, potions and options, then Start / Stop the bot.

    .venv\\Scripts\\pythonw -m maplebrain.launcher        (or tools\\windows\\gui.cmd)

Choices are saved to settings.json (config.load_player reads it, so `start.ps1` and the CLI use them too). Start runs
`python -m maplebrain serve runs\\v2 --brain v2 ...` with these settings in its own console window; F7 / F8 in the
game start and stop hunts as before. Stop ends that process and sends a key-up for every key the bot uses, so
nothing stays held. The window reopens itself as Administrator: the game runs elevated, and so must anything that
sends it keys (the bot it starts, and the key-ups).
"""
import ctypes
import os
import subprocess
import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from .config import PLAYER, load_player, save_player

ROOT = Path(__file__).resolve().parents[1]
WEAPONS = [                         # (attacks.json type, what to pick it for)
    ("swordOL", "One-handed sword (OL)"),
    ("swordOS", "One-handed sword (OS)"),
    ("swordTL", "Two-handed sword (TL)"),
    ("swordTS", "Two-handed sword (TS)"),
    ("axe", "Axe"),
    ("mace", "Blunt weapon / mace"),
    ("spear", "Spear"),
    ("poleArm", "Polearm"),
    ("barehands", "Bare hands"),
]
SPEEDS = ["usual for the weapon"] + [str(i) for i in range(2, 10)]
QUICKSLOT_KEYS = ["insert", "home", "pageup", "delete", "end", "pagedown", "shift", "ctrl"]   # perception/hud.SLOTS
HOTKEYS = [f"f{i}" for i in range(1, 13)]
NONE = "(none)"
BUFF_ROWS = 4


def _keys():
    from .keyboard import EXTENDED, SCAN
    return sorted(SCAN) + sorted(EXTENDED)


def is_admin() -> bool:
    try:
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except (AttributeError, OSError):
        return True                 # not Windows: nothing to elevate


def relaunch_as_admin() -> bool:
    exe = sys.executable.replace("python.exe", "pythonw.exe")
    r = ctypes.windll.shell32.ShellExecuteW(None, "runas", exe, "-m maplebrain.launcher", str(ROOT), 1)
    return r > 32


def reach_text(weapon: str, speed) -> str:
    try:
        from .brain.reach import Reach
        r = Reach(weapon, attack_speed=speed)
        sure, maybe = r.vs(2)                                       # vs a Snail
        return (f"reach vs a Snail {sure.lo:.0f}-{sure.hi:.0f} px (maybe to {maybe.hi:.0f}), "
                f"swing {r.swing_s:.2f} s at speed {r.attack_speed}")
    except Exception as e:          # noqa: BLE001 - shown, not fatal
        return f"(reach unknown: {e})"


def build_command(v: dict) -> list:
    """The serve command line for settings `v`."""
    py = ROOT / ".venv" / "Scripts" / "python.exe"
    cmd = [str(py if py.exists() else sys.executable), "-m", "maplebrain", "serve", str(ROOT / "runs" / "v2"),
           "--brain", "v2", "--weapon", v["weapon"],
           "--attack", v.get("skill") or v["attack"], "--basic-attack", v["attack"],
           "--jump", v["jump"], "--pickup", v["pickup"],
           "--hp-potion", v["hp_potion"], "--mp-potion", v["mp_potion"],
           "--hp-potion-at", f"{v['hp_potion_at']:.2f}", "--mp-potion-at", f"{v['mp_potion_at']:.2f}",
           "--hp-stop", f"{v['hp_stop']:.2f}", "--start-key", v["start"], "--stop-key", v["stop"]]
    if v.get("attack_speed"):
        cmd += ["--attack-speed", str(v["attack_speed"])]
    if v.get("skill"):
        cmd += ["--skill-mp", str(int(v.get("skill_mp") or 0))]
    if v.get("crowd_skill"):
        cmd += ["--crowd-skill", v["crowd_skill"], "--crowd-mp", str(int(v.get("crowd_mp") or 0)),
                "--crowd-min", str(int(v.get("crowd_min") or 2))]
    for b in v.get("buffs") or []:
        name = "".join(ch for ch in (b.get("name") or "buff") if ch.isalnum()) or "buff"
        cmd += ["--buff", f"{name}:{b['key']}:{int(b['secs'])}:{int(b.get('mp') or 0)}"]
    cmd.append("--loot" if v.get("loot") else "--no-loot")
    cmd.append("--frames" if v.get("frames") else "--no-frames")
    return cmd


class Launcher(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("maplebrain")
        self.resizable(False, False)
        self.proc = None
        v = load_player()
        self.vars = {}
        pad = {"padx": 6, "pady": 3}

        def section(text, row, col=0):
            f = ttk.LabelFrame(self, text=text)
            f.grid(row=row, column=col, sticky="new", padx=8, pady=4)
            return f

        def combo(parent, r, label, key, values, width=12, value=None):
            ttk.Label(parent, text=label).grid(row=r, column=0, sticky="w", **pad)
            var = tk.StringVar(value=value if value is not None else str(v[key]))
            ttk.Combobox(parent, textvariable=var, values=values, width=width, state="readonly").grid(
                row=r, column=1, sticky="w", **pad)
            self.vars[key] = var
            return var

        def percent(parent, r, label, key):
            ttk.Label(parent, text=label).grid(row=r, column=0, sticky="w", **pad)
            var = tk.IntVar(value=round(100 * float(v[key])))
            ttk.Spinbox(parent, from_=0, to=95, increment=5, textvariable=var, width=6).grid(
                row=r, column=1, sticky="w", **pad)
            ttk.Label(parent, text="%").grid(row=r, column=2, sticky="w")
            self.vars[key] = var

        w = section("Character", 0)
        labels = [lbl for _, lbl in WEAPONS]
        current = next((lbl for t, lbl in WEAPONS if t == v["weapon"]), labels[0])
        self.weapon = combo(w, 0, "Weapon", "weapon_label", labels, width=26, value=current)
        self.speed = combo(w, 1, "Attack speed", "speed_label", SPEEDS, width=26,
                           value=str(v["attack_speed"]) if v.get("attack_speed") else SPEEDS[0])
        self.reach = tk.StringVar()
        ttk.Label(w, textvariable=self.reach, foreground="gray30").grid(row=2, column=0, columnspan=3, sticky="w",
                                                                         **pad)
        ttk.Label(w, text="Attack speed: leave it on 'usual' unless you know your weapon's (2 fastest - 9); a Booster "
                          "takes 2 off.",
                  foreground="gray30", wraplength=380).grid(row=3, column=0, columnspan=3, sticky="w", **pad)
        self.weapon.trace_add("write", lambda *a: self._show_reach())
        self.speed.trace_add("write", lambda *a: self._show_reach())
        self._show_reach()

        k = section("Keys (as set in the game)", 1)
        keys = _keys()
        combo(k, 0, "Normal attack", "attack", keys)
        combo(k, 1, "Jump", "jump", keys)
        combo(k, 2, "Pick up", "pickup", keys)

        def number(parent, r, c, key, lo, hi, step=1, width=5):
            var = tk.IntVar(value=int(v.get(key) or 0))
            ttk.Spinbox(parent, from_=lo, to=hi, increment=step, textvariable=var, width=width).grid(
                row=r, column=c, sticky="w", **pad)
            self.vars[key] = var

        sk = section("Attack skills (optional)", 0, col=1)
        opt_keys = [NONE] + keys
        for c, text in enumerate(("", "Key", "MP cost")):
            ttk.Label(sk, text=text, foreground="gray30").grid(row=0, column=c, sticky="w", **pad)
        ttk.Label(sk, text="Main skill (Power Strike)").grid(row=1, column=0, sticky="w", **pad)
        self.vars["skill"] = tk.StringVar(value=v["skill"] or NONE)
        ttk.Combobox(sk, textvariable=self.vars["skill"], values=opt_keys, width=8, state="readonly").grid(
            row=1, column=1, sticky="w", **pad)
        number(sk, 1, 2, "skill_mp", 0, 999)
        ttk.Label(sk, text="Crowd skill (Slash Blast)").grid(row=2, column=0, sticky="w", **pad)
        self.vars["crowd_skill"] = tk.StringVar(value=v["crowd_skill"] or NONE)
        ttk.Combobox(sk, textvariable=self.vars["crowd_skill"], values=opt_keys, width=8, state="readonly").grid(
            row=2, column=1, sticky="w", **pad)
        number(sk, 2, 2, "crowd_mp", 0, 999)
        ttk.Label(sk, text="Use the crowd skill at this many mobs in reach").grid(row=3, column=0, columnspan=2,
                                                                                  sticky="w", **pad)
        number(sk, 3, 2, "crowd_min", 2, 10)
        ttk.Label(sk, text="The main skill falls back to the normal attack while MP can't pay for it (and the MP "
                           "potion is drunk if you have one).", foreground="gray30", wraplength=360).grid(
            row=4, column=0, columnspan=3, sticky="w", **pad)

        bf = section("Buffs (recast before they run out)", 1, col=1)
        for c, text in enumerate(("Name", "Key", "Lasts (s)", "MP")):
            ttk.Label(bf, text=text, foreground="gray30").grid(row=0, column=c, sticky="w", **pad)
        saved = list(v.get("buffs") or [])
        self.buff_rows = []
        for r in range(BUFF_ROWS):
            b = saved[r] if r < len(saved) else {}
            name = tk.StringVar(value=b.get("name", ""))
            key = tk.StringVar(value=b.get("key") or NONE)
            secs = tk.IntVar(value=int(b.get("secs", 0) or 0))
            mp = tk.IntVar(value=int(b.get("mp", 0) or 0))
            ttk.Entry(bf, textvariable=name, width=14).grid(row=r + 1, column=0, sticky="w", **pad)
            ttk.Combobox(bf, textvariable=key, values=opt_keys, width=8, state="readonly").grid(
                row=r + 1, column=1, sticky="w", **pad)
            ttk.Spinbox(bf, from_=0, to=3600, increment=10, textvariable=secs, width=6).grid(
                row=r + 1, column=2, sticky="w", **pad)
            ttk.Spinbox(bf, from_=0, to=999, increment=1, textvariable=mp, width=5).grid(
                row=r + 1, column=3, sticky="w", **pad)
            self.buff_rows.append((name, key, secs, mp))
        ttk.Label(bf, text="'Lasts' = the duration in the skill's tooltip at your skill level (update it when you "
                           "level the skill). Leave Key on (none) for unused rows.", foreground="gray30",
                  wraplength=360).grid(row=BUFF_ROWS + 1, column=0, columnspan=4, sticky="w", **pad)

        p = section("Potions (keys must be on the quickslot bar)", 2)
        combo(p, 0, "HP potion key", "hp_potion", QUICKSLOT_KEYS)
        percent(p, 1, "Drink HP below", "hp_potion_at")
        combo(p, 2, "MP potion key", "mp_potion", QUICKSLOT_KEYS)
        percent(p, 3, "Drink MP below", "mp_potion_at")
        percent(p, 4, "Stop if no HP potions and HP below", "hp_stop")

        o = section("Options", 2, col=1)
        for r, (key, text) in enumerate((("loot", "Pick up drops after kills"),
                                         ("frames", "Save every 3rd frame of each hunt (for checking runs)"))):
            var = tk.BooleanVar(value=bool(v[key]))
            ttk.Checkbutton(o, text=text, variable=var).grid(row=r, column=0, columnspan=3, sticky="w", **pad)
            self.vars[key] = var
        combo(o, 2, "Start hunt key", "start", HOTKEYS, width=6)
        combo(o, 3, "Stop hunt key", "stop", HOTKEYS, width=6)

        b = ttk.Frame(self)
        b.grid(row=4, column=0, columnspan=2, sticky="ew", padx=8, pady=8)
        ttk.Button(b, text="Save", command=self.save).pack(side="left", padx=4)
        self.start_btn = ttk.Button(b, text="Start bot", command=self.start)
        self.start_btn.pack(side="left", padx=4)
        self.stop_btn = ttk.Button(b, text="Stop bot", command=self.stop, state="disabled")
        self.stop_btn.pack(side="left", padx=4)
        self.status = tk.StringVar(value="Not running")
        ttk.Label(self, textvariable=self.status, foreground="gray20", wraplength=760).grid(
            row=5, column=0, columnspan=2, sticky="w", padx=12, pady=(0, 8))
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(1000, self._poll)

    # ---- settings ----
    def _weapon(self) -> str:
        return next(t for t, lbl in WEAPONS if lbl == self.weapon.get())

    def _speed(self):
        s = self.speed.get()
        return int(s) if s.isdigit() else None

    def _show_reach(self):
        self.reach.set(reach_text(self._weapon(), self._speed()))

    def values(self) -> dict:
        v = dict(PLAYER)
        for key, var in self.vars.items():
            if key in PLAYER:
                v[key] = var.get()
        for key in ("hp_potion_at", "mp_potion_at", "hp_stop"):
            try:
                v[key] = max(0, min(95, int(self.vars[key].get()))) / 100
            except (tk.TclError, ValueError):               # a half-typed number: keep the saved one
                v[key] = load_player()[key]
        v["weapon"], v["attack_speed"], v["basic_attack"] = self._weapon(), self._speed(), v["attack"]
        for key in ("skill", "crowd_skill"):
            v[key] = "" if v[key] == NONE else v[key]
        for key in ("skill_mp", "crowd_mp", "crowd_min"):
            try:
                v[key] = max(0, int(self.vars[key].get()))
            except (tk.TclError, ValueError):
                v[key] = int(load_player()[key] or 0)
        buffs = []
        for name, key, secs, mp in self.buff_rows:
            try:
                b = {"name": name.get().strip(), "key": key.get(), "secs": max(0, int(secs.get())),
                     "mp": max(0, int(mp.get()))}
            except (tk.TclError, ValueError):
                continue
            if b["key"] != NONE and b["secs"] > 0:
                buffs.append(b)
        v["buffs"] = buffs
        return v

    def save(self) -> dict | None:
        v = self.values()
        if v["start"] == v["stop"]:
            messagebox.showerror("maplebrain", "The start and stop keys must be different.")
            return None
        used = [v["attack"], v["jump"], v["pickup"], v.get("skill"), v.get("crowd_skill"),
                *(b["key"] for b in v["buffs"])]
        used = [k for k in used if k]
        dup = sorted({k for k in used if used.count(k) > 1})
        if dup:
            messagebox.showerror("maplebrain", f"These keys are used twice: {', '.join(dup)}.")
            return None
        if v["hp_potion"] == v["mp_potion"]:
            if not messagebox.askyesno("maplebrain", "HP and MP potions use the same key. Save anyway?"):
                return None
        save_player(v)
        self.status.set(f"Saved to {Path('settings.json')}." + (" Restart the bot to use them." if self.proc else ""))
        return v

    # ---- the bot ----
    def start(self):
        v = self.save()
        if v is None or self.proc is not None:
            return
        flags = getattr(subprocess, "CREATE_NEW_CONSOLE", 0)
        self.proc = subprocess.Popen(build_command(v), cwd=str(ROOT), creationflags=flags)
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.status.set(f"Bot running in its own window. Click the game, press {v['start'].upper()} to hunt, "
                        f"{v['stop'].upper()} to stop hunting.")

    def stop(self):
        if self.proc is None:
            return
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self._release_keys()
        self._stopped("Stopped.")

    def _release_keys(self):
        """The bot was ended from outside: whatever it held down must come up."""
        try:
            from .keyboard import EXTENDED, SCAN, _send
        except Exception:           # noqa: BLE001 - not Windows
            return
        v = self.values()
        for key in {"left", "right", "up", "down", v["attack"], v["jump"], v["pickup"], v["hp_potion"],
                    v["mp_potion"], v.get("skill"), v.get("crowd_skill"), *(b["key"] for b in v["buffs"])}:
            if key in SCAN or key in EXTENDED:
                _send(key, up=True)

    def _stopped(self, text):
        self.proc = None
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self.status.set(text)

    def _poll(self):
        if self.proc is not None and self.proc.poll() is not None:
            self._release_keys()
            self._stopped(f"The bot window closed (exit code {self.proc.returncode}).")
        self.after(1000, self._poll)

    def on_close(self):
        if self.proc is not None and self.proc.poll() is None:
            if not messagebox.askyesno("maplebrain", "The bot is running. Stop it and close?"):
                return
            self.stop()
        self.destroy()


def main():
    if os.name == "nt" and not is_admin() and "--no-elevate" not in sys.argv:
        if relaunch_as_admin():
            return
        messagebox.showwarning("maplebrain", "Not running as Administrator: the bot's keys won't reach the game.")
    Launcher().mainloop()


if __name__ == "__main__":
    main()
