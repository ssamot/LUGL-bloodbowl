#!/usr/bin/env python3
"""Drefsante AI (Frederic Bair; winner of Bot Bowl IV and V) as a botbowl opponent.

Drefsante is a Java program with a botbowl agent. It is not redistributed here: download the
release from the author's blog (v0.8, April 2025, Java 20; see make drefsante-help; the newest
jar in the folder is used; the bot needs pyjnius),
    https://drefsante.blogspot.com/2022/07/vo4-is-released.html
and put its three files in ext/drefsante/ (or point DREFSANTE_DIR / --drefsante-dir elsewhere):
    bloodbowl-0.4.jar   drefsante_bot.py   drefsante_bot.cfg
It needs a JDK on the PATH (Java 11 for v0.4, Java 20 for v0.7 and v0.8) (the author: add the JDK's bin/ and bin/server/ folders).

    python bridge/drefsante.py            # check the set-up and fill in the .cfg paths
    python bridge/match.py --bot agent:models/check.net --opp drefsante --games 20

The check fills in the two paths the author asks you to edit in drefsante_bot.cfg
(temporaryFolder -> outputs/drefsante_tmp, jarPathName -> the jar), then imports the agent the
way botbowl does and reports the name it registered.
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_DIR = os.environ.get("DREFSANTE_DIR", os.path.join(ROOT, "ext", "drefsante"))

# a JDK that make drefsante put into ext/jdk/current comes first (no system-wide Java needed)
_JDK = os.path.join(ROOT, "ext", "jdk", "current")
if os.path.exists(os.path.join(_JDK, "bin", "java")):
    _home = os.path.realpath(_JDK)
    os.environ["JAVA_HOME"] = _home
    _libs = [os.path.join(_home, "lib", "server"), os.path.join(_home, "bin", "server")]
    os.environ["PATH"] = os.pathsep.join([os.path.join(_home, "bin")] + _libs + [os.environ.get("PATH", "")])
    for _v in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):
        os.environ[_v] = os.pathsep.join(_libs + [os.environ.get(_v, "")])


class SetupError(RuntimeError):
    pass


def _java_version():
    java = shutil.which("java")
    if java is None:
        raise SetupError("no Java: install a JDK (20+ for v0.8; see make drefsante-help), or unpack one as ext/jdk/current")
    out = subprocess.run([java, "-version"], capture_output=True, text=True)
    text = "\n".join(l for l in (out.stderr or out.stdout).splitlines() if not l.startswith("Picked up")).strip()
    m = re.search(r'version "(\d+)(?:\.(\d+))?', text)
    major = None
    if m:
        major = int(m.group(1))
        if major == 1 and m.group(2):  # "1.8" style
            major = int(m.group(2))
    return java, major, text.splitlines()[0] if text else ""


def _fix_cfg(cfg, jar, tmp):
    """Set temporaryFolder and jarPathName in the author's cfg file, whatever its syntax
    (JSON, key=value or key: value); returns a description of what was set."""
    raw = open(cfg, encoding="utf-8", errors="replace").read()
    want = {"temporaryFolder": tmp, "jarPathName": jar}

    def write(text):
        # many match processes start at once: write only when something changes, and atomically,
        # so that no process ever reads a half-written file
        if text != raw:
            part = f"{cfg}.{os.getpid()}.tmp"
            open(part, "w", encoding="utf-8").write(text)
            os.replace(part, cfg)

    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            data.update(want)
            write(json.dumps(data, indent=2))
            return "json"
    except ValueError:
        pass
    out, seen = [], set()
    for line in raw.splitlines():
        m = re.match(r"^(\s*)(temporaryFolder|jarPathName)(\s*[=:]\s*)(.*?)\s*$", line)
        if m:
            key = m.group(2)
            val = want[key]
            quoted = m.group(4)[:1] in ("'", '"')
            q = m.group(4)[:1] if quoted else ""
            line = f"{m.group(1)}{key}{m.group(3)}{q}{val}{q}"
            seen.add(key)
        out.append(line)
    for key in want:
        if key not in seen:
            out.append(f"{key}={want[key]}")
    # the bot reads config['setup'][...]: the keys must sit under a [setup] header
    if not any(l.strip() == "[setup]" for l in out):
        out = ["[setup]"] + [l for l in out if not l.strip().startswith("[")]
    write("\n".join(out) + "\n")
    return "key=value"


def setup(dirpath=None, quiet=False):
    """Check the files and Java, fill in the cfg. Returns (dir, jar, cfg)."""
    d = os.path.abspath(dirpath or DEFAULT_DIR)
    if not os.path.isdir(d):
        raise SetupError(f"{d} does not exist: download the Drefsante Bot Bowl release (see bridge/drefsante.py) and unzip it there")
    bot = os.path.join(d, "drefsante_bot.py")
    # several releases side by side: the newest (bloodbowl-0.8.jar over bloodbowl-0.4.jar)
    def ver(p):
        m = re.search(r"(\d+)\.(\d+)", os.path.basename(p))
        return (int(m.group(1)), int(m.group(2))) if m else (0, 0)
    jars = sorted(glob.glob(os.path.join(d, "*.jar")), key=ver)[::-1]
    cfgs = sorted(glob.glob(os.path.join(d, "*.cfg")))
    missing = [n for n, ok in (("drefsante_bot.py", os.path.exists(bot)), ("a .jar file", jars), ("a .cfg file", cfgs)) if not ok]
    if missing:
        raise SetupError(f"{d} lacks {', '.join(missing)} (expected bloodbowl-0.X.jar, drefsante_bot.py, drefsante_bot.cfg)")
    java, major, line = _java_version()
    need = 20 if jars and ver(jars[0]) >= (0, 7) else 11  # the author: 0.4-0.5 Java 11, 0.7-0.8 Java 20
    if major is not None and major < need:
        raise SetupError(f"Java {major} found ({line}); {os.path.basename(jars[0])} needs Java {need} or later")
    tmp = os.path.join(ROOT, "outputs", "drefsante_tmp")
    os.makedirs(tmp, exist_ok=True)
    # the bot builds file names as temporaryFolder + game id, so the folder needs its separator
    style = _fix_cfg(cfgs[0], jars[0], tmp.rstrip("/") + "/")
    # pyjnius (v0.6+) finds the JVM through JAVA_HOME
    if not os.environ.get("JAVA_HOME"):
        os.environ["JAVA_HOME"] = os.path.dirname(os.path.dirname(os.path.realpath(java)))
    if not quiet:
        print(f"drefsante: {d}\n  jar  {os.path.basename(jars[0])}\n  cfg  {os.path.basename(cfgs[0])} ({style}: temporaryFolder, jarPathName set)\n  java {line} ({java})")
    return d, jars[0], cfgs[0]


def load(botbowl, dirpath=None, quiet=False):
    """Import the Drefsante agent into botbowl's registry; returns the name to make_bot with.
    The working directory is moved to the Drefsante folder (its files are found relative to it);
    everything else in our scripts uses absolute paths."""
    d, _, _ = setup(dirpath, quiet=quiet)
    before = set(botbowl.list_bots())
    sys.path.insert(0, d)
    os.chdir(d)
    try:
        import drefsante_bot  # noqa: F401  (registers the bot)
    except ImportError as e:
        raise SetupError(f"importing drefsante_bot failed: {e}. If a module is missing, install it into .venv "
                         f"(e.g. `uv pip install --python .venv/bin/python {e.name}`)") from e
    new = [b for b in botbowl.list_bots() if b not in before]
    names = [b for b in new or botbowl.list_bots() if "dref" in b.lower()] or new
    if not names:
        raise SetupError(f"drefsante_bot imported but registered no bot (registered: {botbowl.list_bots()})")
    if not quiet:
        print(f"  registered bot: {names[0]}")
    return names[0]


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--drefsante-dir", default=DEFAULT_DIR)
    ap.add_argument("--botbowl-dir", default=os.environ.get("BOTBOWL_DIR", os.path.join(ROOT, "ext", "botbowl")))
    args = ap.parse_args()
    sys.path.insert(0, HERE)
    from match import headless_tk
    headless_tk()
    sys.path.insert(0, args.botbowl_dir)
    import botbowl
    try:
        name = load(botbowl, args.drefsante_dir)
        bot = botbowl.make_bot(name)
        print(f"ok: botbowl.make_bot({name!r}) -> {type(bot).__name__}")
    except SetupError as e:
        print(f"not ready: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
