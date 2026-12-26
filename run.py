"""Test one set of libraries together: every test file in a process of its own.

python3 run.py install    the libraries of set.txt into libs/, all packages into .venv
python3 run.py shares     how many machines the files are dealt to, as a list
python3 run.py test K     run share K; results and logs go to out/
python3 run.py sum        one summary of all of out/; ends with 1 if it is not green

Settings are environment variables. FILES: libraries or starts of paths, as
"yippy tests/test_light" (empty: all).
LOCK: lock.txt or lowest.txt. MARKS: what pytest selects. SEED: other random numbers.
"""

import json
import math
import os
import platform
import re
import shutil
import signal
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.etree import ElementTree

HERE = Path(__file__).resolve().parent
SET, LIBS, OUT = HERE / "set.txt", HERE / "libs", HERE / "out"
PYTHON = HERE / ".venv/bin/python"
FILES = tuple(os.environ.get("FILES", "").split())
LOCK = os.environ.get("LOCK") or "lock.txt"
MARKS = os.environ.get("MARKS") or "not slow"
SEED = os.environ.get("SEED")
BRANCH = "v5"  # where the libraries are merged
MACHINES = 12  # of the 20 that GitHub gives an account at once, so others are not held up
SIDE = int(os.environ.get("SIDE") or 3)  # files side by side: 4 cores, 16 GB
SHARE_S = 900  # work for one machine, below which no other one is started
STOP_S = 5400  # a file that runs longer hangs; the longest took 1,200 s

# uv follows VIRTUAL_ENV into whatever environment the shell has active: never let it.
ENV = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONPATH")}
ENV |= {
    "JAX_PLATFORMS": "cpu",
    "JAX_ENABLE_COMPILATION_CACHE": "false",
    "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
    "PYTHONHASHSEED": SEED or "0",
    "TESTBUDGET_TIMING": "report",
}
DOWNLOADS = """
from skyscapes.datasets import fetch_scene
from yippy import fetch_yip
fetch_scene(), fetch_yip("eac1_aavc_2d")
"""  # once, before files that run side by side ask for the same archive


def output(*command):
    """What a command prints; an error ends the run."""
    return subprocess.run(command, check=True, text=True, stdout=subprocess.PIPE, env=ENV).stdout


def libraries(on=True):
    """Name, address and commit of the libraries that are switched on, or off."""
    lines = [line for line in SET.read_text().splitlines() if len(line.split()) == 3]
    return [line.lstrip("#").split() for line in lines if line.startswith("#") != on]


def head(address, branch):
    """The present commit of a branch, or nothing if there is no such branch."""
    return output("git", "ls-remote", address, f"refs/heads/{branch}")[:40]


def load(*command):
    """Run what needs the network, up to four times: a busy server is no fault of ours."""
    for wait_s in (20, 60, 180):
        try:
            return output(*command)
        except subprocess.CalledProcessError:
            print("again in", wait_s, "s:", *command[:4], flush=True)
            time.sleep(wait_s)
    return output(*command)


def fetch():
    """Check the libraries out at the commits of the set."""
    LIBS.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    for name, address, commit in libraries():
        tree = LIBS / name
        if not tree.exists():
            load("git", "clone", "-q", "--filter=blob:none", "--no-checkout", address, tree)
        load("git", "-C", tree, "fetch", "-q", "origin", commit)
        load("git", "-C", tree, "checkout", "-q", "--detach", commit)


def install():
    """The locked packages, and of each library what its users get: a wheel."""
    shutil.rmtree(OUT, ignore_errors=True)  # results of an earlier set
    fetch()
    uv = ["uv", "pip", "install", "-q", "--python", PYTHON, "--no-deps"]
    output("uv", "venv", "-q", "--clear", "--python", "3.12", HERE / ".venv")
    load(*uv, "-r", HERE / LOCK)
    load(*uv, "--build-constraints", HERE / LOCK, *(LIBS / n for n, _, _ in libraries()))
    load(PYTHON, "-c", DOWNLOADS)


def there():
    """Every test file of the set, and those that need a library that is switched off."""
    paths = [p for n, _, _ in libraries() for p in (LIBS / n / "tests").rglob("*.py")]
    paths += (HERE / "tests").rglob("*.py")
    off = "|".join(name for name, _, _ in libraries(on=False)) or "-"
    files, left_out = [], []
    for path in paths:
        name = str(path.relative_to(LIBS if LIBS in path.parents else HERE))
        if not re.search(r"(^|/)(test_[^/]*|[^/]*_test)\.py$", name):
            continue
        if FILES and not name.startswith(FILES):
            continue
        needs = re.search(rf"^\s*(from|import) ({off})\b", path.read_text(), re.MULTILINE)
        (left_out if needs else files).append(name)
    return sorted(files), sorted(left_out)


def deal():
    """The files of each machine: the longest first, each to the one with the least."""
    seconds = json.loads((HERE / "times.json").read_text())
    middle = statistics.median(seconds.values())
    cost = {name: seconds.get(name, middle) for name in there()[0]}
    count = math.ceil(sum(cost.values()) / SIDE / SHARE_S)
    shares = [[0.0, []] for _ in range(min(MACHINES, max(1, count)))]
    for name in sorted(cost, key=lambda n: (-cost[n], n)):
        share = min(shares, key=lambda s: s[0])
        share[0] += cost[name]
        share[1].append(name)
    return [names for _, names in shares]


def evidence():
    """The tests against numbers from outside: these must run and pass."""
    lines = (HERE / "evidence.txt").read_text().splitlines()
    return [line.strip() for line in lines if line.strip() and line[0] != "#"]


def log_name(name):
    """The log of a test file."""
    return name.removesuffix(".py").replace("/", ".") + ".log"


def test(name):
    """Run one file and write down what became of each test in it."""
    log = OUT / log_name(name)
    xml = log.with_suffix(".xml")
    library, _, inner = name.partition("/")
    ours = library == "tests"  # the tests across libraries
    command = [PYTHON, "-m", "pytest", name if ours else inner, "-q", "-rfEs", "--tb=short"]
    command += ["-p", "no:cacheprovider", f"--junitxml={xml}"]
    command += ["-o", f"faulthandler_timeout={STOP_S // 2}"]  # says where a test hangs
    # Slow evidence runs too.
    command += ["-m", "" if any(line.startswith(name + "::") for line in evidence()) else MARKS]
    env = ENV
    if SEED:
        command += ["-p", "seeds", f"--hypothesis-seed={SEED}"]
        env = ENV | {"HYPOTHESIS_PROFILE": "nightly", "PYTHONPATH": str(HERE), "SEED": SEED}
    start = time.monotonic()
    with log.open("w") as out:
        child = subprocess.Popen(
            command, cwd=HERE if ours else LIBS / library, env=env,
            stdout=out, stderr=subprocess.STDOUT, start_new_session=True,
        )  # fmt: skip
        guard = threading.Timer(STOP_S, os.killpg, (child.pid, signal.SIGKILL))
        guard.start()
        _, status, used = os.wait4(child.pid, 0)
        guard.cancel()
    row = {
        "file": name,
        "code": os.waitstatus_to_exitcode(status),
        "seconds": round(time.monotonic() - start, 1),
        "gb": round(used.ru_maxrss / (1e9 if sys.platform == "darwin" else 1e6), 2),
        "tests": [],  # name, end, message
    }
    for case in ElementTree.parse(xml).iter("testcase") if xml.exists() else ():
        told = {child.tag: child.get("message", "") for child in case}
        end = next((tag for tag in ("failure", "error", "skipped") if tag in told), "passed")
        row["tests"].append([case.get("name"), end, told.get(end, "")[:200]])
    xml.unlink(missing_ok=True)
    log.with_suffix(".json").write_text(json.dumps(row, indent=1))
    print(f"{row['code']:4} {row['seconds']:7} s {row['gb']:5} GB  {name}", flush=True)
    return row


def share(number):
    """Run the files of one machine. A red file does not stop the others."""
    OUT.mkdir(exist_ok=True)
    names = deal()[number]
    start = time.monotonic()
    with ThreadPoolExecutor(SIDE) as pool:
        rows = list(pool.map(test, names))
    model = platform.processor()
    if Path("/proc/cpuinfo").exists():
        model = re.search(r"model name\s*: (.*)", Path("/proc/cpuinfo").read_text())[1]
    minutes = round((time.monotonic() - start) / 60, 1)
    told = {"share": number, "minutes": minutes, "files": len(rows), "cpu": model}
    (OUT / f"share-{number}.machine").write_text(json.dumps(told))


def reason(row):
    """Why a file is red, or None."""
    text = (OUT / log_name(row["file"])).read_text(errors="replace")
    if row["code"] == 0 or (row["code"] == 5 and " deselected" in text):
        return None
    if row["code"] < 0:
        return f"killed by signal {-row['code']} after {row['seconds']} s (memory, or it hung)"
    lines = [line[:300] for line in text.splitlines() if line.startswith(("FAILED", "ERROR"))]
    return "; ".join(lines[:5]) or f"pytest ended with {row['code']}"


def vouched(line, rows):
    """How the cases of one line of the evidence ended."""
    name, _, wanted = line.partition("::")
    tests = rows.get(name, {"tests": []})["tests"]
    return [end for test, end, _ in tests if wanted.split("::")[-1] in (test, test.split("[")[0])]


def summary():
    """Compare what ran with what is there: the text, and whether it is green."""
    files, left_out = there()
    rows = [json.loads(path.read_text()) for path in OUT.glob("*.json")]
    rows = {row["file"]: row for row in rows if row["file"] in files}
    red = [f"never ran: `{name}`" for name in files if name not in rows]
    never = len(red)
    red += [] if files else ["no test file was chosen"]
    whole = [] if FILES else [name for name, _, _ in libraries()]
    red += [f"no test files: `{n}`" for n in whole if not any(f.startswith(f"{n}/") for f in files)]
    failed = {name: why for name, row in sorted(rows.items()) if (why := reason(row))}
    red += [f"failed: `{name}`: {why}" for name, why in failed.items()]
    named = {line: vouched(line, rows) for line in evidence()}
    if FILES:  # a chosen part of the files vouches for what it holds
        named = {line: ends for line, ends in named.items() if line.partition("::")[0] in files}
    elif not named:
        red.append("evidence.txt names no test, so nothing vouches for a number")
    for line, ends in named.items():
        if set(ends) != {"passed"}:
            red.append(f"evidence: `{line}`: {', '.join(sorted(set(ends))) or 'did not run'}")

    tests = [(name, *test) for name, row in sorted(rows.items()) for test in row["tests"]]
    count = {
        end: sum(test[2] == end for test in tests)
        for end in ("passed", "failure", "error", "skipped")
    }
    empty = [name for name, row in sorted(rows.items()) if row["code"] == 5 and name not in failed]
    machines = [json.loads(path.read_text()) for path in OUT.glob("*.machine")]
    most = {key: sorted(rows.values(), key=lambda r: -r[key])[:10] for key in ("seconds", "gb")}
    details = {
        "Skipped tests, and those that are expected to fail": [
            f"`{name}` {test}: {why}" for name, test, end, why in tests if end == "skipped"
        ],
        "Left out: they need a library that is switched off": left_out,
        "Only slow tests, so nothing was chosen": empty,
        "Machines": [f"{m['files']} files in {m['minutes']} min on {m['cpu']}" for m in machines],
        "Longest files": [f"{row['seconds']} s `{row['file']}`" for row in most["seconds"]],
        "Largest files": [f"{row['gb']} GB `{row['file']}`" for row in most["gb"]],
        f"The set, with {LOCK}": [" ".join(line) for line in libraries()],
    }
    off = ", ".join(name for name, _, _ in libraries(on=False)) or "nothing"
    text = [f"# RED, {len(red)} reasons" if red else "# GREEN", "", *(f"- {line}" for line in red)]
    text += [
        "",
        "| Files there | ran | failed | never ran | only slow tests | left out |",
        "|---|---|---|---|---|---|",
    ]
    text += [
        f"| {len(files)} | {len(rows)} | {len(failed)} | {never} | {len(empty)} | {len(left_out)} |",
        "",
    ]
    bad = count["failure"] + count["error"]
    text += [f"Tests: {count['passed']} passed, {bad} failed, {count['skipped']} skipped. "]
    text += [
        f"Evidence: {len(named)} tests with {sum(map(len, named.values()))} cases. Switched off: {off}."
    ]
    behind = [name for name, address, commit in libraries() if head(address, BRANCH) != commit]
    if behind:
        text += ["", f"**`{BRANCH}` has moved on** since this set was made: {', '.join(behind)}."]
    for title, lines in details.items():
        if lines:
            text += ["", f"<details><summary>{title} ({len(lines)})</summary>", ""]
            text += [*(f"- {line}" for line in lines), "", "</details>"]
    times = json.loads((HERE / "times.json").read_text()) | {
        n: round(r["seconds"]) for n, r in rows.items()
    }
    (OUT / "times.new").write_text(json.dumps(dict(sorted(times.items())), indent=0))
    return "\n".join(text), not red


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "install":
        install()
    elif what == "shares":
        fetch()
        print(json.dumps(list(range(len(deal())))))
    elif what == "test":
        share(int(sys.argv[2]))
    elif what == "sum":
        fetch()
        text, green = summary()
        print(text)
        sys.exit(not green)
    else:
        sys.exit(__doc__)
