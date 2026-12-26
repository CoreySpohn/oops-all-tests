"""Move the set to the present heads of a branch. Needs git and uv.

python3 move.py [branch]     v5 if none is named; other packages change only if they must
UPGRADE=1 python3 move.py    all other packages move to their newest versions too
"""

import os
import subprocess
import sys
import tomllib

import run

branch = sys.argv[1] if len(sys.argv) > 1 else run.BRANCH
text = run.SET.read_text()
for name, address, old in run.libraries():
    new = run.head(address, branch) or sys.exit(f"{name} has no branch {branch}")
    text = text.replace(f"{name} {address} {old}", f"{name} {address} {new}")
run.SET.write_text(text)
run.fetch()

names = [name for name, _, _ in run.libraries()]
(run.OUT / "set.in").write_text("".join(f"{n} @ {(run.LIBS / n).as_uri()}\n" for n in names))
projects = [run.LIBS / name / "pyproject.toml" for name in names]
build = {r for p in projects for r in tomllib.loads(p.read_text())["build-system"]["requires"]}
for lock, how in (("lock.txt", "highest"), ("lowest.txt", "lowest-direct")):
    subprocess.run(
        ["uv", "pip", "compile", "--quiet", "--universal", "--python-version", "3.12"]
        + ["--resolution", how, "--extra", "test", "--extra", "viz", "--no-header", "--no-annotate"]
        + ["--override", run.OUT / "set.in", "--output-file", run.HERE / lock, "-"]
        + ["--upgrade"] * ("UPGRADE" in os.environ)
        + [part for n in names for part in ("--no-emit-package", n)]
        + projects,
        input="\n".join(sorted(build)), text=True, check=True, stdout=subprocess.DEVNULL, env=run.ENV,
    )  # fmt: skip
