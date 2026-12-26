# oops-all-tests: one set of libraries, tested together

`set.txt` names one commit of each library, `lock.txt` one version of every other package.
Each evening GitHub installs that set on clean machines, as a user would, and runs every
test file of the libraries and the tests across them in `tests/`. On Saturday evening it
does so with the lowest versions that the libraries allow (`lowest.txt`).

The run is green only if every test file that exists ran and none failed, and if each test
in `evidence.txt`, which compares with a number from outside our code, ran and passed. The
summary of a run lists what was skipped or left out, the longest and the largest files, and
the set. Logs are kept for 90 days, also those of green runs. Nothing is judged by time and
no compiled program is kept.

| To do | Command |
|---|---|
| move the set to the present `v5` | `python3 move.py`, then commit and push: that starts a run |
| move all other packages too | `UPGRADE=1 python3 move.py` |
| switch a library off or on | put `#` before its line in `set.txt` or take it away, then `python3 move.py` |
| run some files on GitHub | Actions, Night, Run workflow: `yippy tests/test_light` |
| run them here | `export FILES="yippy tests/test_light"`, then `python3 run.py install`, `python3 run.py test 0`, `python3 run.py sum` |

It needs git, [uv](https://docs.astral.sh/uv) and Python 3.12. Everything is written into
this folder: `libs/`, `.venv/` and `out/`. `run.py` never uses the environment that is
active in your shell. If you call uv here yourself, write
`env -u VIRTUAL_ENV uv ... --python .venv/bin/python`.

To deal the files by the times of GitHub's own machines, copy `times.new` from the artifact
`times` of a green run over `times.json`.

## The tests across libraries

One small observation (a star, two planets, a disk, a coronagraph, a detector) goes through
all libraries. `small_world.py` builds it from the parts that the libraries ship.

| File | Asks |
|---|---|
| `test_light.py` | Do parts add up, does an even sky give the closed form, do marks survive? |
| `test_routes.py` | Does each route from a sky to numbers see or refuse each effect of a detector? |
| `test_filter.py` | Do all routes count the light of a spectrum with lines as one integral does? |
| `test_field.py` | Are stars and galaxies behind the target where they belong, and as bright? |
| `test_instruments.py` | A live vortex, a delivered table, the NIRCam optic with its reader. |
| `test_outside.py` | One number from outside for each instrument and part, with its source. |
| `test_visits.py`, `test_sequence.py` | Do frames of the camera scatter as the law of a visit says? |
| `test_products.py` | Do exposure times and aperture counts describe the frames? |
| `test_borders.py` | Is a spectrograph checked against the pixels where they are? |
| `test_copies.py` | Is one fact that is stated twice, and differently, refused or marked? |
| `test_fit.py`, `test_map.py`, `test_posterior.py`, `test_report.py` | Do fits, maps and reports find what the frames hold? |
