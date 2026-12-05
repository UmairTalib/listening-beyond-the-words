"""Exploratory, not fixed in advance: the voice model's job on the rev clips (CPU job).

Asked for on 2026-12-05, after the pilot's results and the voice model's were read: does
removing the words (the rev clips, each part played backwards in 250 ms windows) also
remove the voice signal that the voice model found on x0? If it does, the clips are part of
why every arm of the pilot lies near chance on rev; if it does not, the signal is there and
the models do not use it.

It runs scripts/fit_voice_model.py unchanged, with its guards, settings, folds and draws,
but measures the pinned rev clips instead of the x0 clips. Only the measures taken from the
sound change: the 88 eGeMAPS measures, the 6 affect measures and the level. The 25 timing
measures come from the word and turn times, so they are the same as on x0. No rule of
docs/pilot_followup.md reads this run: the bands and the reading that the page fixes for x0
are not applied, and the table and run.json say so. It writes
$LBW_WORKSPACE/derived/voice_model_rev/run-<job id>/ and prints aggregate numbers only.

Submit from an OMNI login node, from a checkout at the newest v0.1.x tag, once:
    scripts/slurm/submit.sh explore_voice_model_rev
"""

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fit_voice_model as job

VIEW = "rev"
NOTE = (
    "exploratory, not fixed in advance (asked for on 2026-12-05): the voice model's job on the"
    " rev clips; the timing measures come from x0's word and turn times; no band and no"
    " reading are read"
)
NOT_READ = "not read: exploratory, on rev"
NO_READING = "no reading: the page fixes its reading for x0 only"

_start = job.start
_read_rows = job.read_rows


def start(state: Any) -> Any:
    """The voice model's stage 1, with the run marked exploratory in run.json and the log."""
    run = _start(state)
    run.info["exploratory"] = {"note": NOTE, "view": VIEW}
    run.save()
    print(NOTE)
    return run


def read_rows(run: Any, rows: Sequence[Any]) -> dict[str, Any]:
    """The rows' means as the voice model records them, with no band and no reading."""
    found = _read_rows(run, rows)
    for name in job.READ:
        found[name]["band"] = NOT_READ
    found["statement"] = NO_READING
    return found


job.VIEW = VIEW
job.FOLDER = "voice_model_rev"
job.STEP = "explore_voice_model_rev"
job.start = start
job.read_rows = read_rows

if __name__ == "__main__":
    job.main()
