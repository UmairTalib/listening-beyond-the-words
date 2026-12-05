"""Exploratory, not fixed in advance: the voice model's job on the x2 clips (CPU job).

Asked for on 2026-12-05, after the voice model on the rev clips showed that playing each
part backwards removes most of the voice signal: do the muffled clips (x2, each part
low-passed at 400 Hz) keep it? The pilot's word check found that x2 leaks almost no words
(WER 0.8131 and 0.9816; leakage AUROC 0.4978 and 0.5066), so if x2 keeps the voice signal,
the trained arms scored on x2 test whether they use the voice when the words are gone. The
bar was fixed before this run: the 6 affect measures or the 109 measures that the clips hold
reach a mean AUROC of at least 0.65 on x2.

It runs scripts/fit_voice_model.py unchanged, with its guards, settings, folds and draws,
but measures the pinned x2 clips instead of the x0 clips, as
scripts/explore_voice_model_rev.py does for rev. Only the measures taken from the sound
change: the 88 eGeMAPS measures, the 6 affect measures and the level. The 25 timing
measures come from the word and turn times, so they are the same as on x0. No rule of
docs/pilot_followup.md reads this run: the bands and the reading that the page fixes for x0
are not applied, and the table and run.json say so. It writes
$LBW_WORKSPACE/derived/voice_model_x2/run-<job id>/ and prints aggregate numbers only.

Submit from an OMNI login node, from a checkout at the newest v0.1.x tag, once:
    scripts/slurm/submit.sh explore_voice_model_x2
"""

import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fit_voice_model as job

VIEW = "x2"
NOTE = (
    "exploratory, not fixed in advance (asked for on 2026-12-05): the voice model's job on the"
    " x2 clips; the timing measures come from x0's word and turn times; no band and no"
    " reading are read; the bar fixed before the run: affect_6 or in_clips_109 at least 0.65"
)
NOT_READ = "not read: exploratory, on x2"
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
job.FOLDER = "voice_model_x2"
job.STEP = "explore_voice_model_x2"
job.start = start
job.read_rows = read_rows

if __name__ == "__main__":
    job.main()
