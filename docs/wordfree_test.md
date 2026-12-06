# The word-free test (exploratory)

This page fixes an exploratory test outside the pilot, asked for on 2026-12-05. It was written and committed before any clip of the test was built and before any of its numbers existed; nothing on it changes after a number exists. No rule of the pilot or of its follow-up checks reads this test, and the pilot's outcome and decision stand. The settings are in `configs/wordfree/wordfree.yaml`. The code lives on the branch `exp/word-free-clips` only, which adds files and changes none.

## Why

The pilot tests the voice on clips without words, and both of its word-free versions turned out to lose the voice signal. The voice model of the follow-up checks reaches a mean AUROC of 0.7278 (6 affect measures) and 0.6958 (the 109 measures that the clips hold) on the original clips `x0`, but only 0.5771 and 0.5338 on `rev` (each 250 ms window played backwards) and 0.5147 and 0.6053 on `x2` (low-passed at 400 Hz); gender alone gives 0.5599. So the near-chance AUROCs of the trained arms on `rev` cannot show whether they use the voice. This test looks for a version that hides the words but keeps the voice, and, only if one exists, asks whether the models use the voice on it.

## Step 1: three new clip versions

Each version is made from the pinned `x0` clips, part by part, as the pilot's views are: the same parts at the same places, joined by the same 300 ms of silence. Each new part gets `x0`'s 10 ms fades again, so it starts and ends at exactly 0. Each clip is set to the RMS of its `x0` clip and then, if its peak is above 0.99, scaled down as a whole (as `x2`). The files are 16 kHz mono 16-bit FLAC with the pilot's manifest. Three versions:

- **`shuf`, random splicing with short pieces.** A segment's speech (its parts one after the other, without the gaps) is cut into pieces whose lengths are drawn uniformly from 80 to 160 ms, the last piece taking what is left (joined to the one before if it is shorter than 80 ms). The pieces are put in a random order and joined with 10 ms equal-power crossfades, so no join clicks. The result is cut back into the parts' lengths. Each segment has its own random stream (seed 121). Pieces shorter than most syllables keep the voice's pitch, loudness and quality but break up every word and every word order. Random splicing is a classic way of hiding what is said while keeping how it sounds.
- **`shufl`, random splicing with longer pieces.** The same, with pieces of 160 to 320 ms, about a syllable each (seed 122). It keeps more of the voice's movement and may let more short words through; the word check decides.
- **`flat`, formants flattened.** Each part is analysed in 32 ms frames every 8 ms. Each frame's spectrum is divided by its own 20th-order LPC envelope, which holds the formants that make the speech sounds, and multiplied by its 1st-order envelope, which holds only the spectral tilt; each frame keeps its energy. The pitch, its jitter, the breath and the loudness stay in time order; the vowels and consonants lose their shapes. It is the full-band cousin of `x2`.

The pilot's `rev` joins its reversed windows without a crossfade, so it has a hard step every 250 ms; the new versions avoid such steps. A few listening copies of every version and of `x0` (4 segments, seed 124) are written for the researcher's ears; no rule reads them.

## Step 2: does each version hide the words and keep the voice?

Both checks use the pilot's own code and settings unchanged.

- **Words hidden.** The pilot's word check reads each version on its pinned sample of 943 segments with both ASR systems (Whisper large-v3 and wav2vec2-large-960h-lv60-self), and the same five leakage classifiers score their output (`scripts/check_views.py --views`). A version hides the words if each ASR system reaches a WER of at least 0.80 and a leakage AUROC of at most 0.60: check F4's rule, four point estimates.
- **Voice kept.** The voice model (`scripts/fit_voice_model.py` with `configs/pilot/voice_model.yaml`, the same folds and draws) runs on the version's clips. A version keeps the voice if the mean AUROC over the 10 fold-runs of the 6 affect measures (`affect_6`) or of the 109 measures that the clips hold (`in_clips_109`) is at least 0.65, the bar used for `x2`. The 25 timing measures come from the word and turn times, so they are the same in every version.
- **Pass and choice.** A version passes if it hides the words and keeps the voice. Of the versions that pass, step 3 takes the one with the highest of its two voice means; a tie goes to the earlier version in the order `shuf`, `shufl`, `flat`. If no version passes, step 3 does not run, and the result is which bars failed.

Every bar is read on its point estimate, compared unrounded; "at least" and "at most" include the bound. Values are printed with 4 decimals.

## Step 3: do the models use the voice? (only if a version passes)

Call the chosen version W.

- **What runs.** The encoder cache of W is built and checked as the pilot's caches were (25 segments recomputed from the audio, byte for byte). B1 and CPG are trained again in both rounds (20 runs) exactly as in the pilot (`configs/pilot/b1.yaml` and `cpg.yaml`, unchanged), except that W takes the place of `x2`: CE(`x0`) + 0.25 CE(`x1`) + 0.5 CE(W), plus the gain term for CPG. They are called B1-w and CPG-w. Each fold-run uses the pilot's seeds, so it sees the same bags in the same order and starts from the same weights as the pilot's runs of that fold-run, and each scores its test fold on `x0` and W. B0 does not use `x2`, so it is not trained again: the pilot's kept runs of B0, B1 and CPG score their test folds on W, after each scores 8 of its `x0` segments again and matches its own scores within 0.001. The untrained model scores every segment of W.
- **Checks before any reading.** Every new run finishes with every loss and z finite and no flagged layer (check F1), every score is finite, and every re-scored pilot run matches. If one fails, no number is read; the run is fixed and goes again. The gain-alive share of each CPG-w run (check F2) is reported, not read.
- **Numbers.** Each arm's AUROC on a view is the mean of its per-fold AUROCs over the 10 fold-runs; a difference is taken fold by fold on the same participants. Intervals (80% and 95%) come from 10,000 bootstrap draws of participants within each class (seed 123), with the runs fixed; they are reported beside each number and not read.
- **Readings.**
  - R1, the pilot's models without words: each pilot arm "uses the voice" if its AUROC on W is at least 0.60 (check F3's bound); and the pilot's own second number, Δ = CPG − B0 on W, "is robust without words" if at least +0.03, the pilot's bar.
  - R2, training on W: B1-w − B0 on W at least +0.03: "training with word-free clips teaches the voice".
  - R3, the gain itself: CPG-w − B1-w on W at least +0.03: "the gain makes the model use the voice more"; at most −0.03: "less"; otherwise "no visible effect".
  - R4, normal audio: CPG-w − B0 on `x0` at least +0.03: "beats B0"; at most −0.04: "worse on normal audio"; otherwise "no visible difference".
- **Outcome**, the first rule that holds:
  1. Red: CPG-w − B0 on `x0` is at most −0.04.
  2. Green: CPG-w − B1-w on W is at least +0.03 (the gain makes the model use the voice).
  3. Amber: B1-w or CPG-w reaches at least 0.60 on W (training on word-free clips makes the model use the voice; the gain adds nothing visible).
  4. Grey: neither does (no visible use of the voice, even with word-free clips in training).
- **Also reported, not read:** the untrained model on W; CPG-w − CPG and B1-w − B1 on both views (the effect of W in place of `x2`); CPG-w − B0 on W; each run's training hours.
- **Round 1 only.** If the budget allows only round 1 (`--round1-only`), the same rules are read on its 5 fold-runs, and the outcome says so.

## Compute

Step 1 and 2: about 1.3 GPU-hours (the word check of three versions; up to about 5 if Whisper loops on the new clips) and about 110 CPU core-hours (the clips and three runs of the voice model, about 2.2 hours each in parallel). Step 3: about 26 GPU-hours with both rounds (20 training runs at the pilot's 1.15 GPU-hours each, about 23; the cache and its check about 0.6; the scoring about 2.5), or about 13.5 with round 1 only. The pilot's budget is about 100 GPU-hours, of which 67.11 were used before this test.

## Limits

- Exploratory: the test and its bars were fixed after the pilot's results and the follow-up checks were read.
- The version is chosen by the voice model on the same 189 participants that step 3 tests, so "keeps the voice" is read with some optimism; the choice uses no score of Voxtral.
- The word check uses two ASR systems and bag-of-words classifiers on a sample; Voxtral's own encoder may still pick up pieces of words that they miss. R1 and the untrained model's AUROC on W are the hints.
- B1-w and CPG-w train on W, so their AUROC on W is not a test on an unseen kind of clip; R1 is. R3 compares two arms that both train on W, so it isolates the gain.
- The affect measures may carry some of the words' content on `x0` (valence), so a version can lose part of the "voice" signal by losing the words.
- One run per fold-run; the intervals cover the sampling of participants, not the training noise. With round 1 only, the numbers rest on 5 fold-runs.

## How it runs

From any machine that reaches OMNI, the first command makes the test's own clone `~/lbw-wordfree` on OMNI if it is missing and submits steps 1 and 2: the clips (CPU), then the word check (GPU) and the voice model on each version (three CPU jobs), then the verdict (CPU), chained by Slurm. The second command submits step 3 and refuses unless step 2's verdict chose a version: the cache of W and its check, then the scoring, then the retraining, at most 10 runs at a time, so that the test never holds more than 10 GPUs, then the analysis (`train --round1-only` retrains round 1 only). The third command shows the state of the newest launch.

```bash
ssh omni 'bash -lc "test -d ~/lbw-wordfree || git clone -q -b exp/word-free-clips https://github.com/UmairTalib/listening-beyond-the-words.git ~/lbw-wordfree; bash ~/lbw-wordfree/scripts/wordfree_submit.sh checks"'
```

```bash
ssh omni 'bash -lc "bash ~/lbw-wordfree/scripts/wordfree_submit.sh train"'
```

```bash
ssh omni 'bash -lc "bash ~/lbw-wordfree/scripts/wordfree_submit.sh status"'
```

Before it submits anything, the launcher refuses while another run of it holds its lock or any job of the test waits or runs; only then does it bring the clone to the branch's pushed commit, fast-forward only, and start again from the updated files. A job refuses to start if the clone moved after the job was submitted, so the clone is never pulled by hand while a job of the test waits or runs.

The jobs read the pilot's pins and models and write only new folders, listed in `scripts/wordfree_common.py`; per-segment and per-participant numbers stay in the workspace, and the jobs print aggregates only.

## If a job fails

The third command above lists the launch's jobs (sacct), the verdict and the newest analysis and, when step 2's verdict is incomplete or step 3's newest analysis read nothing, the lines below for a failed job of that step, with the launch's IDs. The log of a job, or of one task of an array, is `$LBW_WORKSPACE/logs/slurm/<JobName>-<JobIDRaw>.log`. Once no job of its step waits or runs any more, a failed job is submitted again by hand, on OMNI from `~/lbw-wordfree`, with the same job file and arguments; it gets a new ID, and the job that reads it is submitted again with that ID. If the fault needs a code change, push it first; then, while no job of the test waits or runs (`squeue -u $USER`), bring the clone to it with `git -C ~/lbw-wordfree pull --ff-only`.

- **Step 1, the clips.** Nothing after them runs: the first command above starts a new launch.
- **Step 2, the word check or a voice job.** The verdict then finds an input missing or not finished. It writes `derived/wordfree/verdict-<build>/incomplete-<verdict job>.json` (the same fields, outcome "incomplete: ...", no version chosen) and no `verdict.json`, so it does not block a later verdict of the same launch, and it prints how to recover. Submit each failed job again (a voice job that its time guard stopped, with `--partition=medium --time=20:00:00` before the job's name), then a new verdict job with the new IDs in place of the failed ones. A verdict job that failed itself goes again alone, without `--dependency`.

```bash
scripts/slurm/submit.sh wordfree_wordcheck <build>
scripts/slurm/submit.sh wordfree_voice <build> <version>
scripts/slurm/submit.sh --dependency=afterany:<new IDs, joined by :> wordfree_verdict <build> <word-check job> <voice job of shuf> <voice job of shufl> <voice job of flat>
```

- **Step 3, a scoring or a training task.** Submit each failed task again (sacct's JobID is `<array>_<task>`; several in one line as `--array=3,12`, and more than 10 with `%10` at the end), then a new analysis job that waits for it; `<rounds>` is `1,2`, or `1` with `--round1-only`. The scoring keeps the runs that it has scored already, and the analysis counts, for each arm, round and fold, the done run that started first. An analysis job that failed itself goes again alone, without `--dependency`.

```bash
scripts/slurm/submit.sh --array=<task> wordfree_score <build> <cache job> <verify job> <rounds>
scripts/slurm/submit.sh --array=<task> wordfree_train <build> <cache job> <verify job> <rounds>
scripts/slurm/submit.sh --dependency=afterany:<new IDs, joined by :> wordfree_analyse <build> <rounds>
```

- **Step 3, the cache of W or its check.** The scoring and the training never start. Submit the chain again from the failed job on, each line with the new IDs of the lines before it (round 1 only: `--array=0-3`, `--array=0-9%10` and `1`).

```bash
scripts/slurm/submit.sh wordfree_cache cache <build>
scripts/slurm/submit.sh --dependency=afterok:<cache job> --kill-on-invalid-dep=yes wordfree_cache verify <build> <cache job>
scripts/slurm/submit.sh --array=0-6 --dependency=afterok:<verify job> --kill-on-invalid-dep=yes wordfree_score <build> <cache job> <verify job> 1,2
scripts/slurm/submit.sh --array=0-19%10 --dependency=afterok:<verify job>,afterany:<score job> --kill-on-invalid-dep=yes wordfree_train <build> <cache job> <verify job> 1,2
scripts/slurm/submit.sh --dependency=afterany:<score job>:<train job> wordfree_analyse <build> 1,2
```

## Results

None yet. Results are added below as dated lines, without changing anything above.
