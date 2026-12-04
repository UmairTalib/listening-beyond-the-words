"""Stand-ins for the tests of the voice model: an affect model and a light workspace in code.

The workspace is the pooled-encoder probe's (tests/probe_fakes.py: labels with their PHQ-8
totals, partitions of 2 rounds of 5 folds, word times, x0's clips, and opensmile's stand-in)
with what the voice model reads beside: a DAIC-WOZ transcript of every session, written in
code, of which only the turns' times and speakers matter; the cut settings that read them;
the folder of the affect model's snapshot; and voice_model.yaml with fewer resamples.
Synthetic data only, on the pilot IDs 300 to 339, which assert_only_aggregates_leave watches.
Planted in the transcripts: a session without interviewer turns (NO_INTERVIEWER_SESSION), a
session whose transcript times are offset (OFFSET_SESSION), a session with an interruption
(INTERRUPTED_SESSION), sync markers and blank rows, which are not turns, an interviewer turn
inside a participant turn, which is no turn to reply to, and a participant who starts before
the interviewer has finished.

Two stand-ins for the affect model. ``FakeAffect`` gives ratings from a hash of each clip
and the published ratings for silence; the job's tests use it. ``tiny_snapshot`` writes a
small random model of the affect model's class, with its feature extractor, as a snapshot
folder, so that the real loader runs in the tests.
"""

import contextlib
import copy
import hashlib
import io
import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

import probe_fakes
from listening_beyond_words.models import load_pins
from probe_fakes import CHECKOUT, INSTALLED, JOB, SESSIONS, ProbeSmile, make_probe_workspace
from x1_fakes import REPO, load_script

CONFIGS = REPO / "configs" / "pilot"
MODELS = CONFIGS / "models_followup.yaml"
RESAMPLES = 200  # resamples of the fast tests; the real config has 10,000
PAUSE_MIN_MS = 20  # the shortest pause of the fast tests; the real config has 250 ms
SILENCE = (0.5460754, 0.6062266, 0.40431657)  # the published ratings of silence
NO_INTERVIEWER_SESSION = 306
OFFSET_SESSION = 308
OFFSET_SECONDS = 12.5
INTERRUPTED_SESSION = 309
INTERRUPTION_SECONDS = (30.0, 40.0)
INTERRUPTION_PAD_SECONDS = 2.0
EXCHANGES = 6  # interviewer turns that a participant replies to, per session
HEADER = "start_time\tstop_time\tspeaker\tvalue\n"


# The transcripts ---------------------------------------------------------------------------------


def exchanges(session: int) -> list[tuple[float, float, str, str]]:
    """A session's transcript rows: start, stop, speaker and a text that is never kept.

    Six exchanges: the interviewer asks, and the participant replies after a delay that
    depends on the session, in one turn or in two with an own gap between them. Planted in
    every session: a sync marker and a blank row; in the first exchange an interviewer turn
    inside the participant's reply; in the second a reply that starts before the interviewer
    has finished.
    """
    rng = np.random.default_rng(1_000 + session)
    rows: list[tuple[float, float, str, str]] = [(15.0, 15.2, "Ellie", "<sync>")]
    clock = 20.0  # late enough that the offset session's transcript times stay above 0
    for exchange in range(EXCHANGES):
        asked = clock + float(rng.uniform(1.5, 3.0))
        if session != NO_INTERVIEWER_SESSION:
            rows.append((clock, asked, "Ellie", "a question"))
        delay = float(rng.uniform(0.2, 2.5))
        if exchange == 1:
            delay = -0.25  # the participant starts before the interviewer has finished
        start = asked + delay
        stop = start + float(rng.uniform(2.0, 5.0))
        rows.append((start, stop, "Participant", "an answer"))
        if exchange == 0 and session != NO_INTERVIEWER_SESSION:
            rows.append((start + 0.5, start + 0.9, "Ellie", "mhm"))  # inside the reply
        if exchange % 2 == 0:  # a second turn after an own gap
            again = stop + float(rng.uniform(0.3, 1.5))
            stop = again + float(rng.uniform(1.0, 3.0))
            rows.append((again, stop, "Participant", "and more"))
        clock = stop + float(rng.uniform(0.5, 2.0))
    rows.append((clock, clock + 0.5, "Participant", "   "))  # a blank row: not a turn
    if session != NO_INTERVIEWER_SESSION:
        rows.append((clock + 1.0, clock + 2.0, "Ellie", "goodbye"))
    return rows


def transcript(session: int) -> bytes:
    """A session's DAIC-WOZ transcript file: tab-separated, times in the transcript's clock."""
    shift = OFFSET_SECONDS if session == OFFSET_SESSION else 0.0
    lines = [
        f"{start - shift:.3f}\t{stop - shift:.3f}\t{speaker}\t{text}\n"
        for start, stop, speaker, text in sorted(exchanges(session))
    ]
    return (HEADER + "".join(lines)).encode("utf-8")


def write_transcripts(root: Path) -> dict[str, Any]:
    """Write every session's transcript as a run of the extract step; return its pin."""
    run = root / "daicwoz" / "run-1"
    (run / "transcripts").mkdir(parents=True)
    rows = []
    for session in SESSIONS:
        data = transcript(session)
        (run / "transcripts" / f"{session}_TRANSCRIPT.csv").write_bytes(data)
        rows.append(
            {
                "session": session,
                "status": "ok",
                "transcript_sha256": hashlib.sha256(data).hexdigest(),
            }
        )
    table = run / "sessions.tsv"
    pd.DataFrame(rows).to_csv(table, sep="\t", index=False)
    return {
        "run": "daicwoz/run-1",
        "sha256": hashlib.sha256(table.read_bytes()).hexdigest(),
        "extra": [],
    }


CUT = {
    "not_turns": r"^\W*sync(h|ing|hing)?\W*$",
    "guard_ms": 200,
    "offset_guard_ms": 400,
    "interview_only": True,
    "no_interviewer_turns": [NO_INTERVIEWER_SESSION],
    "offsets_s": {OFFSET_SESSION: OFFSET_SECONDS},
    "interruptions_s": {INTERRUPTED_SESSION: list(INTERRUPTION_SECONDS)},
    "interruption_pad_s": INTERRUPTION_PAD_SECONDS,
}


# The affect model --------------------------------------------------------------------------------


class FakeAffect:
    """The affect model's stand-in: ratings from a hash of each clip, silence as published."""

    def __init__(self, silence: tuple[float, ...] = SILENCE) -> None:
        self.silence = silence
        self.clips: list[int] = []  # the length of each clip rated, in call order

    def ratings(self, samples: np.ndarray) -> np.ndarray:
        self.clips.append(len(samples))
        if not np.any(samples):
            return np.asarray(self.silence, dtype=np.float64)
        digest = hashlib.sha256(np.asarray(samples, dtype=np.float32).tobytes()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
        return np.asarray(rng.uniform(0.2, 0.8, 3), dtype=np.float64)


def tiny_config() -> Any:
    """A small random config with the layout of the affect model's, for the real loader."""
    from transformers import Wav2Vec2Config

    return Wav2Vec2Config(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        conv_dim=[16] * 7,
        conv_kernel=[10, 3, 3, 3, 3, 2, 2],
        conv_stride=[5, 2, 2, 2, 2, 2, 2],
        feat_extract_norm="layer",
        do_stable_layer_norm=True,
        num_conv_pos_embeddings=16,
        num_conv_pos_embedding_groups=2,
        final_dropout=0.1,
        hidden_dropout=0.1,
        attention_dropout=0.1,
        activation_dropout=0.1,
        feat_proj_dropout=0.1,
        layerdrop=0.1,
        mask_time_prob=0.05,
        apply_spec_augment=True,
        id2label={0: "arousal", 1: "dominance", 2: "valence"},
        label2id={"arousal": 0, "dominance": 1, "valence": 2},
        problem_type="regression",
    )


def tiny_snapshot(folder: Path, seed: int = 0, config: Any = None) -> None:
    """Write a small random model of the affect model's class, with its feature extractor."""
    import torch
    from transformers import Wav2Vec2FeatureExtractor

    from listening_beyond_words.voicemodel import _affect_class

    torch.manual_seed(seed)
    model = _affect_class()(config if config is not None else tiny_config())
    model.eval()
    folder.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(folder)
    Wav2Vec2FeatureExtractor(
        feature_size=1,
        sampling_rate=16_000,
        padding_value=0.0,
        do_normalize=True,
        return_attention_mask=True,
    ).save_pretrained(folder)


# The workspace -----------------------------------------------------------------------------------


@dataclass
class VoiceWorkspace:
    """The voice model's synthetic workspace, its data config and its voice_model.yaml.

    Attributes:
        root: The workspace root.
        config: The data config (data.yaml).
        config_path: Where the job reads it.
        settings: The voice model's settings (voice_model.yaml), with fewer resamples.
        settings_path: Where the job reads them.
        labels: The labels, by session: phq8_total, label and gender.
        partitions: The partitions: session, round and fold.
        lengths: The lengths in samples of the probe workspace's planted parts, by kind.
    """

    root: Path
    config: dict[str, Any]
    config_path: Path
    settings: dict[str, Any]
    settings_path: Path
    labels: pd.DataFrame
    partitions: pd.DataFrame
    lengths: dict[str, list[int]] = field(default_factory=dict)

    def write_config(self) -> None:
        self.config_path.write_text(yaml.safe_dump(self.config, sort_keys=False), encoding="utf-8")

    def write_settings(self) -> None:
        self.settings_path.write_text(
            yaml.safe_dump(self.settings, sort_keys=False), encoding="utf-8"
        )

    def copy_to(self, folder: Path) -> "VoiceWorkspace":
        """A copy of the workspace and its two configs in a new folder."""
        root = folder / "workspace"
        shutil.copytree(self.root, root, symlinks=True)
        copied = VoiceWorkspace(
            root,
            copy.deepcopy(self.config),
            folder / "data.yaml",
            copy.deepcopy(self.settings),
            folder / "voice_model.yaml",
            self.labels.copy(),
            self.partitions.copy(),
            copy.deepcopy(self.lengths),
        )
        copied.write_config()
        copied.write_settings()
        return copied

    def smile(self) -> ProbeSmile:
        """The stand-in for opensmile, with this workspace's planted parts."""
        return ProbeSmile(
            self.lengths["unvoiced"], self.lengths["refused"], self.lengths["planted"]
        )

    def manifest(self) -> pd.DataFrame:
        """The manifest of x0's clips."""
        return pd.read_parquet(
            self.root / self.config["view_runs"]["x0"]["run"] / "manifest.parquet"
        )

    @property
    def snapshot(self) -> Path:
        """The folder of the affect model's pinned snapshot in the workspace."""
        pin = load_pins(MODELS)["affect"]
        repo = "models--" + pin.repo_id.replace("/", "--")
        return self.root / "hf" / "hub" / repo / "snapshots" / pin.revision

    def repin_transcripts(self) -> None:
        """Pin the transcripts' table again, after a transcript and its row were changed."""
        table = self.root / self.config["daicwoz_transcripts"]["run"] / "sessions.tsv"
        self.config["daicwoz_transcripts"]["sha256"] = hashlib.sha256(
            table.read_bytes()
        ).hexdigest()
        self.write_config()


def make_voice_workspace(folder: Path) -> VoiceWorkspace:
    """Write every input of the voice model's job."""
    probe = make_probe_workspace(folder)
    config = copy.deepcopy(probe.config)
    config["daicwoz_transcripts"] = write_transcripts(probe.root)
    config["daicwoz_cut"] = copy.deepcopy(CUT)
    settings = yaml.safe_load((CONFIGS / "voice_model.yaml").read_text(encoding="utf-8"))
    settings["bootstrap"]["resamples"] = RESAMPLES
    # The probe workspace's words lie at most 30 ms apart, so a pause is shorter here.
    settings["timing"]["pause_min_ms"] = PAUSE_MIN_MS
    workspace = VoiceWorkspace(
        probe.root,
        config,
        folder / "data.yaml",
        settings,
        folder / "voice_model.yaml",
        probe.labels,
        probe.partitions,
        probe.lengths,
    )
    workspace.snapshot.mkdir(parents=True)
    workspace.write_config()
    workspace.write_settings()
    return workspace


# Running the job ---------------------------------------------------------------------------------


@dataclass
class Ended:
    """A run of the voice model's job that ended, and what it wrote to its two streams."""

    out: str
    err: str
    ended: str  # "done" or "failed"
    folder: Path

    @property
    def info(self) -> dict[str, Any]:
        import json

        return json.loads((self.folder / "run.json").read_text(encoding="utf-8"))

    @property
    def streams(self) -> str:
        return self.out + self.err

    def table(self) -> pd.DataFrame:
        """voice_model.csv as written: every cell as text."""
        return pd.read_csv(self.folder / "voice_model.csv", dtype=str, keep_default_na=False)


def run_job(
    workspace: VoiceWorkspace,
    *args: str,
    job: str = JOB,
    git: dict[str, Any] | None = None,
    installed: str = INSTALLED,
    env: dict[str, str | None] | None = None,
    prepare: Callable[[ModuleType, pytest.MonkeyPatch], None] | None = None,
    smile: ProbeSmile | None = None,
    affect: Any = None,
    real_loader: bool = False,
) -> Ended:
    """Run the voice model's job on the workspace in a patch context of its own; it may fail.

    The affect model is ``affect`` or a ``FakeAffect``; with ``real_loader`` the job's own
    loader reads the snapshot folder of the workspace instead (``tiny_snapshot``).
    """
    out, err = io.StringIO(), io.StringIO()
    ended = "done"
    extractor = smile or workspace.smile()
    rater = affect if affect is not None else FakeAffect()
    with pytest.MonkeyPatch.context() as monkeypatch:
        module = load_script("fit_voice_model")
        monkeypatch.setattr(sys, "unraisablehook", sys.unraisablehook)  # main() replaces it
        monkeypatch.setattr(module, "CONFIG", workspace.config_path)
        monkeypatch.setattr(module, "SETTINGS", workspace.settings_path)
        monkeypatch.setattr(module, "MODELS", MODELS)
        monkeypatch.setattr(module, "git_state", lambda: copy.deepcopy(git or CHECKOUT))
        monkeypatch.setattr(module, "installed_version", lambda: installed)
        monkeypatch.setattr(module, "stop_on_sigterm", lambda: None)
        monkeypatch.setattr(module, "Smile", SimpleNamespace(load=lambda: extractor))
        monkeypatch.setattr(module, "set_threads", lambda threads: threads)
        if not real_loader:
            monkeypatch.setattr(
                module, "Wav2Vec2Affect", SimpleNamespace(load=lambda snapshot: rater)
            )
        monkeypatch.setenv("LBW_WORKSPACE", str(workspace.root))
        monkeypatch.setenv("SLURM_JOB_ID", job)
        monkeypatch.setenv("HF_HUB_OFFLINE", "1")
        monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)
        for name, value in (env or {}).items():
            if value is None:
                monkeypatch.delenv(name, raising=False)
            else:
                monkeypatch.setenv(name, value)
        monkeypatch.setattr(sys, "argv", ["fit_voice_model.py", *args])
        if prepare is not None:
            prepare(module, monkeypatch)
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                module.main()
            except SystemExit:
                ended = "failed"
    folder = workspace.root / "derived" / "voice_model" / f"run-{job}"
    return Ended(out.getvalue(), err.getvalue(), ended, folder)


__all__ = ["CHECKOUT", "INSTALLED", "JOB", "SESSIONS", "probe_fakes"]
