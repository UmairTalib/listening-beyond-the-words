"""The word-free test's clip versions (scripts/wordfree_views.py): transforms and the build job.

Synthetic audio only: vowel-like stretches (a pulse train through formant resonators) and
noise, on pilot session IDs in a temporary workspace.
"""

import dataclasses
import json
import math
import os
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import soundfile as sf
import yaml
from scipy.linalg import solve_toeplitz
from scipy.signal import get_window, lfilter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import wordfree_common as common
import wordfree_views as wv

from listening_beyond_words.clips import (
    GAP_SAMPLES,
    MANIFEST_COLUMNS,
    listening_pcm16,
    read_view_clip,
    write_view,
)
from listening_beyond_words.runinfo import STOPPED, Progress, StepError, item_seed, sha256_file
from listening_beyond_words.segments import GAP_SECONDS
from listening_beyond_words.settings import Workspace
from listening_beyond_words.views import check_segment_views, fade_part, join_parts, to_pcm16
from wordcheck_fakes import assert_only_aggregates_leave

REPO = Path(__file__).resolve().parents[1]
RATE = 16_000
FADE = 0.01  # data.yaml, x0_cut.fade_ms / 1000
FORMANTS = ((700.0, 80.0), (1200.0, 90.0), (2600.0, 120.0))  # Hz and bandwidth in Hz
SETTINGS = common.load_settings()
SHUF = SETTINGS.version("shuf").shuffle
FLAT = SETTINGS.version("flat").flatten
JOB = "8801"
GIT = {
    "commit": "c" * 40,
    "dirty": False,
    "describe": "c" * 7,
    "tags": [],
    "release_tags": ["v0.1.6"],
    "branch": "exp/word-free-clips",
}
# Three segments of two pilot sessions, with the seconds of each part.
X0_SEGMENTS = (
    ("300_000", 300, (1.5, 0.9)),
    ("300_001", 300, (2.2,)),
    ("301_000", 301, (0.7, 1.3, 1.0)),
)


def rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values, dtype=np.float64))))


def vowel(n: int, f0: float = 120.0) -> np.ndarray:
    """A pulse train at f0 through three formant resonators, scaled to a peak of 1."""
    pulses = np.zeros(n)
    pulses[np.round(np.arange(0, n - 1, RATE / f0)).astype(int)] = 1.0
    sound = pulses
    for frequency, bandwidth in FORMANTS:
        radius = math.exp(-math.pi * bandwidth / RATE)
        poles = [1.0, -2 * radius * math.cos(2 * math.pi * frequency / RATE), radius * radius]
        sound = lfilter([1.0], poles, sound)
    return sound / np.max(np.abs(sound))


def speech_part(n: int, rng: np.random.Generator, level: float = 0.05) -> np.ndarray:
    """A vowel-like stretch whose pitch and loudness move, with a little breath noise."""
    t = np.arange(n) / RATE
    syllables = 0.55 + 0.45 * np.sin(2 * np.pi * 4.0 * t + rng.uniform(0, 2 * np.pi))
    sound = vowel(n, float(rng.uniform(100, 220))) * syllables + 0.02 * rng.normal(size=n)
    return level * sound / rms(sound)


def x0_clip(
    seconds: tuple[float, ...], rng: np.random.Generator, *, loud: bool = False
) -> tuple[np.ndarray, list[int], list[int]]:
    """An x0 clip as the pilot stores it: faded float32 parts joined by the gap, as int16."""
    parts = []
    for length in seconds:
        n = round(length * RATE)
        sound = np.clip(rng.normal(0, 0.7, n), -0.98, 0.98) if loud else speech_part(n, rng)
        parts.append(fade_part(sound.astype(np.float32), fade=FADE))
    clip, starts, ends = join_parts(parts, gap=GAP_SECONDS)
    return to_pcm16(clip), starts, ends


def listening(count: int) -> common.Settings:
    """The word-free settings with fewer listening copies, for workspaces of a few clips."""
    return dataclasses.replace(SETTINGS, listening_segments=count)


@dataclasses.dataclass
class FakeX0:
    workspace: Workspace
    config: dict[str, Any]
    run_dir: Path


def make_x0(root: Path, seed: int = 9001) -> FakeX0:
    """A workspace with x0 of three segments, written as scripts/build_views.py writes a view."""
    rng = np.random.default_rng(seed)
    run_dir = root / "views" / "x0" / "run-1"
    rows = []
    for segment, session, seconds in X0_SEGMENTS:
        samples, starts, ends = x0_clip(seconds, rng)
        (run_dir / str(session)).mkdir(parents=True, exist_ok=True)
        name = f"{session}/{segment}.flac"
        values = write_view(run_dir / name, samples, RATE)
        row = {
            "segment": segment,
            "session": session,
            "file": name,
            **values,
            "part_starts": list(starts),
            "part_ends": list(ends),
            "peak_limited": False,
            "gain_db": 0.0,
        }
        rows.append({column: row[column] for column in MANIFEST_COLUMNS})
    pd.DataFrame(rows, columns=list(MANIFEST_COLUMNS)).to_parquet(
        run_dir / "manifest.parquet", index=False
    )
    real = yaml.safe_load((REPO / "configs" / "pilot" / "data.yaml").read_text(encoding="utf-8"))
    config = {
        "view_runs": {
            "x0": {"run": "views/x0/run-1", "sha256": sha256_file(run_dir / "manifest.parquet")}
        },
        "x0_cut": real["x0_cut"],
        "views": real["views"],
    }
    return FakeX0(Workspace(root.resolve()), config, run_dir)


def run_dir_of(fake: FakeX0, name: str, job: str = JOB) -> Path:
    return fake.workspace.root / "views" / name / f"run-{job}"


def read_info(path: Path) -> dict[str, Any]:
    return json.loads((path / "run.json").read_text(encoding="utf-8"))


# Piece bounds ---------------------------------------------------------------------------------


def reference_bounds(rng: np.random.Generator, n: int, low: int, high: int) -> list[int]:
    """The rule as the rules page states it: draw until the sum reaches n, then fix the end."""
    if n < low:
        return [0, n]
    lengths: list[int] = []
    while sum(lengths) < n:
        lengths.append(int(rng.integers(low, high + 1)))
    lengths[-1] = n - sum(lengths[:-1])
    if lengths[-1] < low and len(lengths) > 1:
        last = lengths.pop()
        lengths[-1] += last
    return [0, *np.cumsum(lengths).tolist()]


@pytest.mark.parametrize(
    ("n", "low", "high"), [(1000, 100, 200), (160_000, 1280, 2560), (257, 7, 9)]
)
def test_piece_bounds_cover_the_stretch_with_pieces_of_the_drawn_lengths(
    n: int, low: int, high: int
) -> None:
    for seed in range(20):
        bounds = wv.piece_bounds(n, low, high, np.random.default_rng(seed))
        assert bounds.dtype == np.int64
        assert bounds[0] == 0
        assert bounds[-1] == n
        lengths = np.diff(bounds)
        assert np.all(lengths[:-1] >= low)
        assert np.all(lengths[:-1] <= high)
        assert low <= lengths[-1] <= high + low - 1  # a short last piece joins the one before
        assert bounds.tolist() == reference_bounds(np.random.default_rng(seed), n, low, high)


def test_a_short_last_piece_joins_the_piece_before_it() -> None:
    joined = 0
    for seed in range(40):
        rng = np.random.default_rng(seed)
        lengths: list[int] = []
        while sum(lengths) < 1000:
            lengths.append(int(rng.integers(100, 201)))
        if 1000 - sum(lengths[:-1]) < 100:
            joined += 1
            bounds = wv.piece_bounds(1000, 100, 200, np.random.default_rng(seed))
            assert int(np.diff(bounds)[-1]) == 1000 - sum(lengths[:-2])
    assert joined > 0


def test_piece_bounds_are_the_same_for_the_same_stream_and_differ_for_another() -> None:
    first = wv.piece_bounds(50_000, 1280, 2560, np.random.default_rng(7))
    again = wv.piece_bounds(50_000, 1280, 2560, np.random.default_rng(7))
    other = wv.piece_bounds(50_000, 1280, 2560, np.random.default_rng(8))
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


def test_a_stretch_shorter_than_a_piece_is_one_piece_and_draws_nothing() -> None:
    rng = np.random.default_rng(3)
    state = rng.bit_generator.state
    assert wv.piece_bounds(99, 100, 200, rng).tolist() == [0, 99]
    assert rng.bit_generator.state == state
    assert wv.piece_bounds(100, 100, 200, np.random.default_rng(3)).tolist() == [0, 100]


def test_piece_bounds_refuse_an_empty_stretch_and_a_reversed_range() -> None:
    with pytest.raises(StepError, match="0 samples"):
        wv.piece_bounds(0, 100, 200, np.random.default_rng(0))
    with pytest.raises(StepError, match="not a range"):
        wv.piece_bounds(1000, 200, 100, np.random.default_rng(0))


# Random splicing -------------------------------------------------------------------------------


def reference_shuffle(
    speech: np.ndarray, shuffle: common.ShuffleSettings, seed: int
) -> tuple[np.ndarray, np.ndarray, int]:
    """The splice sample by sample, as the brief states it, from the same stream."""
    rng = np.random.default_rng(seed)
    n = len(speech)
    bounds = reference_bounds(rng, n, shuffle.low, shuffle.high)
    order = rng.permutation(len(bounds) - 1)
    starts = [0, *np.cumsum([bounds[k + 1] - bounds[k] for k in order]).tolist()]
    half = shuffle.crossfade // 2

    def source(index: int) -> float:
        return float(speech[index]) if 0 <= index < n else 0.0

    out = np.zeros(n)
    for t in range(n):
        j = max(i for i in range(len(order)) if starts[i] <= t)
        out[t] = source(bounds[order[j]] + t - starts[j])
        for i in range(len(order) - 1):
            q = starts[i + 1]
            if q - half <= t < q + half:
                u = (t - (q - half) + 0.5) / (2 * half)
                out[t] = source(bounds[order[i]] + t - starts[i]) * math.cos(
                    math.pi / 2 * u
                ) + source(bounds[order[i + 1]] + t - starts[i + 1]) * math.sin(math.pi / 2 * u)
    kept = sum(int(order[i + 1] == order[i] + 1) for i in range(len(order) - 1))
    return out, order, kept


def test_the_splice_follows_the_rule_sample_by_sample_with_zeros_outside_the_speech() -> None:
    shuffle = common.ShuffleSettings(low=40, high=60, crossfade=10, seed=0)
    speech = np.random.default_rng(21).normal(0, 0.1, 600)
    first_incoming = last_outgoing = 0
    for seed in range(6):
        out, pieces, kept = wv.shuffle_speech(speech, shuffle, np.random.default_rng(seed))
        expected, order, expected_kept = reference_shuffle(speech, shuffle, seed)
        np.testing.assert_allclose(out, expected, rtol=0, atol=1e-12)
        assert (pieces, kept) == (len(order), expected_kept)
        first_incoming += int(0 in order[1:])  # its crossfade starts before the speech
        last_outgoing += int(len(order) - 1 in order[:-1])  # its crossfade runs past the end
    assert first_incoming > 0
    assert last_outgoing > 0


def test_without_a_crossfade_the_splice_is_an_exact_permutation_of_the_samples() -> None:
    shuffle = dataclasses.replace(SHUF, crossfade=0)
    speech = np.arange(40_000, dtype=np.float64)
    out, pieces, kept = wv.shuffle_speech(speech, shuffle, np.random.default_rng(1))
    assert len(out) == len(speech)
    assert np.array_equal(np.sort(out), speech)
    breaks = int(np.count_nonzero(np.diff(out) != 1))
    assert pieces > 10
    assert breaks + kept == pieces - 1  # every join keeps its neighbour or breaks the order


def test_kept_neighbours_count_the_joins_that_keep_the_source_order() -> None:
    speech = np.random.default_rng(2).normal(size=12_000)
    shuffle = common.ShuffleSettings(low=400, high=600, crossfade=0, seed=0)
    found = 0
    for seed in range(30):
        _, pieces, kept = wv.shuffle_speech(speech, shuffle, np.random.default_rng(seed))
        _, order, expected = reference_shuffle(speech, shuffle, seed)
        assert (pieces, kept) == (len(order), expected)
        found += kept
    assert found > 0


@pytest.mark.parametrize("name", ["shuf", "shufl"])
def test_equal_power_crossfades_keep_the_rms_of_white_noise(name: str) -> None:
    shuffle = SETTINGS.version(name).shuffle
    assert shuffle is not None
    noise = np.random.default_rng(11).normal(0, 0.1, 10 * RATE)
    out, pieces, _ = wv.shuffle_speech(noise, shuffle, np.random.default_rng(12))
    assert pieces > 30
    assert len(out) == len(noise)
    assert rms(out) == pytest.approx(rms(noise), rel=0.03)


def test_the_splice_is_the_same_for_the_same_stream_and_differs_for_another() -> None:
    speech = np.random.default_rng(4).normal(0, 0.1, 5 * RATE)
    first = wv.shuffle_speech(speech, SHUF, np.random.default_rng(5))
    again = wv.shuffle_speech(speech, SHUF, np.random.default_rng(5))
    other = wv.shuffle_speech(speech, SHUF, np.random.default_rng(6))
    assert np.array_equal(first[0], again[0])
    assert first[1:] == again[1:]
    assert not np.array_equal(first[0], other[0])


def test_a_stretch_of_one_piece_comes_back_unchanged() -> None:
    speech = np.random.default_rng(6).normal(0, 0.1, SHUF.low + 5)
    for seed in range(5):
        out, pieces, kept = wv.shuffle_speech(speech, SHUF, np.random.default_rng(seed))
        assert (pieces, kept) == (1, 0)
        assert np.array_equal(out, speech)


def test_the_splice_refuses_pieces_shorter_than_their_crossfade() -> None:
    shuffle = common.ShuffleSettings(low=10, high=12, crossfade=30, seed=0)
    with pytest.raises(StepError, match="shorter than the crossfade"):
        wv.shuffle_speech(np.ones(200), shuffle, np.random.default_rng(0))


# Flattened formants ----------------------------------------------------------------------------


def test_the_window_is_the_periodic_hann_window() -> None:
    np.testing.assert_allclose(wv.hann(512), get_window("hann", 512), rtol=0, atol=1e-15)


def autocorrelation(frame: np.ndarray, lags: int) -> np.ndarray:
    return np.correlate(frame, frame, "full")[len(frame) - 1 : len(frame) + lags]


def reference_levinson(r: np.ndarray, order: int) -> tuple[np.ndarray, float, bool]:
    """The textbook recursion on one frame; stable if every error on the way is finite and > 0."""
    a = np.array([1.0])
    error = float(r[0])
    stable = math.isfinite(error) and error > 0
    with np.errstate(all="ignore"):
        for i in range(1, order + 1):
            k = -(r[i] + sum(a[j] * r[i - j] for j in range(1, i))) / error
            extended = np.append(a, 0.0)
            a = extended + k * extended[::-1]
            error = float(error * (1 - k * k))
            stable = stable and math.isfinite(error) and error > 0
    return a, error, stable and bool(np.all(np.isfinite(a)))


def test_levinson_solves_the_normal_equations_of_every_frame() -> None:
    rng = np.random.default_rng(5)
    frames = lfilter([1.0], [1.0, -1.6, 0.8], rng.normal(size=(6, 512)), axis=1) * wv.hann(512)
    r = np.array([autocorrelation(frame, 21) for frame in frames])
    for order in (1, 20):
        a, error, stable = wv.levinson(r, order)
        assert a.shape == (6, order + 1)
        assert np.all(a[:, 0] == 1.0)
        assert stable.all()
        for i in range(6):
            expected = solve_toeplitz((r[i, :order], r[i, :order]), -r[i, 1 : order + 1])
            np.testing.assert_allclose(a[i, 1:], expected, rtol=1e-8, atol=1e-10)
            residual = r[i, 0] + a[i, 1:] @ r[i, 1 : order + 1]
            assert error[i] == pytest.approx(residual, rel=1e-9)


def test_levinson_marks_frames_without_a_positive_error_and_leaves_the_others_alone() -> None:
    rng = np.random.default_rng(8)
    good = autocorrelation(lfilter([1.0], [1.0, -0.9], rng.normal(size=512)) * wv.hann(512), 21)
    r = np.array([good, np.zeros(22), np.ones(22), np.full(22, np.nan), good])
    a, error, stable = wv.levinson(r, 20)
    assert stable.tolist() == [True, False, False, False, True]
    alone, alone_error, _ = wv.levinson(good[None, :], 20)
    assert np.array_equal(a[0], alone[0])
    assert np.array_equal(a[4], alone[0])
    assert error[0] == alone_error[0]


def test_levinson_marks_a_frame_whose_error_turns_negative_on_the_way_but_stays_finite() -> None:
    r = np.array([[1.0, 0.99, 0.5, *[0.0] * 19]])  # no signal's autocorrelation: |k| > 1 at 2
    a, error, stable = wv.levinson(r, 20)
    expected, expected_error, expected_stable = reference_levinson(r[0], 20)
    assert not expected_stable
    np.testing.assert_allclose(a[0], expected, rtol=1e-12)
    assert error[0] == pytest.approx(expected_error, rel=1e-12)
    assert np.all(np.isfinite(a))
    assert error[0] > 0  # finite, and positive again at the end
    assert stable.tolist() == [False]
    _, first_error, first_stable = wv.levinson(r, 1)  # order 1 is still stable
    assert first_stable.tolist() == [True]
    assert first_error[0] == pytest.approx(1 - 0.99**2)


def unit_gain(changed: bool) -> wv.GainFunction:
    def gain(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        count, frame = frames.shape
        return np.ones((count, frame // 2 + 1)), np.full(count, changed)

    return gain


@pytest.mark.parametrize("length", [1, 100, 511, 512, 513, 5000, 37_123])
@pytest.mark.parametrize("changed", [False, True])
def test_with_a_gain_of_1_the_analysis_and_synthesis_give_the_part_back(
    length: int, changed: bool
) -> None:
    part = np.random.default_rng(length).normal(0, 0.1, length)
    out, frames, changed_frames = wv._wola(part, FLAT.frame, FLAT.hop, unit_gain(changed))
    assert len(out) == length
    assert np.max(np.abs(out - part)) < 1e-9
    assert frames == (len(part) + FLAT.frame + FLAT.hop) // FLAT.hop + 1
    assert changed_frames == (frames if changed else 0)


def test_a_changed_frame_keeps_its_energy_so_a_constant_gain_gives_the_part_back() -> None:
    part = np.random.default_rng(9).normal(0, 0.1, 9_000)

    def twice(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        count, frame = frames.shape
        return np.full((count, frame // 2 + 1), 2.0), np.ones(count, dtype=bool)

    out, _, _ = wv._wola(part, FLAT.frame, FLAT.hop, twice)
    assert np.max(np.abs(out - part)) < 1e-9


def envelope_db(sound: np.ndarray, order: int) -> np.ndarray:
    """The LPC envelope of the middle half of a sound over 300-3500 Hz, in dB (scipy's solver)."""
    middle = sound[len(sound) // 4 : 3 * len(sound) // 4]
    r = autocorrelation(middle * np.hanning(len(middle)), order)
    a = solve_toeplitz((r[:order], r[:order]), -r[1 : order + 1])
    error = r[0] + a @ r[1 : order + 1]
    freqs = np.arange(300.0, 3501.0, 10.0)
    lags = np.arange(1, order + 1)
    inverse = 1 + np.exp(-2j * np.pi * np.outer(freqs, lags) / RATE) @ a
    return 10 * np.log10(error / np.abs(inverse) ** 2)


def pitch_lag(sound: np.ndarray) -> int:
    """The lag of the highest autocorrelation between 40 and 320 samples (50 to 400 Hz)."""
    middle = sound[len(sound) // 4 : 3 * len(sound) // 4]
    found = autocorrelation(middle, 320)
    return 40 + int(np.argmax(found[40:321]))


def test_flattening_a_vowel_removes_its_formant_peaks_and_keeps_its_pitch() -> None:
    sound = 0.3 * vowel(RATE)
    out, frames, changed = wv.flatten_formants(sound, FLAT)
    assert len(out) == len(sound)
    assert 0 < changed <= frames
    before, after = envelope_db(sound, 20), envelope_db(out, 20)
    assert after.max() - after.min() < 0.5 * (before.max() - before.min())
    # What is left is the tilt: the envelope less its own first-order envelope is nearly flat.
    residual_before = before - envelope_db(sound, 1)
    residual_after = after - envelope_db(out, 1)
    assert np.ptp(residual_after) < 0.25 * np.ptp(residual_before)
    assert abs(pitch_lag(out) - pitch_lag(sound)) <= 1
    assert rms(out) == pytest.approx(rms(sound), rel=0.1)  # each frame keeps its energy


def reference_flatten(
    part: np.ndarray, flatten: common.FlattenSettings
) -> tuple[np.ndarray, int, int]:
    """The rule (docs/wordfree_test.md, step 1; formant_gain), one frame at a time in a plain loop.

    Periodic Hann frames of the part padded with ``frame`` zeros before and ``frame + hop``
    after; per frame the linear autocorrelation at lags 0 to lpc_order, the Gaussian lag
    window, the white-noise correction, the activity test, the recursions of both orders,
    the gain per bin, the frame's energy kept; then the frames windowed again, added up
    and divided by the added squared window; the part's samples cut out.
    """
    frame, hop = flatten.frame, flatten.hop
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(frame) / frame)
    padded = np.concatenate((np.zeros(frame), part, np.zeros(frame + hop)))
    lags = range(flatten.lpc_order + 1)
    lag_window = [
        math.exp(-0.5 * (2 * math.pi * flatten.lag_window_hz * k / RATE) ** 2) for k in lags
    ]
    out = np.zeros(len(padded))
    weight = np.zeros(len(padded))
    frames = changed = 0
    for start in range(0, len(padded) - frame + 1, hop):
        frames += 1
        windowed = padded[start : start + frame] * window
        r = np.array([windowed[: frame - k] @ windowed[k:] * lag_window[k] for k in lags])
        r[0] *= 1 + flatten.noise_floor
        gain = np.ones(frame // 2 + 1)
        change = False
        if r[0] > frame * 1e-10:  # an RMS above 1e-5
            a_p, e_p, stable_p = reference_levinson(r, flatten.lpc_order)
            a_t, e_t, stable_t = reference_levinson(r[: flatten.tilt_order + 1], flatten.tilt_order)
            if stable_p and stable_t:
                with np.errstate(all="ignore"):
                    found = (
                        math.sqrt(e_t / e_p)
                        * np.abs(np.fft.rfft(a_p, n=frame))
                        / np.abs(np.fft.rfft(a_t, n=frame))
                    )
                if np.all(np.isfinite(found)):
                    gain, change = found, True
        y = np.fft.irfft(np.fft.rfft(windowed, n=frame) * gain, n=frame)
        if change:
            changed += 1
            energy = y @ y
            if energy > 0:
                y = y * math.sqrt((windowed @ windowed) / energy)
        out[start : start + frame] += y * window
        weight[start : start + frame] += window * window
    inside = weight > 1e-12
    out[inside] /= weight[inside]
    return out[frame : frame + len(part)], frames, changed


@pytest.mark.parametrize("kind", ["noise", "sine", "vowel", "half_silent", "lsb_noise"])
def test_flattening_follows_the_rule_frame_by_frame(kind: str) -> None:
    rng = np.random.default_rng(31)
    n = 9_001
    t = np.arange(n) / RATE
    parts = {
        "noise": rng.normal(0, 0.1, n),
        "sine": 0.3 * np.sin(2 * np.pi * 200 * t),
        "vowel": 0.3 * vowel(n),
        "half_silent": np.concatenate((np.zeros(n // 2), speech_part(n - n // 2, rng))),
        # A few steps of 16 bits: an RMS of about 6e-5, just above the activity threshold.
        "lsb_noise": rng.integers(-3, 4, n) / 32_768,
    }
    part = parts[kind]
    out, frames, changed = wv.flatten_formants(part, FLAT)
    expected, expected_frames, expected_changed = reference_flatten(part, FLAT)
    assert (frames, changed) == (expected_frames, expected_changed)
    assert 0 < changed < frames  # the frames of the padding alone are left as they are
    np.testing.assert_allclose(out, expected, rtol=0, atol=1e-10)
    assert np.max(np.abs(out - part)) > 0.01 * np.max(np.abs(part))  # the rule changes the part


def test_silence_stays_silence() -> None:
    out, frames, changed = wv.flatten_formants(np.zeros(8_000), FLAT)
    assert np.array_equal(out, np.zeros(8_000))
    assert changed == 0
    assert frames > 0
    rng = np.random.default_rng(10)
    gap = np.concatenate((rng.normal(0, 0.1, 4_000), np.zeros(6_000), rng.normal(0, 0.1, 4_000)))
    out, _, _ = wv.flatten_formants(gap, FLAT)
    assert np.all(out[4_000 + FLAT.frame : 10_000 - FLAT.frame] == 0)


def test_a_part_below_the_activity_threshold_is_left_as_it_is() -> None:
    quiet = np.random.default_rng(12).normal(0, 5e-6, 6_000)
    out, _, changed = wv.flatten_formants(quiet, FLAT)
    assert changed == 0
    assert np.max(np.abs(out - quiet)) < 1e-15


@pytest.mark.parametrize(
    "kind",
    ["sine", "dc", "impulse", "square", "noise", "lsb_noise", "one_sample", "three_samples"],
)
def test_the_flattened_part_is_finite_and_as_long_as_the_part(kind: str) -> None:
    rng = np.random.default_rng(13)
    t = np.arange(8_000) / RATE
    parts = {
        "sine": 0.5 * np.sin(2 * np.pi * 440 * t),
        "dc": np.full(8_000, 0.3),
        "impulse": np.eye(1, 8_000, 4_000)[0],
        "square": 0.98 * np.sign(np.sin(2 * np.pi * 200 * t)),
        "noise": rng.normal(0, 0.3, 8_000),
        "lsb_noise": rng.integers(-2, 3, 8_000) / 32_768,
        "one_sample": np.array([0.5]),
        "three_samples": np.array([0.1, -0.2, 0.05]),
    }
    part = parts[kind]
    with np.errstate(all="raise"):
        out, frames, changed = wv.flatten_formants(part, FLAT)
    assert len(out) == len(part)
    assert np.all(np.isfinite(out))
    assert 0 <= changed <= frames


def test_flatten_refuses_an_empty_part() -> None:
    with pytest.raises(StepError, match="shape"):
        wv.flatten_formants(np.zeros(0), FLAT)


# One segment -----------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ByHand:
    """One version of one segment, rebuilt step by step."""

    pcm16: np.ndarray
    rms_gain: float  # x0's RMS over the RMS of the joined new parts
    peak_factor: float  # 0.99 over the peak after the RMS gain, where that peak is above 0.99

    @property
    def gain(self) -> float:
        return self.rms_gain * self.peak_factor


def built_by_hand(
    samples: np.ndarray, starts: list[int], ends: list[int], segment: str
) -> dict[str, ByHand]:
    """Each version rebuilt step by step from the library's pieces and the transforms."""
    from listening_beyond_words.views import clip_rms, limit_peak, set_rms

    x0 = samples.astype(np.float64) / 32_768
    parts = [x0[start:end] for start, end in zip(starts, ends, strict=True)]
    found = {}
    for version in SETTINGS.versions:
        if version.shuffle is not None:
            rng = np.random.default_rng(item_seed(version.shuffle.seed, segment))
            joined, _, _ = wv.shuffle_speech(np.concatenate(parts), version.shuffle, rng)
            new = np.split(joined, np.cumsum([len(part) for part in parts])[:-1])
        else:
            assert version.flatten is not None
            new = [wv.flatten_formants(part, version.flatten)[0] for part in parts]
        raw, _, _ = join_parts([fade_part(part, fade=FADE) for part in new], gap=GAP_SECONDS)
        rms_gain = rms(x0) / rms(raw)
        peak = float(np.max(np.abs(raw * rms_gain)))
        clip, _ = set_rms(raw, clip_rms(x0))
        clip, _, _ = limit_peak(clip, 0.99)
        found[version.name] = ByHand(to_pcm16(clip), rms_gain, 0.99 / peak if peak > 0.99 else 1.0)
    return found


def test_build_versions_keeps_x0s_parts_gaps_and_rms() -> None:
    samples, starts, ends = x0_clip((1.2, 0.6, 2.0), np.random.default_rng(14))
    built = wv.build_versions(
        samples, starts, ends, SETTINGS, "300_004", fade=FADE, peak_limit=0.99
    )
    assert list(built) == list(SETTINGS.names)
    check_segment_views(
        {"x0": samples, **{name: b.pcm16 for name, b in built.items()}},
        starts,
        ends,
        gap=GAP_SAMPLES,
    )
    x0_rms = rms(samples / 32_768)
    by_hand = built_by_hand(samples, starts, ends, "300_004")
    for name, version in built.items():
        assert version.pcm16.dtype == np.int16
        assert len(version.pcm16) == len(samples)
        for start, end in zip(starts, ends, strict=True):
            assert version.pcm16[start] == 0
            assert version.pcm16[end - 1] == 0
        assert not version.peak_limited
        assert rms(version.pcm16 / 32_768) == pytest.approx(x0_rms, rel=1e-3)
        assert not np.array_equal(version.pcm16, samples)
        assert np.array_equal(version.pcm16, by_hand[name].pcm16)
        assert by_hand[name].peak_factor == 1.0
        assert version.gain == pytest.approx(by_hand[name].rms_gain, rel=1e-12)
    assert set(built["shuf"].stats) == {"pieces", "joins", "kept_neighbours"}
    assert built["shuf"].stats["joins"] == built["shuf"].stats["pieces"] - 1
    assert built["shuf"].stats["pieces"] > built["shufl"].stats["pieces"]
    assert set(built["flat"].stats) == {"frames", "changed_frames"}
    assert 0 < built["flat"].stats["changed_frames"] <= built["flat"].stats["frames"]


def test_each_segment_shuffles_with_its_own_stream_and_flattens_alike() -> None:
    samples, starts, ends = x0_clip((1.5, 1.5), np.random.default_rng(15))

    def build(segment: str) -> dict[str, wv.Built]:
        return wv.build_versions(
            samples, starts, ends, SETTINGS, segment, fade=FADE, peak_limit=0.99
        )

    first, again, other = build("300_001"), build("300_001"), build("300_002")
    for name in SETTINGS.names:
        assert np.array_equal(first[name].pcm16, again[name].pcm16)
    assert not np.array_equal(first["shuf"].pcm16, other["shuf"].pcm16)
    assert not np.array_equal(first["shufl"].pcm16, other["shufl"].pcm16)
    assert np.array_equal(first["flat"].pcm16, other["flat"].pcm16)


def test_build_versions_scales_a_loud_clip_down_to_the_peak_limit() -> None:
    samples, starts, ends = x0_clip((1.0, 1.4), np.random.default_rng(16), loud=True)
    built = wv.build_versions(
        samples, starts, ends, SETTINGS, "300_009", fade=FADE, peak_limit=0.99
    )
    by_hand = built_by_hand(samples, starts, ends, "300_009")
    for name, version in built.items():
        assert version.peak_limited
        assert int(np.max(np.abs(version.pcm16.astype(np.int64)))) == round(0.99 * 32_768)
        assert rms(version.pcm16 / 32_768) < rms(samples / 32_768)
        assert np.array_equal(version.pcm16, by_hand[name].pcm16)
        # The gain recorded (gain_db) is the RMS gain times the peak factor, as x2's.
        assert by_hand[name].peak_factor < 1.0
        assert version.gain == pytest.approx(by_hand[name].gain, rel=1e-12)
    check_segment_views(
        {"x0": samples, **{name: b.pcm16 for name, b in built.items()}},
        starts,
        ends,
        gap=GAP_SAMPLES,
    )


def test_build_versions_refuses_float_samples_and_a_silent_x0() -> None:
    with pytest.raises(StepError, match="int16"):
        wv.build_versions(
            np.zeros(100), [0], [100], SETTINGS, "300_000", fade=FADE, peak_limit=0.99
        )
    with pytest.raises(StepError, match="silent"):
        wv.build_versions(
            np.zeros(100, np.int16), [0], [100], SETTINGS, "300_000", fade=FADE, peak_limit=0.99
        )


# The build job ----------------------------------------------------------------------------------


def test_the_build_writes_every_version_as_the_pilot_writes_a_view(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = make_x0(tmp_path / "workspace")
    settings = listening(2)
    infos = wv.build_all(fake.workspace, fake.config, settings, JOB, GIT, Progress())
    streams = capsys.readouterr()

    pins = common.built_view_pins(fake.workspace, JOB, settings.names)
    assert list(pins) == list(settings.names)
    x0_manifest = pd.read_parquet(fake.run_dir / "manifest.parquet")
    x0_rows = list(x0_manifest.itertuples(index=False))
    for version in settings.versions:
        name = version.name
        run_dir = run_dir_of(fake, name)
        info = read_info(run_dir)
        assert info == json.loads(json.dumps(infos[name]))
        assert info["status"] == "done"
        assert info["step"] == common.BUILD_STEP
        assert info["view"] == name
        assert info["git"] == GIT
        assert info["inputs"] == {"x0": fake.config["view_runs"]["x0"]}
        assert info["config"] == {
            "file": "configs/pilot/data.yaml",
            "sha256": sha256_file(REPO / "configs" / "pilot" / "data.yaml"),
        }
        assert info["settings_file"]["sha256"] == SETTINGS.sha256
        assert info["settings"]["version"] == SETTINGS.content["versions"][name]
        assert info["settings"]["level"] == {"rms": "x0", "peak_limit": 0.99}
        assert info["settings"]["fade_ms"] == 10
        assert info["settings"]["gap_seconds"] == GAP_SECONDS
        assert info["exploratory"]["launch"] == JOB
        assert info["exploratory"]["step"] == common.BUILD_STEP
        assert info["exploratory"]["version"] == name
        assert info["exploratory"]["settings"]["sha256"] == SETTINGS.sha256
        assert info["slurm"]["job_id"] == JOB
        assert info["listening"] == {
            "folder": f"derived/wordfree/listen-{JOB}",
            "segments": 2,
            "seed": 124,
        }
        sha = sha256_file(run_dir / "manifest.parquet")
        assert info["outputs"] == {"manifest.parquet": sha}
        assert info["output"] == {"file": "manifest.parquet", "sha256": sha}
        assert pins[name] == {"run": f"views/{name}/run-{JOB}", "sha256": sha}
        counts = info["counts"]
        assert (counts["files"], counts["sessions"], counts["peak_limited"]) == (3, 2, 0)
        if version.method == "shuffle":
            assert counts["joins"] == counts["pieces"] - 3
            assert counts["pieces_per_clip"] == pytest.approx(counts["pieces"] / 3)
            assert 0 <= counts["kept_neighbours"] <= counts["joins"]
        else:
            assert 0 < counts["changed_frames"] <= counts["frames"]

        manifest = pd.read_parquet(run_dir / "manifest.parquet")
        assert list(manifest.columns) == list(MANIFEST_COLUMNS)
        assert manifest.dtypes.to_dict() == x0_manifest.dtypes.to_dict()
        assert manifest["segment"].tolist() == x0_manifest["segment"].tolist()
        assert manifest["file"].tolist() == x0_manifest["file"].tolist()
        for row, x0_row in zip(manifest.itertuples(index=False), x0_rows, strict=True):
            clip = read_view_clip(run_dir, row)
            x0 = read_view_clip(fake.run_dir, x0_row)
            assert (clip.part_starts, clip.part_ends) == (x0.part_starts, x0.part_ends)
            assert not np.array_equal(clip.samples, x0.samples)
            assert row.rms == pytest.approx(x0_row.rms, rel=1e-3)
            again = wv.build_versions(
                x0.samples,
                x0.part_starts,
                x0.part_ends,
                settings,
                str(row.segment),
                fade=FADE,
                peak_limit=0.99,
            )[name]
            assert np.array_equal(clip.samples, again.pcm16)
            assert row.gain_db == 20 * math.log10(again.gain)
            assert row.peak_limited == again.peak_limited
        assert_only_aggregates_leave(run_dir / "run.json", streams.out + streams.err)

    listen = fake.workspace.derived / "wordfree" / f"listen-{JOB}"
    key = pd.read_csv(listen / "key.tsv", sep="\t", dtype={"segment": str})
    drawn = np.random.default_rng(item_seed(124, "listening")).choice(3, size=2, replace=False)
    assert key["k"].tolist() == [1, 2]
    assert key["segment"].tolist() == [str(x0_rows[i].segment) for i in drawn]
    views = ("x0", *settings.names)
    names = {f"{k}-{view}.wav" for k in (1, 2) for view in views}
    assert {path.name for path in listen.iterdir()} == names | {"key.tsv"}
    for k, segment in zip(key["k"], key["segment"], strict=True):
        for view in views:
            run_dir = fake.run_dir if view == "x0" else run_dir_of(fake, view)
            table = pd.read_parquet(run_dir / "manifest.parquet")
            row = next(r for r in table.itertuples(index=False) if r.segment == segment)
            clip = read_view_clip(run_dir, row)
            path = listen / f"{k}-{view}.wav"
            heard_info = sf.info(path)
            assert (heard_info.samplerate, heard_info.channels, heard_info.subtype) == (
                RATE,
                1,
                "PCM_16",
            )
            assert heard_info.format == "WAV"
            heard, _ = sf.read(path, dtype="int16")
            assert np.array_equal(heard, listening_pcm16(clip.audio))
            level = rms(heard / 32_768)
            assert level == pytest.approx(0.1, rel=0.01) or np.max(np.abs(heard)) >= 32_400


def test_the_build_refuses_a_peak_limit_other_than_the_views(tmp_path: Path) -> None:
    fake = make_x0(tmp_path / "workspace")
    fake.config["views"] = {**fake.config["views"], "peak_limit": 0.95}
    with pytest.raises(StepError, match="peak limit"):
        wv.build_all(fake.workspace, fake.config, listening(2), JOB, GIT, Progress())
    assert not (fake.workspace.root / "views" / "shuf").exists()


def test_the_build_refuses_x0_clips_that_do_not_match_their_pin(tmp_path: Path) -> None:
    fake = make_x0(tmp_path / "workspace")
    manifest = pd.read_parquet(fake.run_dir / "manifest.parquet")
    manifest.loc[0, "rms"] = 0.5
    manifest.to_parquet(fake.run_dir / "manifest.parquet", index=False)
    with pytest.raises(StepError, match="does not match its pin"):
        wv.build_all(fake.workspace, fake.config, listening(2), JOB, GIT, Progress())
    assert not (fake.workspace.root / "views" / "shuf").exists()


def test_the_build_refuses_more_listening_copies_than_segments(tmp_path: Path) -> None:
    fake = make_x0(tmp_path / "workspace")
    with pytest.raises(StepError, match="4 listening copies"):
        wv.build_all(fake.workspace, fake.config, SETTINGS, JOB, GIT, Progress())
    assert not (fake.workspace.root / "views" / "shuf").exists()


def test_a_rerun_never_writes_into_a_folder_of_the_same_job(tmp_path: Path) -> None:
    fake = make_x0(tmp_path / "workspace")
    taken = run_dir_of(fake, "shufl")
    taken.mkdir(parents=True)
    with pytest.raises(StepError, match="exist already"):
        wv.build_all(fake.workspace, fake.config, listening(2), JOB, GIT, Progress())
    assert list(taken.iterdir()) == []
    assert not run_dir_of(fake, "shuf").exists()
    assert not run_dir_of(fake, "flat").exists()


@pytest.fixture(autouse=True)
def own_umask() -> Iterator[None]:
    """main() sets the job's umask for the whole process; the process gets its own back."""
    previous = os.umask(0o077)
    os.umask(previous)
    yield
    os.umask(previous)


def patch_main(
    monkeypatch: pytest.MonkeyPatch, fake: FakeX0, settings: common.Settings, job: str
) -> None:
    """Point the job at the fake workspace, a clean checkout of the branch and the settings."""
    monkeypatch.setattr(sys, "unraisablehook", sys.unraisablehook)  # main() replaces it
    monkeypatch.setattr(wv, "stop_on_sigterm", lambda: None)
    monkeypatch.setattr(common, "load_settings", lambda: settings)
    monkeypatch.setattr(common, "check_checkout", lambda _settings: dict(GIT))
    monkeypatch.setattr(common, "read_data_config", lambda: fake.config)
    monkeypatch.setenv("SLURM_JOB_ID", job)
    monkeypatch.setenv("LBW_WORKSPACE", str(fake.workspace.root))


def test_the_job_builds_from_its_checkout_and_pins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = make_x0(tmp_path / "workspace")
    patch_main(monkeypatch, fake, listening(1), "8802")
    wv.main()
    out = capsys.readouterr().out
    pins = common.built_view_pins(fake.workspace, "8802", SETTINGS.names)
    for name, pin in pins.items():
        assert f"{name} sha256: {pin['sha256']}" in out
    assert "FAILED" not in out


def test_a_failed_segment_leaves_every_version_failed_and_names_only_the_segment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = make_x0(tmp_path / "workspace")
    broken = fake.run_dir / "300" / "300_001.flac"
    broken.write_bytes(broken.read_bytes()[:-10])
    patch_main(monkeypatch, fake, listening(2), "8803")
    with pytest.raises(SystemExit) as stopped:
        wv.main()
    assert stopped.value.code == 1
    streams = capsys.readouterr()
    failed = [line for line in streams.out.splitlines() if line.startswith("FAILED: ")]
    assert failed == [
        "FAILED: StepError in segment 300_001: segment 300_001: its file does not match the"
        " SHA-256 of its manifest row; traceback frames in "
        f"{run_dir_of(fake, 'shuf', '8803') / 'errors.log'}"
    ]
    for name in SETTINGS.names:
        run_dir = run_dir_of(fake, name, "8803")
        info = read_info(run_dir)
        assert info["status"] == "failed"
        assert info["error"]["type"] == "StepError"
        assert info["error"]["segment"] == "300_001"
        assert (run_dir / "errors.log").is_file()
        assert not (run_dir / "manifest.parquet").exists()
        assert_only_aggregates_leave(run_dir / "run.json", streams.out + streams.err)
    assert not (fake.workspace.derived / "wordfree" / "listen-8803").exists()


def test_a_job_that_slurm_stops_leaves_every_version_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = make_x0(tmp_path / "workspace")
    patch_main(monkeypatch, fake, listening(2), "8805")
    calls = []
    write_view_of_the_job = wv.write_view

    def stopped(*args: Any, **kwargs: Any) -> dict[str, Any]:
        calls.append(1)
        if len(calls) == 4:  # the second segment's first file
            raise SystemExit(STOPPED)
        return write_view_of_the_job(*args, **kwargs)

    monkeypatch.setattr(wv, "write_view", stopped)
    with pytest.raises(SystemExit) as ended:
        wv.main()
    assert ended.value.code == 1
    assert f"FAILED: SystemExit in segment 300_001: {STOPPED}" in capsys.readouterr().out
    for name in SETTINGS.names:
        info = read_info(run_dir_of(fake, name, "8805"))
        assert info["status"] == "failed"
        assert info["error"]["message"] == STOPPED
        assert "finished_utc" in info


def test_a_stop_while_the_run_folders_are_made_leaves_each_folder_made_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = make_x0(tmp_path / "workspace")
    patch_main(monkeypatch, fake, listening(2), "8806")
    calls: list[Path] = []
    write_json_of_the_job = wv.write_json

    def stopped(path: Path, data: dict[str, Any]) -> None:
        calls.append(path)
        if len(calls) == 2:  # the second version's run.json, its folder just made
            raise SystemExit(STOPPED)
        write_json_of_the_job(path, data)

    monkeypatch.setattr(wv, "write_json", stopped)
    with pytest.raises(SystemExit) as ended:
        wv.main()
    assert ended.value.code == 1
    assert f"FAILED: SystemExit: {STOPPED}" in capsys.readouterr().out
    assert calls == [run_dir_of(fake, name, "8806") / "run.json" for name in ("shuf", "shufl")]
    for name in ("shuf", "shufl"):
        info = read_info(run_dir_of(fake, name, "8806"))
        assert info["status"] == "failed"
        assert info["error"]["message"] == STOPPED
        assert (run_dir_of(fake, name, "8806") / "errors.log").is_file()
    assert not run_dir_of(fake, "flat", "8806").exists()


def test_the_job_refuses_to_run_outside_slurm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = make_x0(tmp_path / "workspace")
    patch_main(monkeypatch, fake, listening(2), "8804")
    monkeypatch.delenv("SLURM_JOB_ID")
    with pytest.raises(SystemExit):
        wv.main()
    out = capsys.readouterr().out
    assert "FAILED: StepError: submit this as a Slurm job" in out
    assert not (fake.workspace.root / "views" / "shuf").exists()


# The job file -----------------------------------------------------------------------------------


def test_the_job_file_asks_for_4_cpus_16_gb_and_3_hours_of_the_short_partition() -> None:
    text = (REPO / "scripts" / "slurm" / "wordfree_build.sbatch").read_text(encoding="utf-8")
    sbatch = [line for line in text.splitlines() if line.startswith("#SBATCH")]
    assert sbatch == [
        "#SBATCH --job-name=lbw-wf-build",
        "#SBATCH --partition=short",
        "#SBATCH --nodes=1",
        "#SBATCH --ntasks=1",
        "#SBATCH --cpus-per-task=4",
        "#SBATCH --mem=16G",
        "#SBATCH --time=03:00:00",
    ]
    assert text.startswith("#!/usr/bin/env bash\n# ")
    assert "submitted by scripts/wordfree_submit.sh" in text
    assert "set -euo pipefail\nsource scripts/slurm/common.sh\n" in text
    assert text.endswith("\npython scripts/wordfree_views.py\n")
