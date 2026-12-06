"""Step 1 of the word-free test: build the clip versions shuf, shufl and flat from x0 (CPU job).

An exploratory test outside the pilot (docs/wordfree_test.md, settings in
configs/wordfree/wordfree.yaml). Each version is made from the pinned x0 clips
(configs/pilot/data.yaml, view_runs.x0), part by part, as the pilot's views are: the same
parts at the same places, joined by the same 300 ms of silence. Each new part gets x0's
10 ms fades again, so it starts and ends at exactly 0; each clip is set to the RMS of its
x0 clip and then, if its peak is above the limit, scaled down as a whole (as x2).

- shuffle (shuf, shufl): a segment's speech, its parts one after the other without the
  gaps, cut into pieces of random length, put in a random order and joined with
  equal-power crossfades, then cut back into the parts' lengths.
- flatten (flat): each part analysed in Hann frames; each frame's spectrum divided by its
  LPC envelope (the formants) and multiplied by its low-order envelope (the tilt), with the
  frame's energy kept; then put together again by weighted overlap-add.

Submitted by scripts/wordfree_submit.sh (its command "checks"), from a clean checkout of
the test's branch; the job's ID names the whole test. It writes for each version
$LBW_WORKSPACE/views/<version>/run-<job id>/ with
  <session>/<segment>.flac  the clip as 16 kHz mono 16-bit FLAC, read back after writing
  manifest.parquet          one row per clip (clips.MANIFEST_COLUMNS), as the pilot's views
  run.json                  commit, configs, inputs, settings, counts and the SHA-256 of the
                            manifest, by which the version is pinned
and a few listening copies of x0 and of every version in
$LBW_WORKSPACE/derived/wordfree/listen-<job id>/ (<k>-<view>.wav and key.tsv); no rule
reads them. A job that fails or that Slurm stops leaves every run.json failed; a rerun
writes new folders. Prints aggregate numbers only.
"""

import contextlib
import math
import os
import socket
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import soundfile as sf
import wordfree_common as common  # first of the project's code: it puts this checkout's src/ first

from listening_beyond_words.cache import pinned_clips
from listening_beyond_words.clips import (
    GAP_SAMPLES,
    MANIFEST_COLUMNS,
    listening_pcm16,
    read_view_clip,
    write_view,
)
from listening_beyond_words.runinfo import (
    Progress,
    StepError,
    environment,
    item_seed,
    quiet_unraisable,
    record_failure,
    sha256_file,
    stop_on_sigterm,
    utc_now,
    write_json,
)
from listening_beyond_words.segments import GAP_SECONDS
from listening_beyond_words.settings import Workspace, get_workspace
from listening_beyond_words.views import (
    PCM16_SCALE,
    SAMPLING_RATE,
    check_segment_views,
    clip_rms,
    fade_part,
    join_parts,
    limit_peak,
    set_rms,
    to_pcm16,
)

PACKAGES = ("numpy", "scipy", "soundfile", "pandas", "pyarrow", "pyyaml")
LONG_SECONDS = 30.0  # the encoder's window, counted as scripts/build_views.py does
ACTIVE_POWER = 1e-10  # a frame is changed only if its windowed mean square is above this
OLA_FLOOR = 1e-12  # the overlap-added squared window must exceed this to divide by it

# The per-frame gains of an analysis-synthesis: from the windowed frames (frames, frame),
# each frame's gain per rfft bin (frames, frame // 2 + 1) and whether it changes the frame.
GainFunction = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


# Random splicing (shuf, shufl) ----------------------------------------------------------------


def piece_bounds(n: int, low: int, high: int, rng: np.random.Generator) -> np.ndarray:
    """Cut n samples into pieces of ``low`` to ``high`` samples, drawn one at a time.

    Lengths are drawn with ``rng.integers(low, high + 1)`` until their sum reaches n; the
    last piece takes what is left, and joins the piece before it if it is shorter than
    ``low``. A stretch shorter than ``low`` is one piece, and nothing is drawn.

    Returns:
        The boundaries as int64, shape (pieces + 1,): 0 first, n last.
    """
    if n < 1:
        raise StepError(f"a stretch of {n} samples cannot be cut into pieces")
    if not 1 <= low <= high:
        raise StepError(f"pieces of {low} to {high} samples are not a range of lengths")
    if n < low:
        return np.array([0, n], dtype=np.int64)
    bounds = [0]
    total = 0
    while True:
        length = int(rng.integers(low, high + 1))
        if total + length >= n:
            if n - total < low and total > 0:
                bounds[-1] = n  # the short last piece joins the piece before it
            else:
                bounds.append(n)
            return np.asarray(bounds, dtype=np.int64)
        total += length
        bounds.append(total)


def _taken(signal: np.ndarray, index: np.ndarray) -> np.ndarray:
    """``signal[index]``, with 0 where the index lies outside the signal."""
    inside = (index >= 0) & (index < len(signal))
    found = np.zeros(len(index), dtype=np.float64)
    found[inside] = signal[index[inside]]
    return found


def shuffle_speech(
    speech: np.ndarray, shuffle: common.ShuffleSettings, rng: np.random.Generator
) -> tuple[np.ndarray, int, int]:
    """Put the pieces of a stretch of speech in a random order, joined by equal-power crossfades.

    The bounds come first (``piece_bounds``), then ``rng.permutation`` of the pieces, from
    the one stream. Output piece j holds source piece ``order[j]`` and starts where the
    pieces before it end, so the output is as long as the input. Each join q of two
    pieces is crossfaded over ``[q - h, q + h)`` with ``h = crossfade // 2``: the outgoing
    piece runs on into the source samples after it, times cos(pi/2 u), the incoming piece
    starts early with the source samples before it, times sin(pi/2 u), where
    ``u = (t - (q - h) + 0.5) / (2h)``; a source sample outside the speech counts as 0. The
    first and last output samples lie in no crossfade (docs/wordfree_test.md, step 1).

    Args:
        speech: The speech, shape (n,), n of at least 1.
        shuffle: The version's settings, in samples.
        rng: The segment's own stream.

    Returns:
        The output as float64, shape (n,); the number of pieces; and the joins where a piece
        is followed by the piece that followed it in the source (kept neighbours).
    """
    speech = np.asarray(speech, dtype=np.float64)
    if speech.ndim != 1:
        raise StepError(f"expected speech of shape (samples,), got shape {speech.shape}")
    half = shuffle.crossfade // 2
    bounds = piece_bounds(len(speech), shuffle.low, shuffle.high, rng)
    count = len(bounds) - 1
    order = rng.permutation(count)
    lengths = np.diff(bounds)
    if count > 1 and int(lengths.min()) < 2 * half:
        raise StepError(
            f"a piece of {int(lengths.min())} samples is shorter than the crossfade of {2 * half}"
        )
    starts = np.concatenate(([0], np.cumsum(lengths[order])))
    output = np.empty(len(speech), dtype=np.float64)
    for j, k in enumerate(order):
        output[starts[j] : starts[j + 1]] = speech[bounds[k] : bounds[k + 1]]
    if half > 0 and count > 1:
        u = (np.arange(2 * half) + 0.5) / (2 * half)
        fade_out = np.cos(np.pi / 2 * u)
        fade_in = np.sin(np.pi / 2 * u)
        offsets = np.arange(-half, half)
        for j in range(count - 1):
            join = int(starts[j + 1])
            outgoing = _taken(speech, bounds[order[j] + 1] + offsets)
            incoming = _taken(speech, bounds[order[j + 1]] + offsets)
            output[join - half : join + half] = outgoing * fade_out + incoming * fade_in
    kept = int(np.count_nonzero(order[1:] == order[:-1] + 1))
    return output, count, kept


# Flattened formants (flat) --------------------------------------------------------------------


def hann(frame: int) -> np.ndarray:
    """The periodic Hann window of ``frame`` samples."""
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(frame) / frame)


def levinson(r: np.ndarray, order: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Levinson-Durbin recursion on the autocorrelation of each frame.

    Args:
        r: Autocorrelation of each frame from lag 0, shape (frames, at least order + 1).
        order: The predictor's order, at least 1.

    Returns:
        ``a`` of shape (frames, order + 1) with ``a[:, 0] = 1``, the inverse filter
        ``A(z) = sum_k a_k z^-k``; the prediction error of each frame, shape (frames,); and
        whether each frame is stable: every error along the way finite and positive and
        every coefficient finite. The caller leaves an unstable frame unchanged.
    """
    r = np.asarray(r, dtype=np.float64)
    if order < 1 or r.ndim != 2 or r.shape[1] < order + 1:
        raise StepError(f"order {order} needs lags 0 to {order} of each frame")
    count = r.shape[0]
    a = np.zeros((count, order + 1), dtype=np.float64)
    a[:, 0] = 1.0
    error = r[:, 0].copy()
    stable = np.isfinite(error) & (error > 0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for i in range(1, order + 1):
            acc = r[:, i] + np.sum(a[:, 1:i] * r[:, i - 1 : 0 : -1], axis=1)
            k = -acc / error
            a[:, 1:i] = a[:, 1:i] + k[:, None] * a[:, i - 1 : 0 : -1]
            a[:, i] = k
            error = error * (1.0 - k * k)
            stable &= np.isfinite(error) & (error > 0)
    stable &= np.all(np.isfinite(a), axis=1)
    return a, error, stable


def _overlap_add(frames: np.ndarray, hop: int, length: int) -> np.ndarray:
    """Add frames that start every ``hop`` samples; the frame length is a multiple of hop."""
    count, frame = frames.shape
    blocks = frame // hop
    summed = np.zeros((count + blocks - 1, hop), dtype=np.float64)
    for block in range(blocks):
        summed[block : block + count] += frames[:, block * hop : (block + 1) * hop]
    flat = summed.reshape(-1)[:length]
    out = np.zeros(length, dtype=np.float64)
    out[: len(flat)] = flat
    return out


def _wola(
    part: np.ndarray, frame: int, hop: int, gain: GainFunction
) -> tuple[np.ndarray, int, int]:
    """Weighted overlap-add analysis and synthesis of one part, with a gain per frame and bin.

    The part is padded with ``frame`` zeros before and ``frame + hop`` after; frames of the
    periodic Hann window start every ``hop`` samples while they fit. Each frame's spectrum
    is multiplied by its gain; a changed frame is then scaled to the energy of the windowed
    input frame. The frames are windowed again, overlap-added and divided by the
    overlap-added squared window where that is above ``OLA_FLOOR``. With a gain of 1 the
    part comes back to rounding.

    Returns:
        The output, shape (len(part),); the frames; and the changed frames.
    """
    if frame < 2 or hop < 1 or frame % hop:
        raise StepError(f"frames of {frame} samples need a hop that divides them, not {hop}")
    window = hann(frame)
    padded = np.concatenate((np.zeros(frame), part, np.zeros(frame + hop)))
    count = (len(padded) - frame) // hop + 1
    index = hop * np.arange(count)[:, None] + np.arange(frame)[None, :]
    frames = padded[index] * window
    spectrum = np.fft.rfft(frames, n=frame, axis=1)
    gains, changed = gain(frames)
    gains = np.where(changed[:, None], gains, 1.0)
    out = np.fft.irfft(spectrum * gains, n=frame, axis=1)
    before = np.sum(frames * frames, axis=1)
    after = np.sum(out * out, axis=1)
    scale = np.ones(count, dtype=np.float64)
    fit = changed & (after > 0)
    scale[fit] = np.sqrt(before[fit] / after[fit])
    out *= scale[:, None] * window
    summed = _overlap_add(out, hop, len(padded))
    weight = _overlap_add(np.broadcast_to(window * window, out.shape), hop, len(padded))
    np.divide(summed, weight, out=summed, where=weight > OLA_FLOOR)
    return summed[frame : frame + len(part)], count, int(np.count_nonzero(changed))


def formant_gain(flatten: common.FlattenSettings, rate: int = SAMPLING_RATE) -> GainFunction:
    """Each frame's gain that divides out its LPC envelope and puts back its tilt envelope.

    Per frame: the linear autocorrelation (zero-padded to twice the frame), a Gaussian lag
    window, the white-noise correction on lag 0; then G = sqrt(e_t / e_p) |A_p| / |A_t|,
    the envelope of order ``tilt_order`` over that of order ``lpc_order``. A frame whose
    windowed mean square is at most ``ACTIVE_POWER`` (an RMS of 1e-5), or whose
    recursion is unstable, or whose gain is not finite, keeps a gain of 1.
    """

    def gain(frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        count, frame = frames.shape
        power = np.abs(np.fft.rfft(frames, n=2 * frame, axis=1)) ** 2
        r = np.fft.irfft(power, n=2 * frame, axis=1)[:, : flatten.lpc_order + 1]
        lags = np.arange(flatten.lpc_order + 1)
        r = r * np.exp(-0.5 * (2 * np.pi * flatten.lag_window_hz * lags / rate) ** 2)
        r[:, 0] *= 1.0 + flatten.noise_floor
        active = r[:, 0] > frame * ACTIVE_POWER
        a_p, e_p, stable_p = levinson(r, flatten.lpc_order)
        a_t, e_t, stable_t = levinson(r[:, : flatten.tilt_order + 1], flatten.tilt_order)
        changed = active & stable_p & stable_t
        gains = np.ones((count, frame // 2 + 1), dtype=np.float64)
        rows = np.flatnonzero(changed)
        if len(rows):
            envelope_p = np.abs(np.fft.rfft(a_p[rows], n=frame, axis=1))
            envelope_t = np.abs(np.fft.rfft(a_t[rows], n=frame, axis=1))
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                found = np.sqrt(e_t[rows] / e_p[rows])[:, None] * envelope_p / envelope_t
            finite = np.all(np.isfinite(found), axis=1)
            gains[rows[finite]] = found[finite]
            changed[rows[~finite]] = False
        return gains, changed

    return gain


def flatten_formants(
    part: np.ndarray, flatten: common.FlattenSettings, rate: int = SAMPLING_RATE
) -> tuple[np.ndarray, int, int]:
    """Flatten the formants of one part: each frame divided by its LPC envelope, times its tilt.

    The pitch, its jitter, the breath and the loudness stay in time order; each frame keeps
    its energy (docs/wordfree_test.md, step 1).

    Args:
        part: One part, shape (samples,), at least one sample.
        flatten: The version's settings.
        rate: Sampling rate in Hz, for the lag window.

    Returns:
        The flattened part as float64, as long as ``part``; the frames; and the changed frames.
    """
    part = np.asarray(part, dtype=np.float64)
    if part.ndim != 1 or len(part) == 0:
        raise StepError(f"expected a part of shape (samples,), got shape {part.shape}")
    return _wola(part, flatten.frame, flatten.hop, formant_gain(flatten, rate))


# One segment ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Built:
    """One new version of one segment, ready to store.

    Attributes:
        pcm16: The clip's 16-bit samples, int16 of shape (samples,).
        gain: The gain applied after the transform: the RMS gain times the peak factor.
        peak_limited: Whether the clip was scaled down to the peak limit.
        stats: Counts of the transform: pieces, joins and kept neighbours (shuffle), or
            frames and changed frames (flatten).
    """

    pcm16: np.ndarray
    gain: float
    peak_limited: bool
    stats: dict[str, int]


def build_versions(
    x0_samples: np.ndarray,
    part_starts: Sequence[int],
    part_ends: Sequence[int],
    settings: common.Settings,
    segment: str,
    *,
    fade: float,
    peak_limit: float,
) -> dict[str, Built]:
    """Every version of one segment from its stored x0 clip, part by part.

    Shuffle: the parts joined without the gaps, shuffled with the segment's own stream
    (``item_seed(seed, segment)``) and cut back to the parts' lengths. Flatten: each part
    on its own. Then each new part gets x0's fades, the parts are joined by the gap, the
    clip is set to the RMS of x0 and scaled down if its peak is above ``peak_limit``.

    Args:
        x0_samples: The stored x0 clip, int16 of shape (samples,).
        part_starts: The first sample of each part.
        part_ends: The sample just after each part.
        settings: The word-free settings.
        segment: The segment's ID, which seeds its shuffles.
        fade: Seconds of x0's fades (data.yaml, x0_cut.fade_ms / 1000).
        peak_limit: The highest peak of a clip after its RMS is set.

    Returns:
        Each version's clip by name, in the settings' order.
    """
    if x0_samples.dtype != np.int16 or x0_samples.ndim != 1:
        raise StepError(f"segment {segment}: x0 must be int16 samples", segment=segment)
    x0 = x0_samples.astype(np.float64) / PCM16_SCALE
    starts = [int(start) for start in part_starts]
    ends = [int(end) for end in part_ends]
    if not starts or len(starts) != len(ends):
        raise StepError(f"segment {segment}: expected one end per start", segment=segment)
    parts = [x0[start:end] for start, end in zip(starts, ends, strict=True)]
    target = clip_rms(x0)
    if target == 0.0:
        raise StepError(f"segment {segment}: x0 is silent, so no RMS to match", segment=segment)
    built: dict[str, Built] = {}
    for version in settings.versions:
        stats: dict[str, int]
        if version.shuffle is not None:
            rng = np.random.default_rng(item_seed(version.shuffle.seed, segment))
            joined, pieces, kept = shuffle_speech(np.concatenate(parts), version.shuffle, rng)
            new = np.split(joined, np.cumsum([len(part) for part in parts])[:-1])
            stats = {"pieces": pieces, "joins": pieces - 1, "kept_neighbours": kept}
        elif version.flatten is not None:
            new = []
            frames = changed = 0
            for part in parts:
                flat, part_frames, part_changed = flatten_formants(part, version.flatten)
                new.append(flat)
                frames += part_frames
                changed += part_changed
            stats = {"frames": frames, "changed_frames": changed}
        else:
            raise StepError(f"version {version.name} has no settings for {version.method}")
        faded = [fade_part(part, fade=fade) for part in new]
        clip, new_starts, new_ends = join_parts(faded, gap=GAP_SECONDS)
        if new_starts != starts or new_ends != ends or len(clip) != len(x0):
            raise StepError(
                f"segment {segment}: {version.name} does not keep x0's parts", segment=segment
            )
        clip, rms_gain = set_rms(clip, target)
        clip, factor, limited = limit_peak(clip, peak_limit)
        built[version.name] = Built(to_pcm16(clip), rms_gain * factor, bool(limited), stats)
    return built


# The job -------------------------------------------------------------------------------------


def manifest_row(
    segment: str, session: int, name: str, values: Mapping[str, Any], built: Built, clip: Any
) -> dict[str, Any]:
    """One row of a version's manifest, in the order of MANIFEST_COLUMNS."""
    row = {
        "segment": segment,
        "session": session,
        "file": name,
        **values,
        "part_starts": [int(start) for start in clip.part_starts],
        "part_ends": [int(end) for end in clip.part_ends],
        "peak_limited": built.peak_limited,
        "gain_db": 20 * math.log10(built.gain),
    }
    return {column: row[column] for column in MANIFEST_COLUMNS}


def summary(
    version: common.Version, manifest: pd.DataFrame, run_dir: Path, stats: Mapping[str, int]
) -> dict[str, Any]:
    """Aggregate numbers of one version, printed and kept in its run.json."""
    seconds = manifest["samples"].to_numpy() / SAMPLING_RATE
    gains = manifest["gain_db"].to_numpy(dtype=float)
    files = len(manifest)
    counts: dict[str, Any] = {
        "files": files,
        "sessions": int(manifest["session"].nunique()),
        "hours": float(seconds.sum() / 3600),
        "clips_over_30_s": int((seconds > LONG_SECONDS).sum()),
        "longest_seconds": float(seconds.max()),
        "median_rms": float(manifest["rms"].median()),
        "max_peak": float(manifest["peak"].max()),
        "peak_limited": int(manifest["peak_limited"].sum()),
        "gain_db": {
            "min": float(gains.min()),
            "median": float(np.median(gains)),
            "max": float(gains.max()),
        },
        "storage_bytes": int(sum((run_dir / name).stat().st_size for name in manifest["file"])),
    }
    if version.method == "shuffle":
        joins = int(stats["joins"])
        counts.update(
            pieces=int(stats["pieces"]),
            pieces_per_clip=stats["pieces"] / files,
            joins=joins,
            kept_neighbours=int(stats["kept_neighbours"]),
            kept_neighbours_share=stats["kept_neighbours"] / joins if joins else None,
        )
        share = counts["kept_neighbours_share"]
        detail = (
            f"pieces per clip {counts['pieces_per_clip']:.1f}; kept neighbours"
            f" {counts['kept_neighbours']:,} of {joins:,} joins"
            + (f" ({share:.2%})" if share is not None else "")
        )
    else:
        frames = int(stats["frames"])
        counts.update(
            frames=frames,
            changed_frames=int(stats["changed_frames"]),
            changed_share=stats["changed_frames"] / frames if frames else None,
        )
        detail = f"frames {frames:,}, changed {counts['changed_frames']:,}"
        if counts["changed_share"] is not None:
            detail += f" ({counts['changed_share']:.2%})"
    print(
        f"{version.name}: {files:,} files from {counts['sessions']} sessions,"
        f" {counts['hours']:.2f} h; median RMS {counts['median_rms']:.4f}, highest peak"
        f" {counts['max_peak']:.4f}; peak-limited {counts['peak_limited']}; gain after the"
        f" transform (dB) min {gains.min():+.2f}, median {np.median(gains):+.2f}, max"
        f" {gains.max():+.2f}; {detail}"
    )
    return counts


def listening_draw(count: int, settings: common.Settings) -> list[int]:
    """The rows of the sorted x0 manifest whose clips get listening copies, in their order."""
    rng = np.random.default_rng(item_seed(settings.listening_seed, "listening"))
    chosen = rng.choice(count, size=settings.listening_segments, replace=False)
    return [int(index) for index in chosen]


def write_listening(
    folder: Path,
    chosen: Sequence[int],
    x0_rows: Sequence[Any],
    x0_dir: Path,
    manifests: Mapping[str, pd.DataFrame],
    run_dirs: Mapping[str, Path],
) -> None:
    """The listening copies of the chosen segments: x0 and every version, read back from file.

    Each copy is the stored clip at the common listening loudness, as the pilot's listening
    checks wrote theirs (``clips.listening_pcm16``), in a 16-bit WAV file ``<k>-<view>.wav``;
    ``key.tsv`` names the segment of each k. No rule reads them.
    """
    folder.mkdir(parents=True, exist_ok=False)
    rows = {
        name: {str(row.segment): row for row in manifest.itertuples(index=False)}
        for name, manifest in manifests.items()
    }
    key = []
    for k, index in enumerate(chosen, start=1):
        x0_row = x0_rows[index]
        segment = str(x0_row.segment)
        clips = {"x0": read_view_clip(x0_dir, x0_row)}
        for name in manifests:
            clips[name] = read_view_clip(run_dirs[name], rows[name][segment])
        for view, clip in clips.items():
            samples = listening_pcm16(clip.audio, SAMPLING_RATE)
            sf.write(folder / f"{k}-{view}.wav", samples, SAMPLING_RATE, "PCM_16", format="WAV")
        key.append({"k": k, "segment": segment})
    pd.DataFrame(key, columns=["k", "segment"]).to_csv(folder / "key.tsv", sep="\t", index=False)


def build_all(
    workspace: Workspace,
    config: Mapping[str, Any],
    settings: common.Settings,
    job: str,
    git: Mapping[str, Any],
    progress: Progress,
) -> dict[str, Any]:
    """Build every version of every segment of the pinned x0 clips, then the listening copies.

    The job's ``progress`` holds the first version's run as soon as its folder exists, and
    the caller records it on a failure (``record_failure``); the other versions' runs that
    exist by then are recorded failed here.

    Returns:
        Each version's run.json content, as written.
    """
    started = time.monotonic()
    print(common.NOTE)
    fade = config["x0_cut"]["fade_ms"] / 1000
    if settings.peak_limit != float(config["views"]["peak_limit"]):
        raise StepError(
            f"wordfree.yaml's peak limit {settings.peak_limit} is not data.yaml's"
            f" views.peak_limit {config['views']['peak_limit']}: the versions are levelled as x2"
        )
    if config["views"]["flac_bits"] != 16:
        raise StepError("the views are stored as 16-bit FLAC (data.yaml, views.flac_bits)")
    pin = dict(config["view_runs"][settings.source_view])
    x0_dir = workspace.resolve(pin["run"])
    manifest = pinned_clips(workspace, config, settings.source_view)
    manifest = manifest.sort_values(["session", "segment"], ignore_index=True)
    segments = [str(segment) for segment in manifest["segment"]]
    if not segments or len(set(segments)) != len(segments):
        raise StepError(f"the pinned x0 manifest holds {len(segments)} rows, not one per segment")
    if len(segments) < settings.listening_segments:
        raise StepError(
            f"{settings.listening_segments} listening copies need as many segments, not"
            f" {len(segments)}"
        )
    chosen = listening_draw(len(segments), settings)
    names = settings.names
    run_dirs = {name: workspace.root / common.view_run(name, job) for name in names}
    listen_dir = workspace.derived / common.FOLDER / f"listen-{job}"
    taken = [folder for folder in (*run_dirs.values(), listen_dir) if folder.exists()]
    if taken:
        raise StepError(f"{len(taken)} output folders of job {job} exist already; never rewritten")
    sessions = int(manifest["session"].nunique())
    print(f"x0: {len(segments):,} clips of {sessions} sessions ({pin['run']}), pin checked")

    shared: dict[str, Any] = {
        "step": common.BUILD_STEP,
        "status": "running",
        "started_utc": utc_now(),
        "git": dict(git),
        "config": {
            "file": str(common.DATA.relative_to(common.REPO)),
            "sha256": sha256_file(common.DATA),
        },
        "settings_file": {
            "file": str(common.SETTINGS.relative_to(common.REPO)),
            "sha256": settings.sha256,
        },
        "inputs": {settings.source_view: pin},
        "environment": {**environment(PACKAGES), "libsndfile": sf.__libsndfile_version__},
        "slurm": {
            "job_id": job,
            "node": socket.gethostname(),
            "cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
        },
    }
    infos: dict[str, dict[str, Any]] = {}
    for version in settings.versions:
        resolved = version.shuffle if version.shuffle is not None else version.flatten
        infos[version.name] = {
            **shared,
            "view": version.name,
            "settings": {
                "version": settings.content["versions"][version.name],
                "resolved": asdict(resolved) if resolved is not None else None,
                "level": settings.content["level"],
                "fade_ms": config["x0_cut"]["fade_ms"],
                "gap_seconds": GAP_SECONDS,
                "rate": SAMPLING_RATE,
            },
            "exploratory": common.exploratory_record(
                common.BUILD_STEP, git, job, settings, version=version.name, method=version.method
            ),
        }
    # The first version's run is the job's progress from the moment its folder exists, so that
    # main records any failure there; the others are made inside the try, which records those
    # that exist.
    run_dirs[names[0]].mkdir(parents=True, exist_ok=False)
    progress.run_dir, progress.info = run_dirs[names[0]], infos[names[0]]
    write_json(run_dirs[names[0]] / "run.json", infos[names[0]])
    made: list[str] = []
    try:
        for name in names[1:]:
            run_dirs[name].mkdir(parents=True, exist_ok=False)
            made.append(name)
            write_json(run_dirs[name] / "run.json", infos[name])
        rows: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
        stats: dict[str, dict[str, int]] = {name: {} for name in names}
        for session, group in manifest.groupby("session", sort=True):
            session_id = int(session)
            for run_dir in run_dirs.values():
                (run_dir / str(session_id)).mkdir()
            for row in group.itertuples(index=False):
                segment = str(row.segment)
                progress.segment = segment
                clip = read_view_clip(x0_dir, row)
                built = build_versions(
                    clip.samples,
                    clip.part_starts,
                    clip.part_ends,
                    settings,
                    segment,
                    fade=fade,
                    peak_limit=settings.peak_limit,
                )
                samples = {"x0": clip.samples, **{name: built[name].pcm16 for name in names}}
                reason = None
                try:
                    check_segment_views(samples, clip.part_starts, clip.part_ends, gap=GAP_SAMPLES)
                except ValueError as error:  # its messages name views, rules and counts only
                    reason = str(error)
                if reason is not None:  # raised here, so that nothing chains to the check's error
                    raise StepError(
                        f"segment {segment}: the versions do not fit x0's parts ({reason})",
                        segment=segment,
                    )
                file = f"{session_id}/{segment}.flac"
                for name in names:
                    values = write_view(run_dirs[name] / file, built[name].pcm16, SAMPLING_RATE)
                    rows[name].append(
                        manifest_row(segment, session_id, file, values, built[name], clip)
                    )
                    for key, value in built[name].stats.items():
                        stats[name][key] = stats[name].get(key, 0) + int(value)
        progress.segment = None
        if any(len(rows[name]) != len(segments) for name in names):
            raise StepError("a version does not hold one clip per segment")
        print(
            "every segment: each version has x0's length and parts, silent gaps and parts that"
            f" start and end at 0; every file read back as written ({len(segments):,} segments)"
        )
        manifests: dict[str, pd.DataFrame] = {}
        for version in settings.versions:
            name = version.name
            table = pd.DataFrame(rows[name], columns=list(MANIFEST_COLUMNS))
            table.to_parquet(run_dirs[name] / "manifest.parquet", index=False)
            sha256 = sha256_file(run_dirs[name] / "manifest.parquet")
            counts = summary(version, table, run_dirs[name], stats[name])
            manifests[name] = table
            infos[name].update(
                counts=counts,
                outputs={"manifest.parquet": sha256},
                output={"file": "manifest.parquet", "sha256": sha256},
            )
        x0_rows = list(manifest.itertuples(index=False))
        write_listening(listen_dir, chosen, x0_rows, x0_dir, manifests, run_dirs)
        listening = {
            "folder": str(listen_dir.relative_to(workspace.root)),
            "segments": len(chosen),
            "seed": settings.listening_seed,
        }
        print(
            f"listening copies: {len(chosen)} segments, x0 and {len(names)} versions each, in"
            f" {listening['folder']} (key.tsv names the segments; no rule reads them)"
        )
        minutes = (time.monotonic() - started) / 60
        for name in names:
            infos[name].update(
                listening=listening,
                status="done",
                finished_utc=utc_now(),
                minutes=round(minutes, 2),
            )
            write_json(run_dirs[name] / "run.json", infos[name])
        for name in names:
            print(f"{name} run: {run_dirs[name].relative_to(workspace.root)}")
            print(f"{name} sha256: {infos[name]['output']['sha256']}")
        print(f"done in {minutes:.1f} min")
        return infos
    except BaseException as caught:
        for name in made:  # the first version's run is the job's progress: main records it
            record_failure(
                caught, Progress(run_dirs[name], infos[name], progress.segment, progress.part)
            )
        raise


def main() -> None:
    os.umask(0o077)
    sys.unraisablehook = quiet_unraisable  # a finaliser's message could hold anything
    progress = Progress()
    try:
        stop_on_sigterm()
        job = common.job_id()
        settings = common.load_settings()
        git = common.check_checkout(settings)
        workspace = get_workspace()
        config = common.read_data_config()
        build_all(workspace, config, settings, job, git, progress)
        return
    except BaseException as caught:
        error = caught  # reported below, outside this clause, so that nothing chains to it
    with contextlib.suppress(BaseException):  # nothing here may print the error's message
        failure = record_failure(error, progress)
        print(failure.line)
        if failure.frames is not None:  # no errors.log holds them: frames and types only
            print(failure.frames, end="", file=sys.stderr)
    raise SystemExit(1)


if __name__ == "__main__":
    main()
