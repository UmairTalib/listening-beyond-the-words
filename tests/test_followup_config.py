"""The settings of the pilot's follow-up checks, pinned value by value.

Every value of the follow-up checks' settings files is pinned here with its type (10000 is
not 10000.0) and in its order, as docs/pilot_followup.md fixed them on 2026-12-04, before any
number of any check existed: configs/pilot/voice_model.yaml, models_followup.yaml,
cpg_noref.yaml and noref.yaml, and configs/pilot2/train.yaml, b0.yaml, cpg.yaml and
evaluate.yaml. The first pilot's own files must stay as that pilot froze them, byte for
byte, so their SHA-256 are pinned here too.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from listening_beyond_words.models import load_pins
from listening_beyond_words.segments import SEGMENT_WORDS
from listening_beyond_words.voicecheck import FUNCTIONAL_NAMES

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "configs" / "pilot"
PILOT2 = ROOT / "configs" / "pilot2"
VOICE_MODEL = {
    "view": "x0",
    "partition_rounds": [1, 2],
    "egemaps": {"rules": "probe", "statistics": ["mean"]},
    "affect": {
        "model": "affect",
        "ratings": ["arousal", "dominance", "valence"],
        "unit": "clip",
        "statistics": ["mean", "sd"],
        "silence_check": {
            "seconds": 1.0,
            "ratings": [0.5460754, 0.6062266, 0.40431657],
            "tolerance": 1.0e-3,
        },
    },
    "timing": {
        "words": 40,
        "in_clips": ["speech_rate", "pause_ratio", "pause_length"],
        "outside_clips": ["reply_delay", "own_gap"],
        "pause_min_ms": 250,
        "statistics": ["mean", "sd", "p10", "p50", "p90"],
    },
    "level": {"statistics": ["mean", "sd"]},
    "classifier": {
        "drop": "zero_variance",
        "standardise": "training",
        "penalty": "l2",
        "c": 0.5,
        "class_weight": "balanced",
        "max_iter": 5000,
    },
    "rows": {
        "read": ["all_119", "in_clips_109"],
        "groups": [
            "egemaps_88",
            "affect_6",
            "timing_25",
            "timing_in_clips_15",
            "timing_outside_10",
            "affect_timing_31",
        ],
        "control": ["gender"],
        "sensitivity": ["all_119_with_level"],
    },
    "differences": [
        ["all_119", "gender"],
        ["in_clips_109", "gender"],
        ["all_119", "in_clips_109"],
        ["all_119_with_level", "all_119"],
    ],
    "reading": {"as_reported_at_least": 0.68, "not_seen_below": 0.6},
    "bootstrap": {"resamples": 10000, "seed": 112, "levels": [0.8, 0.95]},
}
CPG_NOREF = {
    "extends": "train.yaml",
    "arm": "cpg_noref",
    "views": ["x1", "x0", "x2"],
    "lambda_g": 1.0,
    "reference": "none",
}
NOREF = {
    "arm": "cpg_noref",
    "pilot_arms": ["zeroshot", "b0", "b1", "cpg"],
    "views": ["x0", "rev"],
    "differences": [["cpg", "cpg_noref"], ["cpg_noref", "b1"], ["cpg_noref", "b0"]],
    "bootstrap": {"resamples": 10000, "seed": 113, "levels": [0.8, 0.95]},
    "reading": {"view": "x0", "visible_at_least": 0.03},
    "runs": {},
}
VALIDATION = {
    "share": 0.15,
    "stream": "validation",
    "checkpoints": "epoch_end",
    "view": "x0",
    "measure": "auroc",
    "tie": "earlier_epoch",
}
PILOT2_ARMS = {
    "b0": {"extends": "train.yaml", "arm": "b0", "views": ["x0"]},
    "cpg": {"extends": "train.yaml", "arm": "cpg", "views": ["x1", "x0", "x2"], "lambda_g": 1.0},
}
PILOT2_EVALUATE = {
    "arms": ["zeroshot", "b0", "cpg"],
    "views": ["x0", "rev"],
    "differences": [["cpg", "b0"], ["b0", "zeroshot"], ["cpg", "zeroshot"]],
    "bootstrap": {"resamples": 10000, "seed": 114, "levels": [0.8, 0.95]},
    "checks": {"f3_min_auroc": 0.6},
    "rule": {"green_at_least": 0.03, "red_at_most": -0.04},
    "epochs": {"saved": [1, 2, 3], "untrained": 0},
    "runs": {},
}
# The first pilot's settings files, as that pilot froze and recorded them.
FROZEN = {
    "data.yaml": "8d7f3641a851ae2f1c91865a9e5665343b37816b2b39cf2cb67b0995c8b8e98b",
    "models.yaml": "b2063cd7db87b92eea9c141660ae9586d5318a244a806c8487d954c8bc0e730d",
    "train.yaml": "a29d5c342a9d4ca6a5deb6ab42c1739ddf1a2cb7e1e22cf19aa15a8ce3449f10",
    "b0.yaml": "7af4af83ca5eeca6c35627fb519abbfbb8cebf39bbeef8370c31a265d6097bc1",
    "b1.yaml": "ceb7e280bd9cc0d4962daeec8e1e7a3d52799a1b35bd9a232ed217ba33b63681",
    "cpg.yaml": "c2b8851274d2e72f7dfe5c5b3907289e4adadc87ea64b879886eee3557bf9b44",
    "zeroshot.yaml": "2eacc88fd14ea6c53aa5377ebbf3bacc0390cebafd799e50ef0cf765fe4eb3ed",
    "evaluate.yaml": "f5d0db07d05e20571ce583949a3d5b9200139c15bd2ffd4a2fe5e1005c193809",
    "probe.yaml": "11cc8e333837cbdd386f78f80ee55f6d275bc57240c66ca6b18dd30ff2f814fc",
    "power.yaml": "cd483a94dfebca25dd284f30488b30b7b272ce0d34768e8bd3005013674bb842",
}
FOLLOW_UP = ("voice_model.yaml", "models_followup.yaml", "cpg_noref.yaml", "noref.yaml")


def load(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(config, dict)
    return config


def seeds(value: Any, named: bool = False) -> set[int]:
    """Every whole number under a key that names a seed, in nested blocks and lists too."""
    if isinstance(value, dict):
        return {
            seed for key, item in value.items() for seed in seeds(item, named or "seed" in str(key))
        }
    if isinstance(value, list):
        return {seed for item in value for seed in seeds(item, named)}
    if named and isinstance(value, int) and not isinstance(value, bool):
        return {value}
    return set()


def same(found: dict[str, Any], expected: dict[str, Any]) -> bool:
    """Equal in value, type and order: JSON tells 1 from 1.0 and true from 1."""
    return found == expected and json.dumps(found) == json.dumps(expected)


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        (PILOT / "voice_model.yaml", VOICE_MODEL),
        (PILOT / "cpg_noref.yaml", CPG_NOREF),
        (PILOT / "noref.yaml", NOREF),
        (PILOT2 / "b0.yaml", PILOT2_ARMS["b0"]),
        (PILOT2 / "cpg.yaml", PILOT2_ARMS["cpg"]),
        (PILOT2 / "evaluate.yaml", PILOT2_EVALUATE),
    ],
    ids=lambda value: value.name if isinstance(value, Path) else "",
)
def test_each_settings_file_pins_every_value_with_its_type_in_this_order(
    path: Path, expected: dict[str, Any]
) -> None:
    assert same(load(path), expected)


def test_the_first_pilots_settings_files_stay_byte_for_byte() -> None:
    found = {name: hashlib.sha256((PILOT / name).read_bytes()).hexdigest() for name in FROZEN}
    assert found == FROZEN
    # Every other file of the folder belongs to the follow-up checks.
    assert sorted(path.name for path in PILOT.glob("*.yaml")) == sorted([*FROZEN, *FOLLOW_UP])


def test_the_second_pilot_trains_with_the_first_pilots_settings_and_one_new_block() -> None:
    first, second = load(PILOT / "train.yaml"), load(PILOT2 / "train.yaml")
    assert list(second) == [*first, "validation"]
    shared = {key: second[key] for key in first}
    assert same(shared, first)
    assert same(second["validation"], VALIDATION)
    assert second["validation"]["view"] in second["scoring"]["views"]


def test_the_second_pilots_arms_are_the_first_pilots_b0_and_cpg() -> None:
    for arm, expected in PILOT2_ARMS.items():
        assert same(load(PILOT / f"{arm}.yaml"), expected)  # so the two folders' arm files agree
    assert sorted(path.name for path in PILOT2.glob("*.yaml")) == [
        "b0.yaml",
        "cpg.yaml",
        "evaluate.yaml",
        "train.yaml",
    ]


def test_the_second_pilot_reads_the_first_pilots_rule_and_checks() -> None:
    first, second = load(PILOT / "evaluate.yaml"), load(PILOT2 / "evaluate.yaml")
    assert same(second["rule"], first["rule"])
    assert same(second["checks"], first["checks"])
    assert second["views"] == first["views"] == load(PILOT2 / "train.yaml")["scoring"]["views"]
    assert second["bootstrap"]["resamples"] == first["bootstrap"]["resamples"]
    assert second["bootstrap"]["levels"] == first["bootstrap"]["levels"]
    assert second["differences"][0] == first["differences"][0] == ["cpg", "b0"]  # Δ comes first
    assert second["epochs"]["saved"] == list(range(1, load(PILOT2 / "train.yaml")["epochs"] + 1))
    assert second["epochs"]["untrained"] == 0


def test_cpg_noref_is_cpg_without_its_reference() -> None:
    cpg, noref = load(PILOT / "cpg.yaml"), load(PILOT / "cpg_noref.yaml")
    assert {**cpg, "arm": "cpg_noref", "reference": "none"} == noref
    assert "reference" not in cpg  # CPG's own file names none: its gain keeps the reference


def test_the_analysis_of_cpg_noref_follows_the_pilot_analysis() -> None:
    config, evaluate = load(PILOT / "noref.yaml"), load(PILOT / "evaluate.yaml")
    assert config["arm"] == load(PILOT / "cpg_noref.yaml")["arm"]
    assert config["pilot_arms"] == evaluate["arms"]
    assert config["views"] == evaluate["views"]
    assert config["bootstrap"]["resamples"] == evaluate["bootstrap"]["resamples"]
    assert config["bootstrap"]["levels"] == evaluate["bootstrap"]["levels"]
    assert config["reading"]["visible_at_least"] == evaluate["rule"]["green_at_least"]
    arms = {config["arm"], *config["pilot_arms"]}
    assert all(set(pair) <= arms and config["arm"] in pair for pair in config["differences"])


def test_each_new_seed_is_one_that_no_other_config_uses() -> None:
    new = {
        "voice_model.yaml": seeds(load(PILOT / "voice_model.yaml")),
        "noref.yaml": seeds(load(PILOT / "noref.yaml")),
        "pilot2/evaluate.yaml": seeds(load(PILOT2 / "evaluate.yaml")),
    }
    assert new == {"voice_model.yaml": {112}, "noref.yaml": {113}, "pilot2/evaluate.yaml": {114}}
    frozen = set()
    for name in FROZEN:
        frozen |= seeds(load(PILOT / name))
    assert set(range(101, 112)) - {104, 107} <= frozen  # the walk finds the first pilot's seeds
    assert not frozen & {112, 113, 114}


def test_the_voice_models_rows_add_up_to_the_measures_that_their_names_give() -> None:
    config = load(PILOT / "voice_model.yaml")
    statistics = len(config["timing"]["statistics"])
    in_clips = len(config["timing"]["in_clips"]) * statistics
    outside = len(config["timing"]["outside_clips"]) * statistics
    affect = len(config["affect"]["ratings"]) * len(config["affect"]["statistics"])
    egemaps = len(FUNCTIONAL_NAMES) * len(config["egemaps"]["statistics"])
    assert (egemaps, affect, in_clips, outside) == (88, 6, 15, 10)
    assert egemaps + affect + in_clips + outside == 119
    assert egemaps + affect + in_clips == 109
    assert affect + in_clips + outside == 31
    assert config["timing"]["words"] == SEGMENT_WORDS
    rows = [name for kind in config["rows"].values() for name in kind]
    assert len(rows) == 10
    assert len(set(rows)) == len(rows)
    assert all(set(pair) <= set(rows) for pair in config["differences"])
    # No list is longer than 7, so that run.json, which records the settings, holds no list
    # that could hold a number per participant (wordcheck_fakes.LONGEST_LIST).
    assert all(len(kind) <= 7 for kind in config["rows"].values())
    reading = config["reading"]
    assert 0.5 < reading["not_seen_below"] < reading["as_reported_at_least"] < 1.0


def test_the_voice_model_draws_as_the_pilot_analysis_and_reads_pinned_inputs() -> None:
    config, evaluate, data = (
        load(PILOT / "voice_model.yaml"),
        load(PILOT / "evaluate.yaml"),
        load(PILOT / "data.yaml"),
    )
    assert config["bootstrap"]["resamples"] == evaluate["bootstrap"]["resamples"]
    assert config["bootstrap"]["levels"] == evaluate["bootstrap"]["levels"]
    assert config["view"] in data["view_runs"]
    for pin in ("labels", "partitions", "segments", "daicwoz_transcripts", "daicwoz_cut"):
        assert pin in data


def test_the_affect_model_is_pinned_to_a_commit_in_a_file_of_its_own() -> None:
    pins = load_pins(PILOT / "models_followup.yaml")
    assert list(pins) == [load(PILOT / "voice_model.yaml")["affect"]["model"]] == ["affect"]
    pin = pins["affect"]
    assert pin.repo_id == "audeering/wav2vec2-large-robust-12-ft-emotion-msp-dim"
    assert pin.revision == "6eba34a2485ea31cb03600241787c3a5edab8626"
    assert pin.ignore == ("pytorch_model.bin",)
    assert "affect" not in load_pins(PILOT / "models.yaml")
