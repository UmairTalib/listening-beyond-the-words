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
    # Pinned on 2026-12-05 from scripts/list_followup_runs.py noref, once the runs had ended.
    "runs": {
        "cpg_noref": {
            "r1": {
                "f1": {
                    "run": "runs/pilot/pilot-cpg_noref-r1-f1-20261204-213303",
                    "scores_sha256": "9a226d9ac09537463871779c8c0f81229542ed68e0a4dbedd964711d28c6f1ba",
                    "record_sha256": "2866a7cf433e6e4ad6e3838b090fb3befee788b4d2f088d3d55d5f6ab068e36c",
                },
                "f2": {
                    "run": "runs/pilot/pilot-cpg_noref-r1-f2-20261204-214310",
                    "scores_sha256": "6b3ed5a273a16b2cc7d8e159a8cfc4761240139a10964b33e0aba642b73ff8f1",
                    "record_sha256": "90558e5b024a7a94a789e07017b0101cdc406973c55f3a365ee8f53a50bad854",
                },
                "f3": {
                    "run": "runs/pilot/pilot-cpg_noref-r1-f3-20261204-214655",
                    "scores_sha256": "eb1f3bb0192bd00a7f85e36cf6a83d4f32780a7fff3ca63417f7fbb43f241621",
                    "record_sha256": "d81a980f0e09a0e3578fdc3a2868b8288c83dfbc816ae47c23fed99d0e74693d",
                },
                "f4": {
                    "run": "runs/pilot/pilot-cpg_noref-r1-f4-20261204-222935",
                    "scores_sha256": "2ab31e2759334e0d6bb4385e8efab350454ea9f51ce92beeabecfc6481ffac32",
                    "record_sha256": "51169d6c3ed709d139edba835e377664cbc0d4a0307bea8eedf70f582ab61544",
                },
                "f5": {
                    "run": "runs/pilot/pilot-cpg_noref-r1-f5-20261204-224324",
                    "scores_sha256": "d309c0f9609f10826d6930c015e07e5a6cfc5b2376f23607077a4fd5b6d5a8b9",
                    "record_sha256": "c955c25c0b0097831382f13b3659a4e12b2897801743463c110c703301f05636",
                },
            },
            "r2": {
                "f1": {
                    "run": "runs/pilot/pilot-cpg_noref-r2-f1-20261204-224408",
                    "scores_sha256": "5b76010634b837478ee5ea89e48818762c3c4c69a3ad34de34ac6b48bc14de26",
                    "record_sha256": "bbd644c9d391c897dc5561cf55c7eaf0188bf9c95be9d815a77e8fb997e8cd2d",
                },
                "f2": {
                    "run": "runs/pilot/pilot-cpg_noref-r2-f2-20261204-225137",
                    "scores_sha256": "953350f363265b7f0786d0333aa90b200201a3538870b4a4e1fa739102cc1adf",
                    "record_sha256": "763213d5ad2f912b02394936ba6b62e40f3ae2c3619a907b0bd4c6c52666c779",
                },
                "f3": {
                    "run": "runs/pilot/pilot-cpg_noref-r2-f3-20261204-225331",
                    "scores_sha256": "02349da0b3ea7753e5d9c2bb98cbc654fd4da4efc6eeeee0d5c7fee0574a5cb9",
                    "record_sha256": "c81ee3846fd8cc086bc547e1cd1c163051671e7a4f29398ea27c42945845f524",
                },
                "f4": {
                    "run": "runs/pilot/pilot-cpg_noref-r2-f4-20261204-225331",
                    "scores_sha256": "de92d229e9d196b7e509d825b4b0b1711f63e32b96660d28231d268eefdb7b26",
                    "record_sha256": "11ac4462d1360e801438e851b58daba53ba9400a24ec0a6fb7385eae89ef9e56",
                },
                "f5": {
                    "run": "runs/pilot/pilot-cpg_noref-r2-f5-20261204-232422",
                    "scores_sha256": "f2b5d5f099ff3b90601fab7090eb193010c310b7d0fa56a08ea06aa4c2419b76",
                    "record_sha256": "2429e9f9241355b57ade085d43e53169ad93ad251de4743e97fa375899b647fd",
                },
            },
        }
    },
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
    # Pinned on 2026-12-05 from scripts/list_followup_runs.py pilot2, once the runs had ended.
    "runs": {
        "b0": {
            "r1": {
                "f1": {
                    "run": "runs/pilot2/pilot2-b0-r1-f1-20261205-003312",
                    "scores_sha256": "2959c34f389d8d77728d6ce2e90d1c65cb7d7b5eed2ea656f7053e3937f01a26",
                    "record_sha256": "0cd0ebeca3f3e511e4fadfbeab1f7189d38015b1ebf59cf9863f845056821c32",
                },
                "f2": {
                    "run": "runs/pilot2/pilot2-b0-r1-f2-20261205-010022",
                    "scores_sha256": "344b15deb609a74ab1585e3d26a0f5a471866ae073b49e227d355fd2bfa3b418",
                    "record_sha256": "55e1e34ee2b0c02c899dcde8e122411f7117f21f41516b5c5ec4b70527bd8a9c",
                },
                "f3": {
                    "run": "runs/pilot2/pilot2-b0-r1-f3-20261205-011341",
                    "scores_sha256": "b4b35c81f121de2e699d86533da7ea9a99d982e8ef9716c874307b454380488b",
                    "record_sha256": "d13c1fb2e3e2990279cb58ae7688ce9366e4729f6c41e103ffdbe60ab0235949",
                },
                "f4": {
                    "run": "runs/pilot2/pilot2-b0-r1-f4-20261205-011441",
                    "scores_sha256": "b582610cde65bd30cfb5511da87b403274e8c7f3adfd155ea2420fc0223f4441",
                    "record_sha256": "f4222d152d5e62bb701fa1c5322c11daf2ea27bab487e1420bfb6c7233d68ebc",
                },
                "f5": {
                    "run": "runs/pilot2/pilot2-b0-r1-f5-20261205-014131",
                    "scores_sha256": "129781154ae30f44879eebef028ae7c60828aa2069f3a697e71e5c9f5102fe30",
                    "record_sha256": "26185e7d13f3a7c768fc01405d667c476d07950ec252e5de4364155709e7078a",
                },
            },
            "r2": {
                "f1": {
                    "run": "runs/pilot2/pilot2-b0-r2-f1-20261205-043409",
                    "scores_sha256": "0fb652dc7d2cc5f64d173fa0a1785bb6b69ee069ab557d450355c6bea9a741aa",
                    "record_sha256": "8f6912edd862fc7ab2e7fa74484d076acfb3413ba6500a02c797de05bdb0e0c6",
                },
                "f2": {
                    "run": "runs/pilot2/pilot2-b0-r2-f2-20261205-043409",
                    "scores_sha256": "a167ae858659080b8acf633f3a25685a9fa208d5805c9d622cbdf446dcde4901",
                    "record_sha256": "4b1a800c8e5e11093c044afcf14a4104dcda3d3b617fc0709f2d5f0198775029",
                },
                "f3": {
                    "run": "runs/pilot2/pilot2-b0-r2-f3-20261205-044305",
                    "scores_sha256": "3fad3ed496b5d5e6ef9839f81e3d00dcf0eebf22f69a5154e652af7c66c302b6",
                    "record_sha256": "a1d14c4dc09fa07bf261c2a8ae4e86377cbf5fcd163c5591991f09c8af037a53",
                },
                "f4": {
                    "run": "runs/pilot2/pilot2-b0-r2-f4-20261205-044959",
                    "scores_sha256": "dea4cf04a3dcd7938026dd70376eb5c9e7d4ddbe7502ef30c50ce6a54d3ca54b",
                    "record_sha256": "861ba14e07c24bba82d7d2584a3fb7bfb4d362384b51b166456a8e52763a7d64",
                },
                "f5": {
                    "run": "runs/pilot2/pilot2-b0-r2-f5-20261205-045749",
                    "scores_sha256": "614f502a538f440280a95fd75bec88e313efbb106f7772889fcf255cc6bd8d6d",
                    "record_sha256": "b972e01bb449e151d9b96c902ef190a4e67b5b9c72e1592d02bf4d0c7ffa3b57",
                },
            },
        },
        "cpg": {
            "r1": {
                "f1": {
                    "run": "runs/pilot2/pilot2-cpg-r1-f1-20261205-015319",
                    "scores_sha256": "aaac9e624cb918c77b9738dc82f3263d990f80363df732f1126ec0988491add6",
                    "record_sha256": "f52320ca924073f38f76b20fe2c3c4f9b1b87ca009ef8ca1794a3fc727ba1830",
                },
                "f2": {
                    "run": "runs/pilot2/pilot2-cpg-r1-f2-20261205-015840",
                    "scores_sha256": "4dbf31cc890f6acacbb846c9ecb103d618ca65014bcce616f5c719db9f059a15",
                    "record_sha256": "62598e84027bdd41646d7b263bb8286873534b41ec342aba02e91bcaa0b37629",
                },
                "f3": {
                    "run": "runs/pilot2/pilot2-cpg-r1-f3-20261205-022405",
                    "scores_sha256": "8b2c32b38ce60f4bf644e9d3bd8786689b6ee1525b0b7dcc6e78e0da76f1c629",
                    "record_sha256": "80d98707db93c975fa9ddb6ca9d56801c9eecd266dfa36e0885a3667f03d3158",
                },
                "f4": {
                    "run": "runs/pilot2/pilot2-cpg-r1-f4-20261205-030821",
                    "scores_sha256": "0416e9b1c55082d1f0a8545416b51b693d13a3d16d39bc6e1bccb35fc0a21eec",
                    "record_sha256": "b3eed6273b08a6a1dfddc55a51990237fdb14e0eb858cd1c5f0b07bd2ffb5668",
                },
                "f5": {
                    "run": "runs/pilot2/pilot2-cpg-r1-f5-20261205-031423",
                    "scores_sha256": "73e1fd9cada85de15aa79e6cdc02e9e9df4fdcc9cacc362e919bcc40b40f4dd5",
                    "record_sha256": "10eb4939eb7d84387a645a8d6fa5faa67cf5f9853a73ab4f1eeff7ae0b4dcbec",
                },
            },
            "r2": {
                "f1": {
                    "run": "runs/pilot2/pilot2-cpg-r2-f1-20261205-050553",
                    "scores_sha256": "74d64571aff4943225d486d5def7111dfae0629e4ea2a92bced31cb72f65ac08",
                    "record_sha256": "355356bd57f5f767d1fa831873dad26894644d6010d31af8a0db1478d9680550",
                },
                "f2": {
                    "run": "runs/pilot2/pilot2-cpg-r2-f2-20261205-050936",
                    "scores_sha256": "db291392f3f0bf3c74e40552e27bfc0864d2c9c0aba7f8f967c5a4f25ad7be11",
                    "record_sha256": "62937942e01ca4c92f019c2645e4a007a6109c59d37f5b824de05b7f7c042bfb",
                },
                "f3": {
                    "run": "runs/pilot2/pilot2-cpg-r2-f3-20261205-051126",
                    "scores_sha256": "2daadac76d11b8d09adebd254715022a1c7615dcc8209478bbc5485a4d148e15",
                    "record_sha256": "530c6252cca7ceb19bc693b1d9e46f49ad8faa9cd0eaeebed238dd1af769016d",
                },
                "f4": {
                    "run": "runs/pilot2/pilot2-cpg-r2-f4-20261205-051349",
                    "scores_sha256": "02db1f03919a761f86445c8fac2e4c12781164bcc2959fb2bff7acfd7db53801",
                    "record_sha256": "3b47b9dae5f0da67083beb112ed582d0a1f595187aa27ca29fb7b1d96ba6022f",
                },
                "f5": {
                    "run": "runs/pilot2/pilot2-cpg-r2-f5-20261205-051553",
                    "scores_sha256": "995ab7ed6d9c56aa0c8f5811033bbbca643a1c99e7cd2f4495eec981217127fd",
                    "record_sha256": "44a02660e5ddaddade5c30c86ff45ba839f24e53669f89590f79e756316137b4",
                },
            },
        },
    },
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
