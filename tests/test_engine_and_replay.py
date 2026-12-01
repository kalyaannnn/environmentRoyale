from copy import deepcopy
from dataclasses import replace
import json
import os
import subprocess
import sys

import pytest

from clash_royale.engine import Referee, Scenario, engine_point, verify_and_grade_replay
from clash_royale.taskset import dataset


def example(family):
    return next(row for row in dataset()["eval"].values() if row["scenario"]["family_id"] == family)


def test_read_only_observation_and_illegal_rejection():
    spec = Scenario.from_dict(example("A")["scenario"])
    ref = Referee(replace(spec, elixir_milli=(2999, spec.elixir_milli[1])))
    assert engine_point(3.5, 6.5) == (63000, 117000)
    before = ref.audit()
    board = ref.observe()
    assert "Blue elixir 3.0" in board
    assert ref.audit() == before
    for action in (
        {"cmd": "play", "slot": 4, "x": 3, "y": 8},
        {"cmd": "play", "slot": 0, "x": float("inf"), "y": 8},
    ):
        with pytest.raises(ValueError):
            ref.submit(action)
        assert ref.audit() == before

    row = ref.submit({"cmd": "play", "slot": 0, "x": 3, "y": 8})
    assert row["rejection_reason"] == "NOT_ENOUGH_ELIXIR"
    assert ref.state.tick == spec.start_tick + spec.decision_ticks
    assert ref.spent == 0 and not row["accepted"]
    assert row["application_tick"] is None


def test_scheduled_play_and_auto_resolution_are_replayable():
    for family in ("B", "D"):
        row = example(family)
        spec = Scenario.from_dict(row["scenario"])
        ref = Referee(spec)
        for entry in row["reference"]["decisions"]:
            assert ref.submit(entry["submitted_action"]) == entry
        assert ref.state.tick == ref.end_tick and ref.finished
        assert ref.audit() == row["reference"]
        if family == "B":
            assert ref.outcome().accepted_cards == (spec.objective.only_card,)
        else:
            assert ref.red_plays[0]["tick"] == spec.scheduled_red[0][1]

        changed = deepcopy(ref.audit())
        changed["decisions"][0]["action_hash"] = "0" * 64
        assert not verify_and_grade_replay(spec, changed).integrity


def test_cross_process_reference_replay():
    row = example("E")
    command = """
import json, sys
from clash_royale.engine import Scenario, verify_and_grade_replay
d = json.load(sys.stdin)
result = verify_and_grade_replay(Scenario.from_dict(d["scenario"]), d["reference"])
print(result.reward, result.integrity)
"""
    result = subprocess.run([sys.executable, "-c", command], input=json.dumps(row),
                            capture_output=True, text=True, check=True,
                            env=os.environ | {"PYTHONHASHSEED": "random"})
    assert result.stdout.strip() == "1.0 True"
