from collections import Counter
from dataclasses import replace
import json

from royalegym import RustEngine

from clash_royale.engine import Scenario, digest, verify_and_grade_replay
from clash_royale.generate_dataset import admit, lineage_allowed, precision, run_plan, unit_signature
from clash_royale.taskset import data_root, dataset


def test_every_published_row_passes_all_three_gates():
    data = dataset()
    manifest = json.loads(data_root().joinpath("manifest.json").read_text())
    engine = RustEngine()
    lineages = {}
    positions = set()
    for split, expected in (("train", 6), ("eval", 4)):
        rows = list(data[split].values())
        lineages[split] = set()
        assert len(rows) == expected * 6
        assert Counter(row["scenario"]["family_id"] for row in rows) == dict.fromkeys("ABCDEF", expected)
        assert manifest["splits"][split]["sha256"] == digest(rows)
        for row in rows:
            spec = Scenario.from_dict(row["scenario"])
            signature = unit_signature(spec.units)
            assert signature not in positions and lineage_allowed(spec)
            positions.add(signature)
            lineages[split].add((spec.family_id, spec.archetype_template))
            assert verify_and_grade_replay(spec, row["reference"]).reward == 1.0
            assert not run_plan(spec, engine=engine)[0]
            assert not run_plan(spec, engine=engine, greedy=True)[0]
            result = precision(spec, tuple(tuple(p) for p in row["plan"]), engine)
            assert result == row["precision"]
            assert result["failed"] * 2 >= result["total"]
    assert lineages["train"].isdisjoint(lineages["eval"])


def test_rejects_v9_and_trivial_or_unsolved_scenarios(monkeypatch):
    row = next(iter(dataset()["eval"].values()))
    spec = Scenario.from_dict(row["scenario"])
    plan = tuple(tuple(p) for p in row["plan"])
    engine = RustEngine()
    for seed in (1, 42, 103, 105, 106, 107, 108, 109, 110, 701, 702, 703, 1701, 1702, 1703, 1704):
        assert not lineage_allowed(replace(spec, seed=seed))
    assert not lineage_allowed(replace(spec, archetype_template="hog-body-block"))
    assert not lineage_allowed(replace(spec, units=((1, "HogRider", 2.5, 18.5, 100),)))
    assert admit(spec, (), engine) is None
    assert admit(replace(spec, units=()), (plan,), engine) is None

    # Isolate the third gate by making the solver/controls disagree but all
    # neighboring variants preserve success.
    class WinningRef:
        accepted_cards = ("Cannon",)
    def insensitive(_spec, actions=(), **_kwargs):
        return (bool(actions), WinningRef())
    monkeypatch.setattr("clash_royale.generate_dataset.run_plan", insensitive)
    assert admit(spec, (plan,), engine) is None
