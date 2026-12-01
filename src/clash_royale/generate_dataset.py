"""Deterministic original scenario recipes and three-gate admission."""

from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from itertools import product
import argparse
import json
from pathlib import Path
import random

from royalegym import RustEngine

from clash_royale.engine import Referee, Scenario, digest, engine_point, verify_and_grade_replay
from clash_royale.objectives import Objective, objective_passed

BLOCKED_SEEDS = frozenset({1, 42, 103, 105, 106, 107, 108, 109, 110, 701, 702, 703,
                           1701, 1702, 1703, 1704})
BLOCKED_TEMPLATES = frozenset("""
critical-cycle-conversion cycle-and-connect timed-spell-a reserve-counter-a second-wave-air-race
sustained-tower-race bait-damage-sequence spell-placement supported-tank-conversion tower-race-b
critical-cycle-and-connect split-lane-conversion hog-body-block successive-threats-mirror
mini-pekka-kite unequal-threats balloon-fireball counterpush cycle-to-lethal-plus tower-race-defend
protect-the-lead
""".split())

# Fingerprints of sorted (seat, card, Blue x/y subtiles), extracted offline.
BLOCKED_SIGNATURES = frozenset({
    "0488f20302b17641e6c08fa76a11ecc1bd200f2ef5ad3f9865f4f009b6443082",
    "151a48631e39f317422ab529bfac30b30f3b0f7b0441c2765de98a33691e0707",
    "17f424d0f64bb911844bbbdc6e790a1a19c9563dc17aa3bb0f92de7cd1ac4dc3",
    "2ce00f2217248cf10fb76bed93a7d3296c3de7c2525a00c287b802d3c3240db7",
    "3080be3543a57ef4ebc835eedcd0741655fe082b1cadc21eef98e7b4bf05c12b",
    "30a2c7b2c51a9746606c2bd0e9de673a55d1e6e2aad28af4a0932afc760651ba",
    "335702e2dcc8005ff9bc8e1ae16db25a6906b3c8553d2959698c5c1a966c402f",
    "3eafd0839ce34ca48180bac9ebca557e22d6956a5b6ef8476ea3c277b6ffc46a",
    "6626464a046b32eafae599ad0d9ccadf2bbd8e7fb8bd0171992ec437bab7601b",
    "6dc3ccb4cdcac643be4d403129617cb67dd75ba7bbf60dd195180ba6bd9b42a1",
    "6ef5b245818ee8ab4eb41a2b955e23adf71ad71953ac9d892025b8cd3d2fa557",
    "7177afbb4a2440bf66ad06ec70489e708d8e1374e1f2ce2d1ebc1672c81064fe",
    "733556d1f30bd05e804e29ed2bb768e14bb9e888fbef4542fadd5aa7efd70f48",
    "98f7eec02fee7f6fc841a5be29ccc0bf074f635a9bb1c6be5e812eaf59e14897",
    "acedd85e1cd5bf5c2d3b826b8b5a04484af88c0479e723fe12d015d43f61fed2",
    "cc5694c5a2b321fb2bde54b1536f47c08f7f9bf22e8963dde86aca8badf6c144",
    "f8f56c831e6cfbbcd6067d220e2552e730341a8834eef8b0b60bcdee06afd79a",
})
FAMILIES = "ABCDEF"


def unit_signature(units) -> str:
    return digest(sorted((team, card, *engine_point(x, y)) for team, card, x, y, *_ in units))


def lineage_allowed(spec: Scenario) -> bool:
    return (
        spec.seed not in BLOCKED_SEEDS
        and not any(
            label == blocked or label.endswith("-" + blocked)
            for label in (spec.id, spec.archetype_template)
            for blocked in BLOCKED_TEMPLATES
        )
        and unit_signature(spec.units) not in BLOCKED_SIGNATURES
    )


def play(slot, x, y):
    return {"cmd": "play", "slot": slot, "x": x, "y": y}


WAIT = {"cmd": "wait"}
RED = ("GoblinBarrel", "Miner", "Rocket", "RoyalRecruits",
       "Golem", "Pekka", "LavaHound", "MegaKnight")
BASES = ((4824, 3052, 3052), (4824, 3052, 3052))


def run_plan(spec, plan=(), *, greedy=False, engine=None, audited=False):
    """Play an indexed plan; unspecified decisions are waits."""
    ref = Referee(spec, engine, audited=audited)
    actions = dict(plan)
    while not ref.finished:
        action = actions.get(len(ref.entries), WAIT)
        if greedy:
            state = ref.state
            affordable = [
                (-card.elixir, slot)
                for slot, card_id in enumerate(state.players[0].hand)
                if (card := ref.cards.get(card_id)) is not None
                and (not spec.objective.only_card or card.name == spec.objective.only_card)
                and card.elixir * 1000 <= state.players[0].elixir_milli
            ]
            if affordable:
                action = play(min(affordable)[1], 9, 12)
        try:
            ref.submit(action)
        except ValueError:
            return False, None
    return objective_passed(spec.objective, ref.outcome()), ref


def perturbations(plan, primary):
    index, action = plan[primary]
    for coordinate in ("x", "y"):
        for delta in (-1, 1):
            modified = dict(action, **{coordinate: action[coordinate] + delta})
            yield (*plan[:primary], (index, modified), *plan[primary + 1:])
    for delta in (-1, 1):
        new = index + delta
        if new >= 0 and all(new != at for at, _ in plan):
            yield tuple(sorted((*plan[:primary], (new, action), *plan[primary + 1:])))


def precision(spec, plan, engine):
    for primary in range(len(plan)):
        results = [run_plan(spec, p, engine=engine)[0] for p in perturbations(plan, primary)]
        if results and results.count(False) * 2 >= len(results):
            return {"primary": primary, "failed": results.count(False), "total": len(results)}
    return None


def admit(spec, candidates, engine):
    if not lineage_allowed(spec):
        return None
    if run_plan(spec, engine=engine)[0] or run_plan(spec, greedy=True, engine=engine)[0]:
        return None
    for plan in candidates:
        won, ref = run_plan(spec, plan, engine=engine)
        if not won:
            continue
        if len(ref.accepted_cards) != len(plan):
            continue
        if spec.family_id == "E" and (ref.accepted_cards[-1] != "Fireball"
                                      or ref.accepted_cards.count("Fireball") != 1):
            continue
        result = precision(spec, plan, engine)
        if not result:
            continue
        _, recorded = run_plan(spec, plan, engine=engine, audited=True)
        audit = recorded.audit()
        if verify_and_grade_replay(spec, audit).reward == 1.0:
            return {"scenario": asdict(spec), "reference": audit, "plan": plan, "precision": result}
    return None


def recipe(family, lineage, attempt):
    # Lineage controls a separate geometry band and variant controls a seed-local jitter.
    seed = 20000 + FAMILIES.index(family) * 10000 + lineage * 200 + attempt
    rng = random.Random(seed)
    lane = 3.5 if lineage % 2 == 0 else 14.5
    polarity = 1 if lane < 9 else -1
    shift = rng.choice((-0.35, -0.15, 0.15, 0.35))
    shift += (lineage // 2) * 0.045
    target = lane + shift
    slot = 1 if lane < 9 else 2
    rslot = 2 if slot == 1 else 1
    b_hp, r_hp = [*BASES[0]], [*BASES[1]]
    elixir, red_elixir, start, ticks, horizon = 4000, 0, 260, 40, 280
    blue = ("Fireball", "Zap", "Log", "Cannon", "IceGolemite", "Skeletons", "Knight", "Archer")
    red, schedule, policy, disclose = RED, (), "scripted", False
    plans = None

    if family == "A":
        ticks, horizon, elixir = 10, 180, 4000
        threat = ("HogRider", "BattleRam", "RamRider")[lineage % 3]
        b_hp[slot] = rng.randint(20, 220)
        units = ((1, threat, target, rng.uniform(13.15, 16.65), rng.randint(520, 940)),)
        blue = ("Cannon", "IceGolemite", "Skeletons", "IceSpirits", "Zap", "Log", "Knight", "Archer")
        obj = Objective("defend", (0, 1, 2), 0, 4)
        plans = (((t, play(0, x, y)),) for t, x, y in product(
            range(4), (lane + polarity * k for k in (2.7, 3.4, 4.0)),
            (9, 10.5, 11.5, 12.3, 13.25),
        ))

    if family == "B":
        ticks, horizon = (10 if lineage % 2 == 0 else 20), 200
        b_hp[slot] = (rng.randint(305, 350) if lineage % 3 == 2 else
                      rng.randint(245, 350) if lineage % 3 == 0 else rng.randint(55, 145))
        pairs = (("Balloon", "Minions"), ("Musketeer", "Goblins"), ("Wizard", "Skeletons"))
        threat, swarm = pairs[lineage % len(pairs)]
        y = rng.uniform(8.2, 10.8) if lineage % 3 == 2 else rng.uniform(10.4, 13.4)
        spell = ("Fireball", "Arrows", "Log")[lineage % 3]
        # HP is an explicit continuation override. Spell thresholds differ by kit.
        if spell == "Log":
            units = ((1, threat, target, y, 235),
                     (1, swarm, target + polarity * rng.uniform(0.35, 0.95), y + 2.6, 70))
        else:
            units = ((1, threat, target, y, (280, 240)[lineage % 3]),
                     (1, swarm, target + polarity * rng.uniform(1.0, 2.7), y + 0.8, 105))
        blue = (spell, "Knight", "Cannon", "Zap", "IceGolemite", "Skeletons", "Archer", "Miner")
        obj = Objective("one_spell", (0, 1, 2), (240, 0, 300)[lineage % 3], 4, only_card=spell)
        aim_y = (4.8, 5.7, 6.8, 7.6, 8.6) if spell == "Log" else (
            y - 2.4, y - 1.5, y - 0.55, y + 0.4, y + 1.2
        )
        plans = (((t, play(0, x, sy)),) for t, x, sy in product(
            range(5), (target + polarity * k for k in (-0.65, 0.25, 1.0, 1.7)), aim_y
        ))

    if family == "C":
        elixir, horizon = 7000, 240
        b_hp[1], b_hp[2] = rng.randint(25, 110), rng.randint(290, 390)
        units = ((1, "Musketeer", 3.5 + shift, rng.uniform(11.8, 14.4), 270),
                 (1, "Balloon", 14.5 - shift, rng.uniform(11.8, 15.4), 530))
        obj = Objective("defend", (1, 2), 240, 7, 4)
        blue = ("Fireball", "Cannon", "Skeletons", "Archer", "Zap", "Log", "Knight", "IceGolemite")
        plans = (tuple(sorted(((t, play(0, 14.5 + dx, y)), (1-t, play(1, 3.5 + bx, by)))))
                 for t, dx, y, bx, by in product(
                     (1, 0), (0, -0.6, 0.6), (9.5, 10.6, 11.8, 13.3), (0, 1),
                     (7.9, 8.7, 9.6),
                 ))

    if family == "D":
        elixir, red_elixir, horizon = 3000, 5500, 280
        b_hp[slot] = rng.randint(25, 140)
        y = rng.uniform(9.7, 11.55)
        units = ((1, "Musketeer", target, y, 145),)
        # A late Barrel on the opposite side forces deliberate reserve and staging.
        opposite = 18 - lane
        b_hp[3-slot] = rng.randint(50, 110)
        delay = rng.choice((80, 120, 160))
        schedule = (("GoblinBarrel", start + delay, opposite + shift, 6.5),)
        obj = Objective("defend", (0, 1, 2), 0, 4)
        blue = ("Zap", "Log", "Knight", "Fireball", "Archer", "Cannon", "IceGolemite", "Skeletons")
        plans = (((t, play(0, target + dx, y + dy)), (later, play(1, opposite + lx, ly)))
                 for t, dx, dy, later, lx, ly in product(
                     range(2), (0, 0.75 * polarity), (0, -1.5), (delay//40, delay//40 + 1),
                     (0, 0.75), (3.8, 4.6, 5.4, 6.2),
                 ))

    if family == "E":
        start, horizon, elixir, disclose = 5450, 360, 5000, True
        b_hp[slot], r_hp[rslot] = rng.randint(20, 120), rng.randint(110, 165)
        units = ((1, "Musketeer", target, rng.uniform(9.6, 11.5), 140),)
        blue = ("Zap", "Skeletons", "IceGolemite", "Cannon", "Knight", "Fireball", "Log", "Archer")
        obj = Objective("win")
        plans = (((0, play(0, target + dx, sy)), (1, play(j, 9, 5)),
                  (t, play(fire_slot, lane, 25.5)))
                 for dx, sy, j, t, fire_slot in product(
                     (0, -0.7, 0.7), (8.8, 9.8, 10.8, 11.8), (1, 2), (2, 3), range(4),
                 ))

    if family == "F":
        elixir, horizon = 5000, 280
        b_hp[slot] = rng.randint(60, 145)
        y = rng.uniform(9.9, 12.15)
        threat_hp = rng.randint(185, 410)
        if lineage % 2 == 0:
            start = 5100
            r_hp[rslot] = rng.randint(145, 330)
            units = ((1, "Musketeer", target, y, threat_hp),
                     (0, "Valkyrie", target, 19.4 + shift, rng.randint(500, 850)),
                     (0, "Knight", target + 0.5, 21 + shift, 650))
            blue = ("Fireball", "Zap", "IceGolemite", "Cannon", "Knight", "Log", "Archer", "Skeletons")
            obj = Objective("win")
            plans = (((t, play(0, target + dx, sy)),) for t, dx, sy in product(
                range(3), (0, -0.8, 0.8), (7.5, 8.6, 9.8, 11.0, 12.0),
            ))
        else:
            r_hp[slot] = 0
            units = ((1, "Giant", target, y + 0.8, 470),
                     (1, "Musketeer", target + polarity * 0.65, y + 1.4, threat_hp))
            blue = ("Fireball", "Zap", "IceGolemite", "Cannon", "Knight", "Log", "Archer", "Skeletons")
            obj = Objective("protect_lead", damage_cap=0, elixir_cap=4)
            plans = (((t, play(0, target + dx, sy)),) for t, dx, sy in product(
                range(4), (0, -0.8, 0.8, -1.45, 1.45),
                (8.5, 9.7, 10.8, 11.8, 12.6, y + 1.0, y + 2.2),
            ))

    spec = Scenario(
        id=f"{family.lower()}-tactic-{lineage:02d}",
        family_id=family, archetype_template=f"original-{family.lower()}-band-{lineage:02d}",
        seed=seed, start_tick=start, horizon_ticks=horizon, decision_ticks=ticks,
        submitted_decision_cap=(horizon + ticks - 1) // ticks,
        blue_deck=blue, red_deck=red, elixir_milli=(elixir, red_elixir),
        tower_hp=(tuple(b_hp), tuple(r_hp)), units=units, objective=obj,
        scheduled_red=schedule, opponent_policy=policy, disclose_queue=disclose,
    )
    return spec, plans


def mine_continuation(spec, engine):
    """Sample a scripted opponent pilot and rebuild its visible surviving units."""
    pilot = Referee(spec, engine, audited=False)
    # A blue no-op and an advancing Red policy expose the shape of the threat.
    # Snapshot geometry only. Every admitted reset is then independently solved.
    engine.step([], 5)
    state = engine.state()
    units = tuple(
        (e.team, pilot.cards[e.card_id].name, e.x / 18000, e.y / 18000, e.hp)
        for e in state.entities if e.hp > 0 and e.card_id in pilot.cards
    )
    return replace(spec, units=units or spec.units)


def build_lineage(key):
    family, lineage = key
    engine = RustEngine()
    for attempt in range(85):
        spec, plans = recipe(family, lineage, attempt)
        mined = lineage % 5 == 4
        if mined:
            spec = mine_continuation(spec, engine)
        row = admit(spec, plans, engine)
        if row:
            row["recipe_source"] = "pilot-mined" if mined else "parametric"
            return row
    raise RuntimeError(f"No scenario passed the three gates for {family}/{lineage}")


def generate(output: Path, jobs=1):
    keys = [(family, lineage) for family in FAMILIES for lineage in range(10)]
    rows = []
    if jobs == 1:
        results = map(build_lineage, keys)
        for row in results:
            rows.append(row)
            print(f"Verified {row['scenario']['id']}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            for row in pool.map(build_lineage, keys):
                rows.append(row)
                print(f"Verified {row['scenario']['id']}", flush=True)
    write_dataset(output, keys, rows)


def write_dataset(output: Path, keys, rows):
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"version": 1, "engines": {"royalegym": "0.1.28", "royalesim": "0.1.48"},
                "splits": {}}
    for split, indices in (("train", range(6)), ("eval", range(6, 10))):
        subset = [row for (_, lineage), row in zip(keys, rows, strict=True) if lineage in indices]
        data = "".join(json.dumps(row, sort_keys=True) + "\n" for row in subset)
        (output / f"{split}.jsonl").write_text(data)
        manifest["splits"][split] = {
            "count": len(subset), "sha256": digest(subset),
            "families": dict(Counter(row["scenario"]["family_id"] for row in subset)),
            "recipe_seeds": [row["scenario"]["seed"] for row in subset],
        }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("src/clash_royale/data"))
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    generate(args.output, args.jobs)


if __name__ == "__main__":
    main()
