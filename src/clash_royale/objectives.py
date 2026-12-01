"""Outcome predicates independent of engine and transport."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Objective:
    kind: str
    protected: tuple[int, ...] = (1, 2)
    damage_cap: int | None = None
    elixir_cap: int | None = None
    right_lane_elixir_cap: int | None = None
    only_card: str | None = None

    def __post_init__(self):
        if self.kind not in {"win", "defend", "one_spell", "protect_lead"}:
            raise ValueError(f"Unknown objective: {self.kind}")
        if self.kind == "one_spell" and not self.only_card:
            raise ValueError("one_spell requires only_card")
        if any(slot not in range(3) for slot in self.protected):
            raise ValueError("Invalid protected tower slot")

    def describe(self) -> str:
        rules = {
            "win": "Win the match within the scenario window.",
            "defend": "Keep the protected towers alive through the scoring window.",
            "one_spell": f"Play {self.only_card} exactly once and preserve the protected towers.",
            "protect_lead": "End the window with strictly more crowns than Red without losing.",
        }
        parts = [rules[self.kind]]
        if self.kind in {"defend", "one_spell"}:
            parts.append(f"Protected tower slots: {', '.join(map(str, self.protected))}.")
        for cap, label in (
            (self.damage_cap, "additional Blue tower damage"),
            (self.elixir_cap, "total elixir spent"),
            (self.right_lane_elixir_cap, "elixir spent at x > 10.5"),
        ):
            if cap is not None:
                parts.append(f"Maximum {label}: {cap}.")
        return " ".join(parts)


@dataclass(frozen=True)
class Outcome:
    finished: bool
    reached_horizon: bool
    winner: int | None
    blue_crowns: int
    red_crowns: int
    blue_hp: tuple[int, ...]
    tower_damage: int
    elixir_spent: int
    right_lane_spent: int
    accepted_cards: tuple[str, ...]


def objective_passed(objective: Objective, outcome: Outcome) -> bool:
    if not outcome.finished:
        return False
    for actual, cap in (
        (outcome.tower_damage, objective.damage_cap),
        (outcome.elixir_spent, objective.elixir_cap),
        (outcome.right_lane_spent, objective.right_lane_elixir_cap),
    ):
        if cap is not None and actual > cap:
            return False
    if objective.kind == "win":
        return outcome.winner == 0
    if objective.kind == "protect_lead":
        return outcome.winner in (None, 0) and outcome.blue_crowns > outcome.red_crowns
    if not outcome.reached_horizon or any(outcome.blue_hp[i] <= 0 for i in objective.protected):
        return False
    return objective.kind == "defend" or outcome.accepted_cards == (objective.only_card,)
