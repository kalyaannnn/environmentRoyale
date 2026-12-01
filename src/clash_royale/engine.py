"""Deterministic tactical referee built on public RoyaleGym APIs."""

from dataclasses import asdict, dataclass
from hashlib import sha256
from itertools import chain
import json
import math
from typing import Any

from royalegym import MatchSetup, RustEngine, deck_ids
from royalegym.protocol import DeployCommand, DeployResult, DeployStatus, ShuffleMode, SpawnSpec

from clash_royale.objectives import Objective, Outcome, objective_passed

SUBTILES = 18_000
TICKS_PER_SECOND = 20
WIDTH, HEIGHT = 18, 32


def digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(text.encode()).hexdigest()


def engine_point(x: float, y: float) -> tuple[int, int]:
    return round(x * SUBTILES), round(y * SUBTILES)


@dataclass(frozen=True)
class Scenario:
    id: str
    family_id: str
    archetype_template: str
    seed: int
    start_tick: int
    horizon_ticks: int
    decision_ticks: int
    submitted_decision_cap: int
    blue_deck: tuple[str, ...]
    red_deck: tuple[str, ...]
    elixir_milli: tuple[int, int]
    tower_hp: tuple[tuple[int, ...], tuple[int, ...]]
    units: tuple[tuple[int, str, float, float, int], ...]
    objective: Objective
    scheduled_red: tuple[tuple[str, int, float, float], ...] = ()
    disclose_queue: bool = False
    opponent_policy: str = "scripted"

    def __post_init__(self):
        if (
            self.decision_ticks not in (10, 20, 40)
            or self.horizon_ticks <= 0
            or self.submitted_decision_cap <= 0
        ):
            raise ValueError("Invalid horizon or decision cadence")
        if self.opponent_policy not in {"scripted", "public"}:
            raise ValueError("Unknown opponent policy")
        triggers = [play[1] for play in self.scheduled_red]
        if triggers != sorted(set(triggers)) or any(
            not self.start_tick <= tick < self.start_tick + self.horizon_ticks
            for tick in triggers
        ):
            raise ValueError("Scheduled plays need unique, sorted, in-window absolute ticks")

    @classmethod
    def from_dict(cls, data: dict) -> "Scenario":
        objective = dict(data["objective"])
        objective["protected"] = tuple(objective["protected"])
        fields = dict(data, objective=Objective(**objective))
        for key in ("blue_deck", "red_deck", "elixir_milli"):
            fields[key] = tuple(fields[key])
        for key in ("tower_hp", "units", "scheduled_red"):
            fields[key] = tuple(tuple(row) for row in fields.get(key, ()))
        return cls(**fields)


@dataclass(frozen=True)
class ReplayGrade:
    reward: float
    integrity: bool
    outcome: Outcome | None


class Referee:
    def __init__(self, spec: Scenario, engine: RustEngine | None = None, *, audited: bool = True):
        self.spec = spec
        self.audited = audited
        self.engine = engine if engine is not None else RustEngine()
        if (self.engine.arena().tiles_x, self.engine.arena().tiles_y,
                self.engine.arena().subtile) != (WIDTH, HEIGHT, SUBTILES):
            raise RuntimeError("Unexpected RoyaleSim arena")
        self.cards = {card.card_id: card for card in self.engine.cards()}
        names = {card.name: card.card_id for card in self.cards.values()}
        self.engine.reset(spec.seed, MatchSetup(
            decks=[deck_ids(list(deck), list(self.cards.values()))
                   for deck in (spec.blue_deck, spec.red_deck)],
            shuffle=ShuffleMode.NONE,
            start_tick=spec.start_tick,
            elixir_milli=list(spec.elixir_milli),
            tower_hp=[list(seat) for seat in spec.tower_hp],
            spawns=[SpawnSpec(team, names[card], *engine_point(x, y), hp)
                    for team, card, x, y, hp in spec.units],
        ))
        self._state = self.engine.state()
        self.initial_state_hash = self.state_hash() if audited else ""
        self.end_tick = spec.start_tick + spec.horizon_ticks
        self.entries: list[dict] = []
        self.red_plays: list[dict] = []
        self.spent = 0
        self.right_spent = 0
        self.accepted_cards: list[str] = []
        self.cursor = 0

    def state_hash(self) -> str:
        return sha256(self.engine.save_state()).hexdigest()

    @property
    def state(self):
        return self._state

    def winner(self, state) -> int | None:
        if state.game_over and state.winner in (0, 1):
            return state.winner
        if state.tick >= state.regular_ticks + state.overtime_ticks:
            blue, red = state.players
            totals = (sum(blue.tower_hp), sum(red.tower_hp))
            return self.spec.seed % 2 if totals[0] == totals[1] else int(totals[1] > totals[0])
        return None

    def terminal(self, state) -> bool:
        return state.game_over or state.tick >= min(
            self.end_tick, state.regular_ticks + state.overtime_ticks
        )

    @property
    def finished(self) -> bool:
        return self.terminal(self.state)

    def _card(self, team: int, slot: int):
        player = self.state.players[team]
        return self.cards.get(player.hand[slot]) if slot < len(player.hand) else None

    def _red_command(self, tick: int, use_policy: bool) -> DeployCommand | None:
        schedule = self.spec.scheduled_red
        if self.cursor < len(schedule) and schedule[self.cursor][1] == tick:
            card, _, x, y = schedule[self.cursor]
            self.cursor += 1
            for slot, card_id in enumerate(self.state.players[1].hand):
                if card_id in self.cards and self.cards[card_id].name == card:
                    command = DeployCommand(1, slot, *engine_point(x, y))
                    if self.engine.check_deploy(command) == DeployStatus.OK:
                        return command
                    break
            raise RuntimeError(f"Scripted Red play {card} is illegal at tick {tick}")
        if use_policy and self.spec.opponent_policy == "public" and self.cursor == len(schedule):
            # React to visible Blue units. Own hand legality comes from the engine.
            threats = [e for e in self.state.entities if e.team == 0 and e.card_id in self.cards]
            if threats:
                target = max(threats, key=lambda e: e.y)
                for slot in range(4):
                    command = DeployCommand(1, slot, target.x, 23 * SUBTILES)
                    if self.engine.check_deploy(command) == DeployStatus.OK:
                        return command
        return None

    def _advance(
        self, command: DeployCommand | None, target: int, use_policy: bool
    ) -> DeployResult | None:
        first = True
        applied = None
        while not self.finished and (tick := self.state.tick) < target:
            red = self._red_command(tick, use_policy and first)
            commands = [c for c in (command if first else None, red) if c is not None]
            card = self._card(1, red.hand_slot) if red is not None else None
            expiry = self.state.regular_ticks + self.state.overtime_ticks
            next_tick = min(target, expiry)
            if self.cursor < len(self.spec.scheduled_red):
                next_tick = min(next_tick, self.spec.scheduled_red[self.cursor][1])
            if self.spec.opponent_policy == "public":
                next_tick = min(next_tick, tick + self.spec.decision_ticks)
            results = self.engine.step(commands, next_tick - tick)
            self._state = self.engine.state()
            if any(result.status != DeployStatus.OK for result in results):
                raise RuntimeError("Engine rejected a prevalidated command")
            for result in results:
                if result.team == 0:
                    applied = result
                else:
                    self.red_plays.append({"tick": result.tick, "card": card.name,
                                           "x": result.x / SUBTILES, "y": result.y / SUBTILES})
            first = False
        return applied

    def _parse(self, action):
        if action == {"cmd": "wait"}:
            return None, None
        if not isinstance(action, dict) or set(action) != {"cmd", "slot", "x", "y"}:
            raise ValueError("Expected a play with slot, x and y or a wait")
        slot, x, y = action["slot"], action["x"], action["y"]
        if action["cmd"] != "play" or type(slot) is not int or not 0 <= slot < 4:
            raise ValueError("Slot must be an integer from 0 to 3")
        if any(type(v) not in (int, float) or not math.isfinite(v) for v in (x, y)):
            raise ValueError("Coordinates must be finite numbers")
        card = self._card(0, slot)
        only = self.spec.objective.only_card
        if only is not None and (card is None or card.name != only):
            raise ValueError(f"Only {only} may be played")
        return card, slot

    def submit(self, action: dict) -> dict:
        if self.finished:
            raise ValueError("Scenario already finished")
        card, slot = self._parse(action)
        tick = self.state.tick
        command, rejection = None, None
        if slot is not None:
            x, y = action["x"], action["y"]
            if not (0 <= x < WIDTH and 0 <= y < HEIGHT):
                rejection = "OUT_OF_ARENA"
            else:
                attempted = DeployCommand(0, slot, *engine_point(x, y))
                status = DeployStatus(self.engine.check_deploy(attempted))
                if status == DeployStatus.OK:
                    command = attempted
                else:
                    rejection = status.name
        if command is not None:
            costs = self.state.players[0].hand_costs
            cost = costs[slot] if slot < len(costs) else card.elixir
            self.spent += cost
            self.right_spent += cost if action["x"] > 10.5 else 0
            self.accepted_cards.append(card.name)
        entry = {
            "decision_index": len(self.entries),
            "input_tick": tick,
            "application_tick": None,
            "submitted_action": dict(action),
            "accepted": rejection is None,
            "rejection_reason": rejection,
            "accepted_subtile_coords": None,
            "state_hash": self.state_hash() if self.audited else "",
            "action_hash": digest(action) if self.audited else "",
        }
        applied = self._advance(command, min(tick + self.spec.decision_ticks, self.end_tick), True)
        if applied is not None:
            entry["application_tick"] = applied.tick
            entry["accepted_subtile_coords"] = [applied.x, applied.y]
        self.entries.append(entry)
        if self.spec.objective.only_card and self.accepted_cards or (
            len(self.entries) >= self.spec.submitted_decision_cap
        ):
            while not self.finished:
                next_tick = min(self.state.tick + self.spec.decision_ticks, self.end_tick)
                self._advance(None, next_tick, True)
        return entry

    def outcome(self) -> Outcome:
        state = self.state
        blue, red = state.players
        return Outcome(
            self.terminal(state), state.tick >= self.end_tick, self.winner(state),
            blue.crowns, red.crowns, tuple(blue.tower_hp),
            sum(max(0, old - new) for old, new in zip(self.spec.tower_hp[0], blue.tower_hp)),
            self.spent, self.right_spent, tuple(self.accepted_cards),
        )

    def audit(self) -> dict:
        if not self.audited:
            raise ValueError("Search simulations do not produce replay audits")
        history = {"initial_state_hash": self.initial_state_hash, "decisions": list(self.entries)}
        return dict(history, final_replay_hash=digest({
            **history, "terminal_state_hash": self.state_hash(), "red_plays": self.red_plays,
        }))

    def observe(self) -> str:
        state = self.state
        blue, red = state.players
        slots = []
        for slot, card_id in enumerate(blue.hand):
            card = self.cards.get(card_id)
            name = card.name if card else "empty"
            cost = blue.hand_costs[slot] if slot < len(blue.hand_costs) else (card.elixir if card else 0)
            slots.append(f"{slot}: {name} ({cost})")
        units = [
            f"{'Blue' if e.team == 0 else 'Red'} {self.cards[e.card_id].name} "
            f"{e.hp} HP at ({e.x / SUBTILES:.2f}, {e.y / SUBTILES:.2f})"
            for e in state.entities if e.hp > 0 and e.card_id in self.cards
        ]
        phase = "overtime" if state.overtime else "regulation"
        phase_end = state.regular_ticks + (state.overtime_ticks if state.overtime else 0)
        lines = [
            f"Tick {state.tick}, {phase} ({max(0, phase_end - state.tick) / TICKS_PER_SECOND:g}s left), "
            "scenario time left "
            f"{max(0, self.end_tick - state.tick) / TICKS_PER_SECOND:g}s, decisions "
            f"{len(self.entries)}/{self.spec.submitted_decision_cap}.",
            f"Crowns Blue–Red {blue.crowns}–{red.crowns}. Blue elixir {blue.elixir_milli / 1000:.1f}.",
            f"Tower HP [king, own left, own right] Blue {blue.tower_hp}, Red {red.tower_hp}.",
            "Blue hand " + ", ".join(slots) + ".",
            "Visible units: " + ("; ".join(units) or "none") + ".",
            f"Spent {self.spent} total, {self.right_spent} right lane. {self.spec.objective.describe()}",
        ]
        if self.spec.disclose_queue:
            slots = [self.cards[card_id].name for card_id in blue.deck if card_id in self.cards]
            lines.append("Disclosed Blue cycle: " + ", ".join(slots or self.spec.blue_deck))
        if self.spec.scheduled_red:
            lines.append("Public Red schedule: " + "; ".join(
                f"{card} at tick {tick} ({x:g}, {y:g})"
                for card, tick, x, y in self.spec.scheduled_red
            ))
        events = sorted(chain(
            ((row["input_tick"], f"Blue {row['submitted_action']['cmd']}"
              + (f" rejected: {row['rejection_reason']}" if not row["accepted"] else ""))
             for row in self.entries[-4:]),
            ((row["tick"], f"Red {row['card']} at ({row['x']:g}, {row['y']:g})")
             for row in self.red_plays[-4:]),
        ))
        if events:
            lines.append("Last four events: " + "; ".join(f"{t} {event}" for t, event in events[-4:]))
        if self.finished:
            lines.append("SCENARIO OVER.")
        return "\n".join(lines)


def verify_and_grade_replay(spec: Scenario, action_log: dict) -> ReplayGrade:
    ref = Referee(spec)
    try:
        if action_log["initial_state_hash"] != ref.initial_state_hash:
            return ReplayGrade(0.0, False, None)
        for expected in action_log["decisions"]:
            if digest(ref.submit(expected["submitted_action"])) != digest(expected):
                return ReplayGrade(0.0, False, None)
        if ref.audit()["final_replay_hash"] != action_log["final_replay_hash"]:
            return ReplayGrade(0.0, False, None)
    except (KeyError, ValueError, TypeError, OverflowError):
        return ReplayGrade(0.0, False, None)
    outcome = ref.outcome()
    return ReplayGrade(float(bool(ref.entries) and objective_passed(spec.objective, outcome)), True, outcome)
