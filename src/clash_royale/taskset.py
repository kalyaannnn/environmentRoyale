"""Tool-only Verifiers v1 taskset with compact model context and replay scoring."""

from dataclasses import asdict
from functools import lru_cache
from importlib.resources import files
import json
from typing import Literal

import verifiers.v1 as vf
from pydantic import Field, model_validator
from verifiers.v1.harnesses.null.harness import NullHarnessConfig

from clash_royale.engine import Referee, Scenario, verify_and_grade_replay

ENV_ID = "clash-royale"
PROMPT = (
    "Play the tactical scenario using observe(), play(slot, x, y), and wait(). "
    "Call observe for the starting board and objective. Make one decision at a time. "
    "Think and observe freely. A well-formed illegal deployment consumes one decision. "
    "Continue until the scenario ends. Coordinates are Blue-frame tiles."
)


def data_root():
    return files("clash_royale").joinpath("data")


@lru_cache(maxsize=1)
def dataset() -> dict[str, dict]:
    root = data_root()
    return {
        split: {
            row["scenario"]["id"]: row
            for line in root.joinpath(f"{split}.jsonl").read_text().splitlines()
            if line and (row := json.loads(line))
        }
        for split in ("eval", "train")
    }


class TacticalTaskData(vf.TaskData):
    scenario_id: str
    family_id: str
    split: Literal["train", "eval"]

    @property
    def scenario(self) -> Scenario:
        return Scenario.from_dict(dataset()[self.split][self.scenario_id]["scenario"])

    @property
    def reference(self) -> dict:
        return dataset()[self.split][self.scenario_id]["reference"]


class TacticalState(vf.State):
    scenario: dict = Field(default_factory=dict)
    audit: dict = Field(default_factory=dict)
    finished: bool = False


class TacticalTools(vf.Toolset[vf.ToolsetConfig, TacticalState]):
    TOOL_PREFIX = "arena"

    def _referee(self) -> Referee:
        ref = Referee(Scenario.from_dict(self.state.scenario))
        for entry in self.state.audit.get("decisions", []):
            ref.submit(entry["submitted_action"])
        return ref

    @vf.tool
    def observe(self) -> str:
        """Read the public board and constraints without advancing the clock."""
        return self._referee().observe()

    @vf.tool
    def play(self, slot: int, x: float, y: float) -> str:
        """Play the current card in hand slot 0–3 at Blue-frame coordinates."""
        return self._submit({"cmd": "play", "slot": slot, "x": x, "y": y})

    @vf.tool
    def wait(self) -> str:
        """Advance one decision interval."""
        return self._submit({"cmd": "wait"})

    def _submit(self, action: dict) -> str:
        ref = self._referee()
        try:
            entry = ref.submit(action)
        except (ValueError, OverflowError) as exc:
            return f"Not submitted: {exc}. No time elapsed."
        self.state.audit = ref.audit()
        self.state.finished = ref.finished
        status = "Accepted" if entry["accepted"] else f"Rejected: {entry['rejection_reason']}"
        return f"{status}\n{ref.observe()}"


class TacticalTask(vf.Task[TacticalTaskData, TacticalState, vf.TaskConfig]):
    NEEDS_CONTAINER = False

    @classmethod
    def toolsets(cls, config: vf.TaskConfig) -> list[vf.Toolset]:
        return [TacticalTools(vf.ToolsetConfig())]

    async def setup(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        spec = self.data.scenario
        trace.state.scenario = asdict(spec)
        trace.state.audit = Referee(spec).audit()

    @vf.stop
    async def scenario_finished(self, trace: vf.Trace) -> bool:
        return trace.state.finished

    async def finalize(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        trace.info["audit"] = trace.state.audit

    def _grade(self, trace: vf.Trace):
        return verify_and_grade_replay(self.data.scenario, trace.info.get("audit", {}))

    @vf.reward(weight=1.0)
    async def objective_passed(self, trace: vf.Trace) -> float:
        return self._grade(trace).reward

    @vf.metric
    async def legal_action_rate(self, trace: vf.Trace) -> float:
        rows = trace.info.get("audit", {}).get("decisions", [])
        return sum(row["accepted"] for row in rows) / len(rows) if rows else 0.0

    @vf.metric
    async def decisions_used(self, trace: vf.Trace) -> float:
        return float(len(trace.info.get("audit", {}).get("decisions", [])))

    @vf.metric
    async def elixir_spent(self, trace: vf.Trace) -> float:
        outcome = self._grade(trace).outcome
        return float(outcome.elixir_spent) if outcome else 0.0

    @vf.metric
    async def additional_tower_damage(self, trace: vf.Trace) -> float:
        outcome = self._grade(trace).outcome
        return float(outcome.tower_damage) if outcome else 0.0

    @vf.metric
    async def replay_verified(self, trace: vf.Trace) -> float:
        return float(self._grade(trace).integrity)

    async def validate(self, runtime: vf.Runtime | None = None) -> bool:
        spec = self.data.scenario
        gold = verify_and_grade_replay(spec, self.data.reference)
        control = Referee(spec)
        while not control.finished:
            control.submit({"cmd": "wait"})
        wait = verify_and_grade_replay(spec, control.audit())
        return gold.reward == 1.0 and wait.integrity and wait.reward == 0.0


class TacticalConfig(vf.TasksetConfig):
    split: Literal["train", "eval", "all"] = "eval"


class ClashRoyaleTaskset(vf.Taskset[TacticalTask, TacticalConfig]):
    def load(self) -> list[TacticalTask]:
        splits = ("eval", "train") if self.config.split == "all" else (self.config.split,)
        tasks = []
        for split in splits:
            for scenario_id, row in dataset()[split].items():
                data = TacticalTaskData(id=scenario_id, scenario_id=scenario_id,
                                        family_id=row["scenario"]["family_id"], split=split, prompt=PROMPT)
                tasks.append(TacticalTask(data, self.config.task))
        return tasks


class ClashRoyaleEnvConfig(vf.SingleAgentEnvConfig):
    agent: vf.AgentConfig = vf.AgentConfig(harness=NullHarnessConfig(id=ENV_ID))

    @model_validator(mode="after")
    def tool_only(self):
        if self.agent.harness is None or self.agent.harness.id != ENV_ID:
            raise ValueError("Use the tool-only clash-royale harness to isolate evaluator fixtures")
        return self


class ClashRoyaleEnvironment(vf.Env[ClashRoyaleEnvConfig]):
    async def run(self, task: TacticalTask, agents: vf.Agents) -> None:
        await agents.agent.run(task)


def load_taskset(config: TacticalConfig | None = None) -> ClashRoyaleTaskset:
    return ClashRoyaleTaskset(config or TacticalConfig(id=ENV_ID))


def load_environment(config: ClashRoyaleEnvConfig | None = None) -> ClashRoyaleEnvironment:
    return ClashRoyaleEnvironment(config or ClashRoyaleEnvConfig(taskset=TacticalConfig(id=ENV_ID)))


if __name__ == "__main__":
    TacticalTools.run()
