import asyncio

from mcp.server.mcpserver import MCPServer
import verifiers.v1 as vf

from clash_royale import load_environment, load_taskset
from clash_royale.harness import compact_context
from clash_royale.taskset import TacticalConfig, TacticalState


def test_toolset_scoring_and_secret_isolation(monkeypatch):
    task = list(load_taskset())[0]
    assert len(list(load_taskset())) == 24
    assert len(list(load_taskset(TacticalConfig(id="clash-royale", split="all")))) == 60
    assert load_environment().config.agent.harness.id == "clash-royale"
    (tools,) = task.toolsets(task.config)
    server = MCPServer("arena-test")
    tools.register(server)
    trace = vf.Trace(
        task=vf.TraceTask(type=type(task).__name__, data=task.data, key=task.key),
        agent=vf.AgentInfo(config=vf.AgentConfig()), state=TacticalState(),
    )
    wire = ""

    async def pull():
        return TacticalState.model_validate_json(wire)

    async def push(_before):
        nonlocal wire
        wire = tools.state.model_dump_json()

    monkeypatch.setattr(tools, "_pull_state", pull)
    monkeypatch.setattr(tools, "_push_state", push)

    async def play():
        nonlocal wire
        await task.setup(trace, runtime=None)
        wire = trace.state.model_dump_json()
        board = await server.call_tool("observe", {})
        assert not board.is_error
        assert "Blue hand" in board.content[0].text
        for secret in ("reference", "red_deck", "replay_hash", str(task.data.scenario.seed)):
            assert secret not in board.content[0].text
            assert secret not in task.data.prompt_text
        for row in task.data.reference["decisions"]:
            action = dict(row["submitted_action"])
            result = await server.call_tool(action.pop("cmd"), action)
            assert not result.is_error
        trace.state = TacticalState.model_validate_json(wire)
        assert await task.scenario_finished(trace)
        await task.finalize(trace, runtime=None)
        await task.score(trace)
        assert trace.reward == 1.0
        assert set(trace.rewards) == {"objective_passed"}
        assert trace.rewards["objective_passed"].weight == 1.0
        assert trace.metrics["replay_verified"] == 1.0
        assert "red_deck" not in trace.model_dump_json()
        assert await task.validate()

    asyncio.run(play())


def test_context_retains_four_assistant_turns_and_only_the_latest_board():
    messages = [{"role": "user", "content": "Play."}]
    for i in range(7):
        messages.extend([
            {"role": "assistant", "content": f"turn {i}"},
            {"role": "tool", "tool_call_id": str(i), "content": f"Accepted\nboard {i}"},
        ])
    window = compact_context(messages)
    assert len(window) == 9
    assert [m["content"] for m in window if m["role"] == "assistant"] == [
        f"turn {i}" for i in range(3, 7)
    ]
    assert [m["content"] for m in window if m["role"] == "tool"] == [
        "Accepted", "Accepted", "Accepted", "Accepted\nboard 6"
    ]
