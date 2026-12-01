"""Pinned Verifiers tool-only harness with a deterministic context window."""

from inspect import getsource

from verifiers.v1.harnesses.null.harness import NullHarness
from verifiers.v1.harnesses.utils.launch import CHAT_PROGRAM_SOURCE, launch_chat_program


def compact_context(messages: list[dict]) -> list[dict]:
    """Retain the task and four complete recent turns, with the latest board."""
    turns = [i for i, message in enumerate(messages) if message["role"] == "assistant"]
    window = messages[:turns[0]] + messages[turns[-4]:] if len(turns) > 4 else list(messages)
    tools = [i for i, message in enumerate(window) if message["role"] == "tool"]
    for i in tools[:-1]:
        message = window[i]
        content = message.get("content")
        first = content.splitlines()[0] if isinstance(content, str) and content else ""
        outcome = first if first.startswith(("Accepted", "Rejected:", "Not submitted:")) else "Board superseded."
        window[i] = dict(message, content=outcome)
    return window


def _chat_program() -> str:
    # Verifiers request interceptors can rewrite only new tool messages.
    # Compact at the tool-only harness before it sends a request to Verifiers.
    marker = '\nif __name__ == "__main__":'
    before, separator, entry = CHAT_PROGRAM_SOURCE.rpartition(marker)
    if not separator:
        raise RuntimeError("Unsupported Verifiers chat program")
    patch = """
async def _complete_window(self, messages):
    completion = await chat(self.client, self.model, compact_context(messages), self.tools)
    return completion, messages

Compactor.complete = _complete_window
"""
    return before + "\n\n" + getsource(compact_context) + patch + separator + entry


class TacticalHarness(NullHarness):
    async def setup(self, runtime):
        await runtime.prepare_uv_script(_chat_program(), self.config.resolved_env)

    async def launch(self, ctx, trace, runtime, endpoint, secret, mcp_urls, data,
                     tool_interception_url=None):
        system_prompt, prompt = self.resolve_prompt(data)
        args = [f"--tool-interception-url={tool_interception_url}"] if tool_interception_url else []
        return await launch_chat_program(
            _chat_program(), self.config, ctx, trace, runtime, endpoint, secret,
            mcp_urls, system_prompt, prompt, extra_args=args,
        )


