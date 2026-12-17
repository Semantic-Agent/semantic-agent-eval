"""A model that is none: a small server on this machine that speaks OpenAI's chat protocol.

A test gives it a ``Brain``, a function that is shown what was sent and says what the model
answers. So the whole way is tested, from the command to the score, with the real semantic-agent,
and nothing leaves this machine.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


@dataclass(frozen=True)
class Sent:
    """What the model was sent: the whole conversation, and the tools it may call."""

    messages: list[dict[str, Any]]
    tools: list[str]

    @property
    def text(self) -> str:
        """Everything the user side said, the goal among it."""

        return "\n".join(str(m["content"]) for m in self.messages if m["role"] == "user")

    @property
    def tool_answers(self) -> list[str]:
        """What the tools have answered so far, the oldest first."""

        return [str(m["content"]) for m in self.messages if m["role"] == "tool"]


@dataclass(frozen=True)
class Says:
    """What the model answers: words, or one call to a tool."""

    words: str = ""
    call: str = ""
    arguments: dict[str, Any] | None = None


Brain = Callable[[Sent], Says]


class StandIn:
    """The server. ``with StandIn(brain) as server: ... server.address``."""

    def __init__(self, brain: Brain) -> None:
        stand_in = self
        self.asked: list[Sent] = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length))
                tools = [tool["function"]["name"] for tool in body.get("tools") or []]
                sent = Sent(body["messages"], tools)
                stand_in.asked.append(sent)
                answer = json.dumps(_as_a_reply(brain(sent))).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(answer)))
                self.end_headers()
                self.wfile.write(answer)

            def log_message(self, *_words: Any) -> None:
                """Say nothing about each request."""

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.address = f"http://127.0.0.1:{self._server.server_address[1]}/v1"

    def __enter__(self) -> StandIn:
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *_error: object) -> None:
        self._server.shutdown()
        self._server.server_close()


def _as_a_reply(says: Says) -> dict[str, Any]:
    message: dict[str, Any] = {"role": "assistant", "content": says.words or None}
    if says.call:
        function = {"name": says.call, "arguments": json.dumps(says.arguments or {})}
        message["tool_calls"] = [{"id": "call-1", "type": "function", "function": function}]
    return {
        "id": "reply",
        "object": "chat.completion",
        "created": 1,
        "model": "stand-in",
        "choices": [
            {"index": 0, "finish_reason": "tool_calls" if says.call else "stop", "message": message}
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
    }
