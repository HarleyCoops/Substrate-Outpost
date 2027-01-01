"""Record visible exchanges at the provider boundary, including external tools."""

import re
import secrets
import threading
from collections import OrderedDict

import routing
from intellect4 import message_text


def observe(stream, event, **data):
    routing.append(
        {"event": "observation", "stream": stream, "data": {"event": event, **data}}
    )


class Interactions:
    """Use exact call IDs for tool continuations and optional explicit chat IDs."""

    def __init__(self):
        self.calls = OrderedDict()
        self.lock = threading.Lock()

    def begin(self, messages, header=""):
        recent = []
        for message in reversed(messages):
            if message.get("role") not in {"tool", "user"}:
                break
            recent.append(message)
        with self.lock:
            streams = {
                self.calls[m["tool_call_id"]]
                for m in recent
                if m.get("role") == "tool" and m.get("tool_call_id") in self.calls
            }
        if len(streams) == 1:
            stream = streams.pop()
        elif re.fullmatch("[0-9a-f]{32}", header):
            stream = "@api/" + header
        else:
            stream = "@api/" + secrets.token_hex(16)
        for message in reversed(recent):
            if message["role"] == "user":
                observe(stream, "message", role="user", text=message_text(message))
            elif message.get("tool_call_id"):
                observe(
                    stream,
                    "tool_returned",
                    call=message["tool_call_id"],
                    output=message_text(message),
                )
        return stream

    def finish(self, stream, parsed):
        if parsed.content:
            observe(stream, "message", role="assistant", text=parsed.content)
        for call in parsed.tool_calls:
            with self.lock:
                self.calls[call.id] = stream
                if len(self.calls) > 8192:
                    self.calls.popitem(last=False)
            observe(
                stream,
                "tool_proposed",
                call=call.id,
                tool=call.name,
                args=call.arguments,
            )


def decision(stats, stream, parsed, offset=0, previous=""):
    frames = [
        (call.id, call.span[0] - offset, call.span[1] - offset)
        for call in parsed.tool_calls
        if call.span
    ]
    kind = "call" if frames else ("rejected" if parsed.malformed_calls else "answer")
    routing.link(
        stats,
        stream,
        kind,
        frames,
        previous,
        tool=parsed.tool_calls[0].name if frames else None,
    )
