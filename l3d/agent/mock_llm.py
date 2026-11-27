"""Scripted stand-ins for the reasoner and the pointer, for CPU tests and dry runs (no GPU, no server)."""
from __future__ import annotations

import json
from typing import Callable, Dict, List, Optional, Sequence, Union

Call = Union[str, dict, Callable[[list], Union[str, dict]]]


def tool_call_text(name: str, **arguments) -> str:
    return "I will act.\n<tool_call>\n" + json.dumps({"name": name, "arguments": arguments}) + "\n</tool_call>"


class ScriptedReasoner:
    """chat_messages() returns the scripted calls in order (dict {"name","arguments"}, raw string, or a callable
    taking the messages). After the script ends it keeps calling done(). Records every messages list it saw."""

    def __init__(self, script: Sequence[Call]):
        self.script, self.i, self.seen = list(script), 0, []

    def chat_messages(self, messages, max_tokens=0, temperature=0.0, seed=0) -> str:
        self.seen.append(messages)
        item = self.script[self.i] if self.i < len(self.script) else dict(name="done", arguments=dict(reason="script over"))
        self.i += 1
        if callable(item):
            item = item(messages)
        return item if isinstance(item, str) else tool_call_text(item["name"], **item.get("arguments", {}))


class MockPointer:
    """chat(image, text, ...) -> Embodied-R1.5-style answer. `answers` maps a substring of the prompt to normalised
    [0,1000] points; the first match wins, else `default`."""

    def __init__(self, answers: Optional[Dict[str, List[List[float]]]] = None, default=((500, 500),)):
        self.answers, self.default, self.queries = answers or {}, [list(p) for p in default], []

    def chat(self, image, text, system=None, max_tokens=0, temperature=0.0, seed=0) -> str:
        self.queries.append(text)
        pts = next((p for k, p in self.answers.items() if k in text), self.default)
        return "<answer>" + json.dumps([{"point_2d": list(p)} for p in pts]) + "</answer>"
