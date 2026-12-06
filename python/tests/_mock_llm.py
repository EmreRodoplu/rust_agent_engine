"""Tiny local OpenAI-compatible (SSE) chat server for the binding tests.

No real LLM, no network beyond 127.0.0.1, no Redis.

``script`` is a list of responses, consumed one per request. A response is either
a list of ``delta`` dicts or ``{"delay": s, "chunk_delay": s, "burst": bool, "deltas": [...],
"metadata": {...}}`` to stall before answering / between the streamed deltas and to
add non-standard top-level fields (like a local inference server) to the last event. Every request body is
recorded in ``requests``.

Events are written one by one, so the client may receive them in one read or in several,
depending on timing. ``"burst": True`` writes the whole body with ONE send, so the client
receives it in one read (tests of a response that is already fully buffered).
"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from rust_agent_engine._rust_agent_engine import Agent, AgentMemory, LLMConfig


def tool_call(name, args, call_id="call_0", index=0):
    """One streamed delta that makes the agent call `name` with `args`."""
    arguments = args if isinstance(args, str) else json.dumps(args)
    return {"tool_calls": [{"index": index, "id": call_id, "function": {"name": name, "arguments": arguments}}]}


class MockLLM:
    def __init__(self):
        self.script = []
        self.requests = []
        mock = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("content-length", 0))
                mock.requests.append(json.loads(self.rfile.read(length)))
                response = mock.script.pop(0) if mock.script else [{"content": "done"}]
                chunk_delay = 0
                burst = False
                metadata = {}
                if isinstance(response, dict):
                    time.sleep(response.get("delay", 0))
                    chunk_delay = response.get("chunk_delay", 0)
                    burst = response.get("burst", False)
                    metadata = response.get("metadata", {})
                    response = response.get("deltas", [{"content": "done"}])
                bodies = [{"choices": [{"delta": d}]} for d in response]
                if bodies:
                    bodies[-1].update(metadata)
                events = [b"data: " + json.dumps(body).encode() + b"\n\n" for body in bodies]
                events.append(b"data: [DONE]\n\n")
                try:
                    self.send_response(200)
                    self.send_header("content-type", "text/event-stream")
                    self.send_header("content-length", str(sum(len(e) for e in events)))
                    self.end_headers()
                    if burst:
                        events = [b"".join(events)]
                    for i, event in enumerate(events):
                        if i and chunk_delay:
                            time.sleep(chunk_delay)
                        self.wfile.write(event)
                        self.wfile.flush()
                except OSError:
                    pass  # the client aborted the request (interrupted run)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1/chat/completions"

    def agent(self, name="A", memory=None):
        return Agent(name, "SYS", LLMConfig("mock-model", "k", None, self.url), memory or AgentMemory.in_memory())

    def close(self):
        self.server.shutdown()
        self.server.server_close()

    # -- helpers over the recorded requests ---------------------------------

    def tool_schemas(self, request_index=-1):
        """{tool name: parameters schema} as sent to the LLM."""
        tools = self.requests[request_index].get("tools") or []
        return {t["function"]["name"]: t["function"]["parameters"] for t in tools}

    def tool_messages(self, request_index=-1):
        return [m["content"] for m in self.requests[request_index]["messages"] if m["role"] == "tool"]

    def roles(self, request_index=-1):
        return [m["role"] for m in self.requests[request_index]["messages"]]
