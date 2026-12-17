"""Check the real request body against a local stand-in server, with no key and no cost."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from rag_crossover.costs import Usage
from rag_crossover.models import AnthropicModel
from rag_crossover.retrieval import FileTools

EVENTS = [
    {"type": "message_start", "message": {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-sonnet-5-5", "content": [],
        "stop_reason": None, "stop_sequence": None,
        "usage": {"input_tokens": 3, "cache_creation_input_tokens": 40, "cache_read_input_tokens": 500,
                  "output_tokens": 1}}},
    {"type": "content_block_start", "index": 0, "content_block": {
        "type": "tool_use", "id": "toolu_1", "name": "search", "input": {}}},
    {"type": "content_block_delta", "index": 0, "delta": {
        "type": "input_json_delta", "partial_json": '{"pattern": "retry"}'}},
    {"type": "content_block_stop", "index": 0},
    {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None},
     "usage": {"output_tokens": 20}},
    {"type": "message_stop"},
]


def test_request_and_usage(monkeypatch):
    received = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            received.append(json.loads(self.rfile.read(int(self.headers["content-length"]))))
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            for event in EVENTS:
                self.wfile.write(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode())

        def log_message(self, *arguments):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-real-key")
    try:
        reply = AnthropicModel("claude-sonnet-5-5", "medium").send(
            "system", [{"role": "user", "content": "hi"}], tools=FileTools.DEFINITIONS, allow_tools=False
        )
    finally:
        server.shutdown()
    body = received[0]
    assert body["system"][0]["cache_control"] == body["cache_control"] == {"type": "ephemeral"}
    assert body["tool_choice"] == {"type": "none"} and body["output_config"] == {"effort": "medium"}
    assert reply.usage == Usage(3, 20, 40, 500)
    assert reply.tool_calls[0].arguments == {"pattern": "retry"}
