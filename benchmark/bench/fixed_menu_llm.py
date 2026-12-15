"""A stand-in for the Doctor's LLM with no AI in it: an OpenAI-compatible server that always answers
propose_fixes with the same menu of four fixes, whatever the run looks like:

    lr x 0.1, lr x 0.01, lr x 10, grad_clip 1.0

It never reads the curves, so any skill in choosing among them comes from Steer's Experimenter, which tries
each fix from the same snapshot and keeps the winner. It answers on port 11434, where Steer's "ollama" provider
looks, so the server runs with STEER_LLM=ollama:fixed-menu and no key.

    python fixed_menu_llm.py [port]
"""
import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LR_MIN, LR_MAX = 1e-6, 10.0


def menu(prompt: str) -> list[dict]:
    m = re.search(r"^- lr = ([0-9.eE+-]+)", prompt, re.M)
    lr = float(m.group(1)) if m else 0.01
    clip = re.search(r"^- grad_clip = ([0-9.eE+-]+)", prompt, re.M)
    fixes = []
    for mult in (0.1, 0.01, 10.0):
        v = min(LR_MAX, max(LR_MIN, lr * mult))
        if v != lr:
            fixes.append({"param": "lr", "value": v, "rationale": f"Fixed menu: lr x {mult:g}."})
    if clip is None or float(clip.group(1)) != 1.0:
        fixes.append({"param": "grad_clip", "value": 1.0, "rationale": "Fixed menu: clip gradients at 1."})
    return fixes


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        prompt = "\n".join(m.get("content") or "" for m in body.get("messages", []) if m.get("role") == "user")
        args = {"diagnosis": "Fixed menu (no AI): trying the same four fixes on every problem.", "fixes": menu(prompt)}
        reply = {"id": "fixed-menu", "object": "chat.completion", "created": 0, "model": body.get("model", "fixed-menu"),
                 "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                     "role": "assistant", "content": None, "tool_calls": [{
                         "id": "call_0", "type": "function",
                         "function": {"name": "propose_fixes", "arguments": json.dumps(args)}}]}}],
                 "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 11434), Handler).serve_forever()
