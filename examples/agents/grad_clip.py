"""A whole Steer agent: turn on gradient clipping when the gradient norm explodes.

Run the server with it:   STEER_AGENTS=examples/agents/grad_clip.py uvicorn steer_server.main:app --app-dir server
The training script must report grad_norm and register the knob:  clip = steer.param("grad_clip", 0.0, min=0, max=100)
"""
from steer_server.agents import Agent, on

LIMIT = 50.0  # grad norm that counts as exploding


class GradClipAgent(Agent):
    name = "grad_clip"
    fired = False  # once per run; the policy still decides whether it applies or becomes a card

    @on("metrics")
    async def check(self, msg, run):
        norm = run.latest("grad_norm", 0.0)
        if norm > LIMIT and not self.fired:
            self.fired = True
            await run.act(self.name, "set_param", f"Gradient norm hit {norm:.0f} (limit {LIMIT:.0f}).",
                          name="grad_clip", value=1.0)
