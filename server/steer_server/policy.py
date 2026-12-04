"""Policy engine: decides whether an agent's action is applied or becomes a suggestion card for a human.

autonomy  suggest: agents only suggest; every action waits for a person.
          approve: safety actions (pause, checkpoint) and probes within budget run on their own;
                   parameter changes wait for Apply.
          auto:    everything inside the bounds runs on its own; anything else becomes a suggestion.
A restart always waits for a person, whatever the autonomy.
"""
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

SAFETY_ACTIONS = {"pause", "checkpoint"}
LR_KEYS = ("lr", "initial_lr", "max_lr", "min_lr")  # learning-rate names, as the SDK treats them


class Policy(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)  # NaN bounds would be stored, then break every JSON response
    autonomy: Literal["suggest", "approve", "auto"] = "approve"
    bounds: dict[str, tuple[float | None, float | None]] = {}
    lr_may_increase: bool = False
    max_actions_per_hour: int = Field(default=4, ge=0, le=100)
    probe_budget_steps: int = Field(default=600, ge=0, le=100_000)  # extra training steps one probe may cost


def load(raw: dict | None) -> Policy:
    return Policy.model_validate(raw or {})


def check(policy: Policy, action: str, args: dict, current: dict[str, Any], actions_last_hour: int) -> str | None:
    """None if the action may run now, else why it needs a person instead."""
    if action == "restart":  # in every autonomy mode
        return "a restart can't be undone, so a person must approve it"
    if policy.autonomy == "suggest":
        return "autonomy is set to suggest"
    if action in SAFETY_ACTIONS:
        return None
    if action == "probe":  # rewinds afterwards, so it is allowed in approve mode too, within the budget
        cost = args["steps"] * len(args["variants"])
        return None if cost <= policy.probe_budget_steps else \
            f"the probe costs {cost} steps, over the budget of {policy.probe_budget_steps}"
    if policy.autonomy == "approve":
        return "autonomy is set to approve"
    if action == "set_param":
        name, value = args["name"], args["value"]
        lo, hi = policy.bounds.get(name, (None, None))
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if (lo is not None and value < lo) or (hi is not None and value > hi):
                return f"{name} {value:g} is outside the policy bounds [{lo}, {hi}]"
            old = current.get(name)
            if name in LR_KEYS and not policy.lr_may_increase and isinstance(old, (int, float)) and value > old:
                return f"the policy doesn't allow raising {name}"
    if actions_last_hour >= policy.max_actions_per_hour:
        return f"the limit of {policy.max_actions_per_hour} automatic actions per hour was reached"
    return None
