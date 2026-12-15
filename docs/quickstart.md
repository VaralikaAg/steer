# Quickstart (60 seconds)

You need a running Steer server. Use the hosted demo at [steer-kzir.onrender.com](https://steer-kzir.onrender.com)
(set `STEER_SERVER=https://steer-kzir.onrender.com`), your team's URL, or start one locally as the
[README](https://github.com/VaralikaAg/steer#quickstart) shows (it listens on `http://localhost:8000`).

## 1. Install the SDK

```bash
pip install steer-ml
```

## 2. Get an API key

1. Open the server in a browser and sign up with an email and a password (8+ characters).
2. Create a project.
3. On the project page, create an API key. It starts with `sk_` and is shown once, so copy it.

## 3. Add Steer to your loop

Save this as `train.py`. It needs no GPU and no other packages: it runs gradient descent on `loss = w²`.

```python
import random, time
import steer

steer.init(run_name="quickstart")                 # reads STEER_API_KEY and STEER_SERVER
lr = steer.param("lr", 0.001, min=1e-5, max=0.5)  # change it live from the dashboard
w = 5.0
for step in range(3000):
    w -= lr.value * 2 * w                         # one gradient step on loss = w²
    steer.step(step, loss=w * w + random.random() * 0.01)
    time.sleep(0.02)
```

In a real PyTorch loop, pass your objects in, and `lr` is applied to the optimizer for you:
`steer.init(model=model, optimizer=opt, scheduler=sched)`.

## 4. Run it and watch it live

```bash
STEER_API_KEY=sk_... STEER_SERVER=http://localhost:8000 python train.py
```

It prints a link:

```
steer: watch this run live at http://localhost:8000/#/runs/6
```

Open it. The loss chart updates as the run trains. The loss falls slowly because `lr` is small.

## 5. Change `lr` while it runs

On the run page, set `lr` to `0.05` and apply it. The change lands at the next `steer.step()`,
and the loss drops to near zero within a few dozen steps. The **Activity** tab records who changed what, and when.

## Next

- [Integrations](integrations.md): W&B, Lightning and Hugging Face.
- [Bring your own LLM key](llm-keys.md): turn on the Doctor agent with your own model.
- [Plugins](plugins.md): write your own agent in about 20 lines.
