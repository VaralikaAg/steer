# Steer

**Steer is an agent crew that lives inside your training run.** It watches the run, diagnoses problems,
and runs short experiments from the current checkpoint. It applies the winning fix and remembers what worked,
all within limits you set.

![Steer demo](demo.gif)

![Architecture](architecture.svg)

## Start here

- [Quickstart](quickstart.md): install the SDK and steer a live run in about a minute.
- [Benchmark](benchmark.md): 100 broken runs, with and without Steer.
- [Integrations](integrations.md): use Steer next to W&B, PyTorch Lightning or Hugging Face.
- [Bring your own LLM key](llm-keys.md): give each project its own model key.
- [Big models](big-models.md): probe snapshots on CPU or disk, and multi-GPU runs.
- [Restart a live run](restart.md): start over from fresh weights or a checkpoint without stopping the script.
- [MCP](mcp.md): let Claude watch and steer your runs.
- [Plugins](plugins.md): write your own agent.

Live demo: [steer-kzir.onrender.com](https://steer-kzir.onrender.com). SDK on PyPI: [steer-ml](https://pypi.org/project/steer-ml/).
Source code and the full reference: [github.com/VaralikaAg/steer](https://github.com/VaralikaAg/steer).
Steer is released under the MIT license.
