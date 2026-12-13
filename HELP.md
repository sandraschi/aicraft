# AICraft Help

AICraft is the AI operations studio of the craft fleet: model inventory across local and cloud
providers, routing of a prompt to a model, prompt regression evaluations and token telemetry. It
also holds `craft-ai-core`, the shared AI client the other craft apps use.

## Get Started

### First steps

1. **Start the studio** with `start.bat` (or `cargo run -p aicraft-app`).
2. **List your models**: `aicraft-mcp models` shows what local and cloud providers offer.
3. **Route a prompt**: `aicraft-mcp route` shows which model the router would pick and why.
4. **Run the prompt evaluations**: `aicraft-mcp eval`.
5. **Read the telemetry**: tokens, latency and cost of the requests made in this session.

## Functions

- **Model inventory** across Ollama, LM Studio, OpenAI, Anthropic, DeepSeek, Meta and
  OpenRouter.
- **Router** that picks a model for a prompt, with DeepSeek off-peak pricing.
- **Prompt depot** and **evaluations** (regression runs over stored prompts).
- **Token telemetry**: requests, tokens, latency, cost.
- **Swarm view** of agents.
- **`craft-ai-core`**: the shared provider client and settings (`CraftAiConfig`) for the fleet.

## Usage (GUI, CLI & MCP)

### In the window

The studio has pages for the arena, the prompt depot, telemetry, the swarm and the router.
`--smoke` checks it without opening a window.

### CLI

```powershell
aicraft-mcp status
aicraft-mcp models
aicraft-mcp route
aicraft-mcp telemetry
aicraft-mcp eval
```

### MCP

`aicraft-mcp --mcp` serves `aicraft_route_completion`, `aicraft_get_telemetry`,
`aicraft_inventory_models` and `aicraft_eval_prompt`.

## Tips & Tricks

- Check `models` first; routing can only pick models that are installed or configured.
- Route long, cheap jobs to DeepSeek off-peak hours when cost matters.
- Keep evaluation prompts in the depot and rerun them after changing a model.
- Prefer a local model for private text.
- `aicraft-mcp --help` lists every command.

## Common Pitfalls & Safety

- **The swarm view shows fixed example agents**, not live ones (as of 2026-12-13).
- **Telemetry lives in memory** and is lost when the program ends.
- **Cloud providers receive your prompts** and charge for them; a local model does not.
- **API keys** for cloud providers are part of the shared craft AI settings; keep them private.
- **Automated CI is not set up yet.**

## Planned Extensions

From the README (as of 2026-12-13): automated CI in the fleet CI rollout. A live swarm view and
saved telemetry are open by the code.

## Other Crafts

- **`craft-ai-core`** from this repo is meant as the shared AI client of the craft fleet (its
  docs name CoderCraft, RobotCraft, DatabaseCraft, WriterCraft, AppCraft, DJCraft, TravelCraft,
  MakerCraft, SportsCraft and MoneyCraft).
- A DeepSeek key saved in CoderCraft's LLM settings is used here too.
- AICraft itself exchanges no data with other crafts (as of 2026-12-13).
