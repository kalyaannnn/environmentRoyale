# environmentRoyale

A standalone MIT-licensed reinforcement learning environment for training
tool-using models on Clash Royale tactics with Prime Intellect Verifiers v1.
The model plays Blue from a prepared board and earns a binary reward based on
a fresh referee replay. RoyaleSim simulates battles through RoyaleGym.
The package includes 36 training scenarios and 24 held-out scenarios for
measuring progress. It installs with Python 3.12 or later.

> **Early preview.** This project is a work in progress. Local tests passed,
> Verifiers validated 10 tasks per split, and a scripted endpoint completed
> one rollout per family with verified replays. Linux CI, a real-model demo,
> and an end-to-end RL training run are planned.

## Quickstart

Clone this repository and install the package with uv.

```sh
git clone https://github.com/kalyaannnn/environmentRoyale.git
cd environmentRoyale
uv sync --python 3.12 --extra dev
uv run pytest -q
uv run vf-validate clash-royale --runtime.type subprocess -n 10
uv run vf-validate clash-royale --runtime.type subprocess --taskset.split train -n 10
```

For a model run, set `OPENAI_BASE_URL` to your OpenAI-compatible endpoint's
base URL with `/v1`, and set `OPENAI_API_KEY` to its API key. Use the model
ID that the endpoint exposes. This smoke test runs one episode per family on
the training split.

```sh
uv run vf-run clash-royale --env.agent.runtime.type subprocess \
  --client.base-url "$OPENAI_BASE_URL" --client.api-key-var OPENAI_API_KEY \
  --env.taskset.split train --select.include.idx 0,6,12,18,24,30 \
  -m YOUR_MODEL -n 6 -r 1 -c 1
```

The run writes scored rollouts under `outputs/`. Check `replay_verified` for
replay integrity and `objective_passed` for whether the model solved the
scenario. An RL trainer can use the training split and its rewards to update
the model. Use the fixed `eval` split to check progress.

## Verifiers integration

The taskset picks a scenario, the harness runs its multi-turn conversation,
and the toolset calls the referee. The model reads the starting board and
objective, submits a decision, and sees the resulting board.

| Model-facing tool | Arguments | Effect |
|---|---|---|
| `arena_observe` | `{}` | Read the board, objective, and recent events without advancing time. |
| `arena_play` | `{"slot": 0, "x": 7.5, "y": 9}` | Play the card currently in hand slot 0–3 at a Blue-frame tile position. |
| `arena_wait` | `{}` | Advance one decision interval. |

Play and wait advance 0.5, 1, or 2 seconds depending on the scenario,
clipped to the deadline. An out-of-range hand slot or a card barred by a
single-card objective consumes zero ticks. An illegal deployment consumes the
interval as a wait and spends zero elixir. After the decision limit or a
successful single-spell play, the referee resolves the remaining horizon.

The tool-only harness keeps up to four recent assistant turns and condenses
older board replies in that window. The model sees Blue's hand and the public
board. The evaluator uses the hidden decks, seeds, and reference trajectories.
The package includes these fixtures for reproducible validation of both splits.

Initial, per-decision, action, and final replay hashes are SHA-256. A fresh
engine reconstructs the opponent and trajectory before grading. The sole
weighted reward is the verified binary objective with weight 1.0. Legal action
rate, decisions used, elixir spent, additional tower damage, and replay
integrity are logged separately with `@vf.metric`.

## Dataset and admission gates

Six original families cover building pulls, spell timing, asymmetric lanes,
scheduled counter reservation, overtime cycling, and counterpush or lead
protection. The generator mixes parameterized resets with continuation geometry
sampled from short engine pilots. Red follows a deterministic script in the
released scenarios. The engine also supports a public-board response policy.

The coordinate solver searches per-family grids of placements, times, and
multi-action plans. A scenario enters the dataset only if:

1. A reference plan earns 1.0 after fresh replay verification.
2. All-wait and a greedy center-drop control both earn 0.0.
3. At least half of the available ±one-tile and ±one-decision perturbations
   of a selected reference play lose. Timing changes that collide with a
   different submitted play or would precede the start are omitted.

The split is by family and archetype lineage. Each family has six train and
four eval lineages for 36 train and 24 eval scenarios. To regenerate the
dataset from this project's recipes and the pinned simulator, run the generator
from the repository root.

```sh
uv run python -m clash_royale.generate_dataset --jobs 4
```

The generator writes to `src/clash_royale/data/` by default.
`manifest.json` records the engine versions, split hashes, counts, and recipe
seeds. Reference audit logs and precision results live in the evaluator JSONL
rows. The tests recheck all three gates on every shipped scenario.

## Scope and credits

This is an unofficial Clash Royale training environment. The MIT license covers
this repository's code and original scenarios.

- RoyaleBench v9, by Ishan Vepa and contributors, informed the mid-match
  format, replay-based grading, and tactical ideas such as kiting,
  single-spell defense, and cycling to lethal. This project's generator
  creates all 60 scenario configurations and their reference trajectories.
  It uses an offline blocklist derived from v9 to exclude known upstream
  seed IDs, template names, and exact starting-unit coordinate signatures.
  [RoyaleBench v9 source](https://github.com/ishanvepa/RoyaleBench/tree/e2a1dfa6e725ac7b435e607797cfdaaca32a0029)
- RoyaleSim, credited to the RoyaleGym contributors, is the Rust battle
  simulator that powers every rollout. [RoyaleSim](https://github.com/RoyaleGym/RoyaleSim) · [MIT license](https://github.com/RoyaleGym/RoyaleSim/blob/v0.1.48/LICENSE)
- RoyaleGym provides the Python interface we use to set up, step, and replay
  battles. [RoyaleGym](https://github.com/RoyaleGym/RoyaleGym)
- Prime Intellect provides the rollout, tool, and scoring framework.
  [Verifiers](https://github.com/PrimeIntellect-ai/verifiers)
