# Strategic heuristic bot

`heuristic-v2` is a second, configurable heuristic for two-player Azul. It
combines the original baseline with features for wall position, adjacency,
columns and color sets, unfinished large lines, starting-player timing,
opponent denial and game-ending decisions. A bounded beam search considers
replies late in each round. It is not a full game-tree solver.

The bot counts colors from public move and round events. It does not inspect
the shuffled bag, discard pile, seed or random-generator state. If attached to
a game without its history, it estimates unseen colors instead. The game and
paired evaluator forward observed transitions; saved web games rebuild the
tracker from their public move history.

## Play and evaluate

Start the local game and choose **heuristic-v2** from the opponent menu:

```sh
python -m azul_ai serve --bot heuristic-v2
```

Compare the built-in starting weights with the original heuristic. `--games`
is the number of tile seeds, with two seat-swapped games per seed:

```sh
python -m azul_ai evaluate --agent-a heuristic-v2 --agent-b heuristic --games 400 --seed 920000000
```

After a hosted tuning run completes, download the `azul-heuristic-v2-results-*`
artifact. Use `heuristic-v2-selected.json` from that artifact to play or compare
the selected weights:

```sh
python -m azul_ai serve --bot heuristic-v2 --heuristic-weights /path/to/heuristic-v2-selected.json
python -m azul_ai evaluate --agent-a heuristic-v2 --weights-a /path/to/heuristic-v2-selected.json --agent-b heuristic --games 400 --seed 930000000
```

For a local server, pass `--heuristic-weights` to select a tuned configuration.
The hosted service keeps the original `heuristic-v2` configuration and offers
the separately trained `trained-v2` policy from `azul_ai/rl_agent.json` as its
default opponent. The original heuristic and random opponents remain available.

## Training and evidence

The hosted workflow uses two 4.5-hour CPU stages and carries the saved tuning
state to the second runner. It tunes mainly against the original heuristic,
with earlier heuristic versions and, when available, the previous PPO policy.
It selects between the initial and tuned weights on separate seeds, then runs
final evaluations on held-out, seat-swapped seeds. The final report records
whether the 95% paired outcome interval against the original heuristic is above
zero and whether any game truncated. It also reports matches against the
initial v2 and the previous PPO policy when available.

The artifact contains the resumable tuning state, selected weights, detailed
selection and final reports, logs and an example replay. A passing result means
the selected bot exceeded the original heuristic under that evaluation; it
does not establish human or superhuman playing strength.

A short local run can be resumed with the same state and seed:

```sh
python -m azul_ai.tune_heuristic train --state outputs/state.json --best outputs/best.json --seconds 60 --seed 20261211
python -m azul_ai.tune_heuristic train --state outputs/state.json --best outputs/best.json --seconds 60 --seed 20261211
```
