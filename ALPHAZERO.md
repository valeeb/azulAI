# AlphaZero-style search bot

`alphazero` is a neural network plus tree search, trained purely by self-play
(no human games, no heuristic imitation). The bundled network,
`azul_ai/alphazero/alphazero-v1.azn` (2 MB), was trained from scratch in 45
minutes on a laptop (about 1 million self-play games). On 1,000 held-out,
seat-swapped games at 1,024 search steps per move:

| Opponent | Wins–draws–losses | Win rate | Mean score |
|---|---|---|---|
| heuristic-v2 | 997–0–3 | 99.7% | 59.6 vs 39.5 (+20.1) |
| heuristic | 400–0–0 | 100% | 60.4 vs 40.3 (+20.1) |

The heuristic-v2 comparison uses the documented baseline weights and search
settings; it does not compare against the separately trained `trained-v2` bot.

With the same network, playing strength grows with search: against heuristic-v2
an earlier network won 83% at 32 steps, 93% at 128 and 97–98% at 2,048. A move
at 1,024 steps takes about 2 ms on an Apple M-series laptop.

## What the bot sees

The bot only uses public information. That is the boards, factories and
center, scores, whose turn it is, and the bag's color composition. The
composition is public because anyone can count the 100 tiles; heuristic-v2's
tracker counts the same thing. It never reads the bag order, the discard
order, the seed or the random-generator state. The search stops at the end of
the current round and never simulates a refill: the network judges
end-of-round positions instead.
`tests/test_alphazero.py::test_bot_never_uses_hidden_information` scrambles the
bag order and random state and checks that features, search and chosen move
are identical.

## Play and evaluate

The bot needs the Rust extension (see `azul_fast/README.md`). No PyTorch is needed to play:

```sh
python -m pip install ./azul_fast
python -m azul_ai serve --bot alphazero                 # choose "Alphazero" in the opponent menu
python -m azul_ai evaluate --agent-a alphazero --agent-b heuristic-v2 --games 300 --seed 940000000
```

`--checkpoint-a/-b` takes other `.azn` weights. `AZUL_ALPHAZERO_SIMS` sets the
search steps per move (default 1024). For a faster, parallel evaluation with
the same seeding scheme:

```sh
python -m azul_ai.alphazero.evaluate --opponent heuristic-v2 --pairs 500 --seed 3000000000
```

## How it works

* **Network** (`azul_ai/alphazero/model.py`, inference in `azul_fast/src/net.rs`).
  A residual MLP with 3 blocks of width 256 reads 274 features: both boards,
  factories and center, bag and lid composition, round, scores and the
  first-player marker. It outputs move probabilities over the 180 action
  slots of `azul_ai.encoding`, a win/draw/loss value and the expected final
  score margin.
* **Search** (`azul_fast/src/batch.rs`). PUCT tree search as in AlphaZero,
  bounded to the current round. When a round ends inside the search, the
  position is scored (tiling, penalties) and valued by the network as an
  end-of-round position. An exact evaluation cache reuses positions reached by
  different move orders. Searches are batched across games for the
  matrix-multiply hardware.
* **Self-play training** (`azul_ai/alphazero/train.py`), each iteration:
  * plays 4,000 games with the current network, searching 512 steps on 25% of
    moves (the recorded ones) and 64 on the rest;
  * adds Dirichlet noise at the root and samples the first 12 moves in
    proportion to the search visits;
  * trains on a 700k-position replay buffer, with the search visits as the
    policy target, the final result as the value target and the final margin
    as an auxiliary target;
  * every 20 iterations, plays the current network against earlier snapshots
    and against heuristic-v2 on fresh seeds.

## Training

Training needs PyTorch and NumPy (`python -m pip install -e '.[train]' numpy`):

```sh
python -m azul_ai.alphazero.train --run runs/v1 --hours 0.75
python -m azul_ai.alphazero.train --run runs/v1 --hours 4 --resume
```

The run directory gets `latest.azn`, periodic snapshots, `log.jsonl` and
evaluation reports. Self-play runs at about 450 games per second on a 12-core
Apple M-series laptop. On Linux, network inference falls back to plain Rust
loops and is slower.

How v1 was chosen: three 45-minute variants were trained with equal wall-clock
time.

| Variant | Self-play games | Result |
|---|---|---|
| 128 search steps in training | 2.4M | lost to the 512-step variant 43.2% to 56.8% over 1,000 held-out pairs |
| **512 search steps in training (v1)** | **1.05M** | **selected** |
| Larger network (512 wide, 4 blocks) | 0.58M | clearly weaker in this budget |

Seeds used for selection and for the numbers above never overlap with training
seeds.
