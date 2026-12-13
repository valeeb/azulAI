# azulAI

azul_ai is a small, reproducible implementation of the original two-player
colored-wall Azul game, with random and heuristic baselines, a masked PPO
self-play trainer, seeded evaluation tools, and a phone-friendly browser game.

## Install

The game engine and baselines use only the Python standard library:

    python -m pip install -e .

To train a policy, install the optional PyTorch dependency:

    python -m pip install -e '.[train]'

For the Jupyter training and evaluation notebooks, install both optional extras:

    python -m pip install -e '.[train,notebook]'

Python 3.8 or newer is supported. Import the engine with
from azul_ai.game import new_game, legal_actions, step.

### Optional: fast Rust engine

`azul_fast/` is an optional Rust implementation of the same engine, about 90 times
faster (4 M moves per second on one core). It is bit-exact with `azul_ai.game`:
the same seed and actions produce the same game, including every refill and
discard-lid shuffle. It is for simulation-heavy work such as search and
self-play. Nothing in `azul_ai` requires it. It needs a Rust toolchain:

    python -m pip install ./azul_fast
    python -m pytest azul_fast/tests

See azul_fast/README.md for the API.

### Optional: AlphaZero-style search bot

With `azul_fast` installed, the `alphazero` bot is available in `play`,
`evaluate` and `serve`. It is a self-play-trained network plus tree search
and wins 99.7% of seat-swapped games against the baseline heuristic-v2 policy
(not the separately trained `trained-v2` bot). See ALPHAZERO.md.

    python -m azul_ai serve --bot alphazero

## Rules and reproducibility

The engine supports two players, five factories, the standard 100 tiles, all
pattern-line and floor actions, round scoring, refills, end-game bonuses, and
the completed-row tiebreaker. Factories, center, bag, discard lid, player
boards, scores, and the explicit random-generator state are held in
GameState. The state is immutable; step(state, action) returns a new state
and structured turn/round/game events. The observation encoder omits bag order
and color composition so the policy cannot see future draws.

Two uncommon interpretations are fixed and documented in the engine:

* A pick assigned to a pattern line fills it as far as possible; excess tiles
  go to the floor. A player can instead send the whole pick to the floor.
* If no player takes the starting-player marker, the same player starts the
  next round.

The starting-player marker occupies a floor space before tiles from that
center pick are placed. Penalties use the standard spaces -1, -1, -2, -2, -2,
-3, -3; any additional tiles are discarded immediately. Score never falls
below zero.

Use the same seed and action sequence to replay a game:

    from azul_ai.game import new_game, step

    state = new_game(seed=1234)
    state = step(state, ...)

The state includes the PRNG state needed for exact continuation, including
future discard-lid shuffles. replay_actions re-applies a recorded action list
from its seed and starting player.

## CLI

Evaluate the heuristic baseline against a random player:

    azul-ai evaluate --agent-a heuristic --agent-b random --games 20 --seed 7

Train a shared policy against itself, heuristics, and saved earlier policies:

    azul-ai train --games 1000 --games-per-update 32 --seed 7 \
      --checkpoint checkpoints/azul-ppo.pt

Choose a different training objective when desired:

    azul-ai train --games 10000 --reward-objective total_score \
      --checkpoint checkpoints/azul-score-agent.pt

Continue training from that checkpoint for 1,000 additional games:

    azul-ai train --resume --games 1000 --checkpoint checkpoints/azul-ppo.pt

Each training command saves the latest policy to the checkpoint after every
PPO update. New checkpoints include the actor-critic weights, Adam optimizer
state, game and update counters, random-number-generator states, and the saved
opponent pool. `--resume` restores those values and trains for the additional
number of games passed to `--games`. Settings saved in the checkpoint are
reused unless explicitly overridden on the command line. This lets you train,
play against the saved policy using `azul-ai serve` or `azul-ai evaluate`, then
continue training the same policy with `--resume`. Older policy-only
checkpoints can still be resumed as a warm start, with a new optimizer and
random state.

Older checkpoints remain loadable, but policies trained before the end-game
color-bonus correction learned from incorrect final scores. Re-evaluate or
retrain them; replayed games can also have different final scores or winners.

Load a checkpoint in an evaluation:

    azul-ai evaluate --agent-a checkpoint --checkpoint-a checkpoints/azul-ppo.pt \
      --agent-b heuristic --games 40 --seed 21

Open the browser game table against the heuristic bot:

    azul-ai serve

Load a trained checkpoint so it can be selected as your opponent in the table:

    azul-ai serve --checkpoint checkpoints/azul-ppo.pt --bot checkpoint

The server prints its local URL, normally http://127.0.0.1:8000. In the page,
choose your seat and starting player, select a color from a factory or the
center, then tap a pattern row on your board or send the tiles to your floor.
The row controls show how many spaces are filled. The page adapts to phone
screens and shows both walls, pattern lines, floor tiles, scores, factories,
center, and the recent turn log. Public web games use server-generated seeds and never send
the bag, discard pile, seed, or random-number state to the browser. The page
uses the standard library server and bundled assets; PyTorch is needed only
when loading or training a learned checkpoint.

## Free web deployment

The public browser app is deployed from `azul_ai/web_assets/` to GitHub Pages.
The Python API runs as a free Render web service, and finished and unfinished
game records are stored in the private Supabase project configured in
`render.yaml`. The GitHub Pages workflow sends the browser to the Render API at
`https://azul-ai-api-valeeb.onrender.com`.

The hosted table offers the trained `trained-v2` policy bundled at
`azul_ai/rl_agent.json` alongside the original `heuristic-v2`, heuristic, and
random baselines. The `render.yaml` start command selects `trained-v2` as the
default when the Render Blueprint configuration is synced.

To deploy this repository:

1. In Supabase, open **SQL Editor**, run
   `supabase/migrations/20261209000000_create_azul_games.sql`, and open **Project
   Settings → API Keys** to obtain a server-only secret key.
2. In Render, create a **Blueprint** from this GitHub repository. The
   `render.yaml` file selects the free Python service and asks for
   `SUPABASE_SERVICE_ROLE_KEY`. Enter the Supabase key in Render's environment
   settings. Never commit it, put it in GitHub Pages, or share it in chat.
3. In the GitHub repository, open **Settings → Pages**, choose **GitHub Actions**
   as the source, then run the **Deploy game to GitHub Pages** workflow (or push
   to `main`). The site address is `https://valeeb.github.io/azulAI/`.

The database table has row-level security enabled and grants access only to the
Render service role. The server records a private seed, initial seats, bot and
engine versions, every human and bot action, current status, and final result.
No player name, contact detail, or browser identifier is stored. The public API
does not return seeds or database records. Games that are still in progress or
hit the action limit remain recorded but are excluded from training exports.

Render's free service can sleep while idle. Its first request after a quiet
period may take a little time to wake up. Supabase can pause a free project
after a week without activity, so open its dashboard to resume it if recording
stops.

## Export web games for training

After some games are complete, run this command from the project directory:

    azul-ai-export-games --supabase-url https://deotcienpglaadpqbgod.supabase.co

The exporter prompts for the Supabase service key with hidden input unless
`SUPABASE_SERVICE_ROLE_KEY` is already set in the environment. It verifies each
game by replaying every legal action, then writes one JSONL record per human
decision to `outputs/web-human-decisions.jsonl`. Each example contains the
421-value observation, 180-action legal mask, chosen action, final outcome,
score margin, and software versions. The current PPO trainer is self-play only;
these labeled human decisions are ready for a separate behavior-cloning
training step.

The watchdog defaults to 1,000 actions per game. Games that reach it are
reported as truncated; they are not recorded as draws. During training, their
value estimate bootstraps the unfinished trajectory without a terminal reward.
When a cutoff occurs between a player's turns, that player's bootstrap evaluates
an off-turn state even though the value network is trained on decision states;
keep the limit high enough that such cutoffs are rare.

## Jupyter notebooks

Open `notebooks/01_train_agent.ipynb` to set the game count, PPO settings,
reward objective, checkpoint path, and whether to resume an existing checkpoint.
It includes examples for round score, total final score, and the official
win/draw/loss objective, plus a small custom-reward callback example. A resumed
run adds the requested number of games to the checkpoint and restores its
optimizer and random state. Re-enter the same custom callback when resuming a
checkpoint trained with a custom objective.

Open `notebooks/02_agent_matchups.ipynb` to discover the random and heuristic
baselines plus every `.pt` checkpoint under `checkpoints/`, select two agents,
and compare them. It can run a full round-robin and reports wins, draws,
losses, score margin, confidence intervals, truncations, and games per second.
Evaluation results can be appended to `outputs/agent-matchups.json`.

## Training objective

The shared actor-critic chooses among 180 fixed action slots, with an explicit
legal-action mask. Under the default `outcome` objective it receives
round-boundary score-difference shaping and a final win/draw/loss reward.
Potential changes are included at the final-bonus boundary, so over a completed
game all shaping terms cancel and the undiscounted return equals the official
outcome (+1, 0, or -1).

The initial network is intentionally small. PPO is a baseline to measure, not a
claim that this is the strongest Azul strategy. Evaluation pairs the same tile
seed with both seat assignments and reports paired outcome and score-difference
confidence intervals, as well as truncations.

The default `outcome` reward keeps the official win/draw/loss goal and uses
round-level score-difference shaping. `round_score` rewards each player's
score change after every round, including floor penalties and terminal bonuses.
`total_score` gives no score reward until the game ends, then rewards the
player's final official score. Both score objectives divide scores by the
configurable `score_reward_scale` (default 100). Checkpoints save the objective
and scale with the policy and optimizer.

Training and evaluation summaries also report elapsed time and simulated games
per second. Training outcome and score-difference summaries average over seats
controlled by the current policy; self-play games therefore have a zero-sum
average. Use the paired `evaluate` command to compare playing strength against
an opponent.

For this small CPU model, reducing PyTorch's thread count can improve training
throughput. For example, set `OMP_NUM_THREADS=1` before launching training, or
call `training.torch.set_num_threads(1)` in the notebook before training. Compare
games per second on your machine; the best setting depends on the hardware and
workload. The notebook call changes PyTorch's thread count process-wide.

## Development

Run the standard-library test suite with:

    python -m unittest discover -s tests -v
