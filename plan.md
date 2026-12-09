# User Requirements

I want to develop a Python module called azulAI that implements the board game Azul and trains an AI to play it through self-play.

The goal is to build a computer player that learns to select strong moves by playing many games against itself.

Game implementation
Implement the rules of the original Azul board game, including the complete game state, legal actions, state transitions, round scoring, and end-of-game scoring.

For the initial version, support exactly two players. There is no need to support three- or four-player games yet.

AI training
I want to train an AI through repeated self-play games. The AI should evaluate the current game state and select a promising legal move, gradually improving its playing strength through training.

I am particularly interested in evaluating moves in the context of an entire round, rather than treating each individual move as an isolated decision. At the end of each round, the AI should receive feedback based on the points scored during that round. The training approach should account for how earlier decisions influence subsequent moves and the resulting score.

The ultimate objective is to learn to play Azul well, not simply to maximize points in individual rounds.

Planning task
Before writing any code, analyze the project and propose an implementation plan.

Determine the appropriate software architecture, machine-learning approach, training methodology, reward design, and evaluation strategy. Consider alternative approaches where relevant and justify your recommendations.

The implementation should be modular, testable, reproducible, and suitable for generating large numbers of self-play games.

Keep the initial version manageable and prioritize a correct implementation of the game rules. Do not implement the project yet; first produce a plan that I can review.

Do not assume a particular machine-learning architecture or training algorithm in advance. I want you to independently assess the problem and recommend the most appropriate approach.


# Project Plan
## Project assessment

The workspace contains no project files, so there is no existing implementation or architecture to preserve. I could not inspect Git history because the macOS command-line tools are unavailable.

I recommend building a **correct, standalone game engine first**, followed by simple opponents and then a small self-play reinforcement-learning system. The first AI should learn from complete games, with round-level feedback, rather than optimize round scores alone.

## 1. Game engine

Implement the original **colored-wall Azul**, exactly two players, with five factory displays. Exclude the gray-wall variant and other player counts for now.

Separate the engine from the AI and expose a small interface:

- Start a seeded game; obtain the current player’s observation and legal actions.
- Apply an action and return the updated state, scoring events, and game status.
- Keep tile draws and random-number generation explicit so games can be replayed.

An action selects a source, a color, and either one pattern line or the floor. The engine must include voluntarily taking tiles directly to the floor, not just forced overflow.

The rules implementation should explicitly cover:

- Taking all tiles of one color, transferring factory leftovers to the center, and tracking the first-player marker.
- Pattern-line restrictions, incomplete lines persisting between rounds, and tile conservation across the bag, discard lid, displays, boards, and floor.
- Top-to-bottom wall placement and immediate adjacency scoring; floor penalties and the zero-score floor.
- Bag refills from the discard lid only when the bag empties.
- End-of-game row, column, and color bonuses, followed by the completed-row tiebreaker and shared victory if still tied.

**Rules assumptions to document:** The rulebook’s wording on voluntarily sending *some* tiles to the floor is ambiguous. I suggest the commonly reported designer intent: fill the chosen pattern line as far as possible, or send the entire pick to the floor. If nobody takes the starting marker because nothing reaches the center, retain the previous round’s starting player. These rare interpretations should be isolated and tested.

## 2. Architecture

Organize the proposed `azulAI` package into four independent parts:

| Component | Responsibility |
|---|---|
| `game` | State, legal actions, transitions, scoring, and seeded draws |
| `agents` | A common player interface; random, heuristic, and learned players |
| `training` | Observation encoding, self-play collection, model training, checkpoints |
| `evaluation` | Tournaments, replay, metrics, and reproducibility |

Keep the engine independent of the ML framework. The learning agent should see both public boards, displays, center, scores, marker status, and publicly derivable tile counts—but **not future random draws**.

A fixed action encoding of `6 sources × 5 colors × 6 destinations` gives 180 possible slots. A legal-action mask prevents the model from choosing invalid actions.

## 3. Recommended learning approach

Start with a **small shared actor–critic model trained using PPO**, with one policy usable from either player’s perspective. A compact multilayer network is a practical starting point for the structured state; there is no initial need for a transformer or a large model.

The policy selects among legal moves. The value head estimates the eventual result, so the model can learn that a move is useful because of its consequences later in the round *and* in later rounds. During training, alternate between current-policy self-play and opponents sampled from saved earlier checkpoints and heuristic players. Train only on actions generated by the current policy.

**Why this approach:**

- A purely greedy round-score heuristic is easy to build but can sacrifice future bonuses or help the opponent.
- PPO handles delayed outcomes and sequential credit assignment without requiring a search tree for every move.
- Monte Carlo tree search or round rollouts can explicitly look ahead, but add computation and opponent/chance modeling. Keep them as a later benchmark or optional inference enhancement, not a prerequisite for the first trainable system.

This choice is a starting hypothesis, not a guarantee of strong play. Compare it against baselines before increasing model complexity.

## 4. Reward and round feedback

Use the **official final outcome** as the objective: win `+1`, draw `0`, loss `−1`, including the official tiebreaker.

Provide round feedback without changing that objective using potential-based reward shaping:

1. Let `D` be a player’s score minus the opponent’s score, and use `D / 100` as a score potential.
2. At each round boundary, give each player the change in that potential, using scores after penalties and score clamping.
3. At game end, include final bonuses, add the win/draw/loss result, and subtract the final potential.
4. Use an undiscounted game return. The potential terms then cancel over a completed game, leaving exactly the final outcome as the total reward.

Thus round scores provide intermediate learning signals, but the agent is not rewarded overall for winning rounds while losing games. Collect separate trajectories from each player’s perspective and assign round feedback to both players even when the opponent made the last move of the round.

Compare this against **outcome-only training**: shaping can help learning, but it does not guarantee improvement. An optional auxiliary head can predict the next round’s score difference without replacing the win objective.

## 5. Testing and evaluation

**Correctness first:**

- Add hand-checked tests for legal actions, scoring examples, marker and floor behavior, refills, bonuses, ties, and the documented ambiguous cases.
- Run seeded full-game simulations checking tile conservation, legal-action masks, deterministic replay, and reward telescoping.
- Test both player perspectives and rounds ended by either player.

**Playing strength:**

- Establish random and simple heuristic opponents before training.
- Evaluate against both, plus frozen earlier checkpoints; report win/draw/loss and score difference.
- Use held-out seeds, swap player seats for each starting setup, and report paired confidence intervals and results across multiple training seeds.
- Track games per second and training cost before optimizing. Profile first; introduce batching or parallel workers only where measurements justify it.

Because players can repeatedly choose the floor, a game is not guaranteed to end under every policy. Use a documented training watchdog, treat its cutoff as a **truncation** rather than a fabricated draw, and report evaluation truncations separately.

## 6. Implementation milestones

1. **Rules engine:** implement and verify all two-player rules and replay.
2. **Baselines:** add random and heuristic agents; measure simulator throughput.
3. **Training:** add masked PPO, round feedback, checkpointing, and seeded runs.
4. **Evaluation:** compare with baselines and prior checkpoints on held-out games.
5. **Iteration:** only if results justify it, test round rollouts, richer features, or faster simulation.

References: [official Azul rulebook](https://cdn.svc.asmodee.net/production-nextmove/uploads/sites/4/2024/06/EN-Azul-Rules-Next-Move-web.pdf), [partial-placement clarification](https://www.rulespal.com/azul/faq/split-between-pattern-line-and-floor), and [potential-based reward shaping](https://people.eecs.berkeley.edu/~russell/papers/icml99-shaping.pdf).

## Implementation status

The engine, heuristic and random agents, PPO self-play trainer, browser game,
and replay tools described above now exist in this repository. The public web
deployment adds a GitHub Pages frontend, a free Render API service, and a
private Supabase table for every human and bot move. Completed replays can be
validated and exported as masked behavior-cloning examples. The earlier
milestones remain relevant for future improvements to playing strength.
