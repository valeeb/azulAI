"""Masked PPO self-play with configurable round- and game-level rewards."""

from __future__ import annotations

import copy
import os
import random
import tempfile
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .agents import Agent, HeuristicAgent
from .encoding import (
    ACTION_SIZE,
    FEATURE_SIZE,
    action_to_index,
    encode_observation,
    index_to_action,
    legal_action_mask,
)
from .game import Action, GameResult, GameState, RoundResult, legal_actions, new_game, step
from .rewards import POTENTIAL_SCALE, REWARD_OBJECTIVES, rewards_for_objective


RewardFunction = Callable[
    [RoundResult, Optional[GameResult]], Tuple[float, float]
]


try:
    import torch
    from torch import nn
except ImportError:  # The engine and heuristic evaluation do not require PyTorch.
    torch = None
    nn = None


if torch is not None:

    class ActorCritic(nn.Module):
        """Small shared policy and value network."""

        def __init__(self, hidden_size: int = 128) -> None:
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Linear(FEATURE_SIZE, hidden_size),
                nn.Tanh(),
                nn.Linear(hidden_size, hidden_size),
                nn.Tanh(),
            )
            self.policy_head = nn.Linear(hidden_size, ACTION_SIZE)
            self.value_head = nn.Linear(hidden_size, 1)

        def forward(self, observations):
            latent = self.encoder(observations)
            return self.policy_head(latent), self.value_head(latent).squeeze(-1)

else:

    class ActorCritic:  # pragma: no cover - used only to provide a clear error.
        def __init__(self, hidden_size: int = 128) -> None:
            del hidden_size
            _require_torch()


def _require_torch():
    if torch is None:
        raise RuntimeError(
            "PPO training requires PyTorch. Install it with: "
            "python -m pip install -e '.[train]'"
        )
    return torch


@dataclass(frozen=True)
class PPOConfig:
    total_games: int = 1000
    games_per_update: int = 16
    max_actions_per_game: int = 1000
    seed: int = 0
    learning_rate: float = 3e-4
    update_epochs: int = 4
    minibatch_size: int = 256
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip_coefficient: float = 0.2
    entropy_coefficient: float = 0.01
    value_coefficient: float = 0.5
    max_gradient_norm: float = 0.5
    self_play_fraction: float = 0.6
    checkpoint_opponent_fraction: float = 0.2
    hidden_size: int = 128
    max_old_checkpoints: int = 8
    device: str = "cpu"
    reward_objective: str = "outcome"
    score_reward_scale: float = POTENTIAL_SCALE

    def __post_init__(self) -> None:
        if self.total_games < 1:
            raise ValueError("total_games must be positive")
        if self.games_per_update < 1:
            raise ValueError("games_per_update must be positive")
        if self.max_actions_per_game < 1:
            raise ValueError("max_actions_per_game must be positive")
        if self.update_epochs < 1 or self.minibatch_size < 1:
            raise ValueError("update_epochs and minibatch_size must be positive")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if not 0.0 <= self.gamma <= 1.0:
            raise ValueError("gamma must be between 0 and 1")
        if not 0.0 <= self.gae_lambda <= 1.0:
            raise ValueError("gae_lambda must be between 0 and 1")
        if not 0.0 < self.clip_coefficient < 1.0:
            raise ValueError("clip_coefficient must be between 0 and 1")
        if self.entropy_coefficient < 0.0 or self.value_coefficient < 0.0:
            raise ValueError("loss coefficients cannot be negative")
        if self.max_gradient_norm <= 0.0:
            raise ValueError("max_gradient_norm must be positive")
        if self.hidden_size < 1:
            raise ValueError("hidden_size must be positive")
        if not 0.0 <= self.self_play_fraction <= 1.0:
            raise ValueError("self_play_fraction must be between 0 and 1")
        if not 0.0 <= self.checkpoint_opponent_fraction <= 1.0:
            raise ValueError("checkpoint_opponent_fraction must be between 0 and 1")
        if self.self_play_fraction + self.checkpoint_opponent_fraction > 1.0:
            raise ValueError("self-play and checkpoint-opponent fractions cannot exceed 1")
        if self.max_old_checkpoints < 0:
            raise ValueError("max_old_checkpoints cannot be negative")
        if self.reward_objective not in REWARD_OBJECTIVES + ("custom",):
            raise ValueError(
                "reward_objective must be one of: {} or custom".format(
                    ", ".join(REWARD_OBJECTIVES)
                )
            )
        if self.score_reward_scale <= 0.0:
            raise ValueError("score_reward_scale must be positive")


@dataclass
class PolicyTransition:
    observation: Tuple[float, ...]
    legal_mask: Tuple[bool, ...]
    action_index: int
    old_log_probability: float
    value: float
    reward: float = 0.0
    done: bool = False


def _assign_round_feedback(
    trajectories: Tuple[List[PolicyTransition], List[PolicyTransition]],
    last_transition_index: List[Optional[int]],
    rewards: Tuple[float, float],
    terminal: bool,
) -> None:
    """Attach boundary feedback to each player's latest available decision."""
    for player_index in (0, 1):
        transition_index = last_transition_index[player_index]
        if transition_index is None and trajectories[player_index]:
            transition_index = len(trajectories[player_index]) - 1
        if transition_index is not None:
            transition = trajectories[player_index][transition_index]
            transition.reward += rewards[player_index]
            if terminal:
                transition.done = True
        last_transition_index[player_index] = None


@dataclass(frozen=True)
class TrainingSummary:
    games: int
    completed_games: int
    truncated_games: int
    updates: int
    total_games_trained: int
    total_updates: int
    elapsed_seconds: float
    games_per_second: float
    mean_final_score_difference: Optional[float]
    mean_outcome: Optional[float]
    checkpoint_path: Optional[str]


def compute_gae(
    rewards: Sequence[float],
    values: Sequence[float],
    dones: Sequence[bool],
    bootstrap_value: float,
    gamma: float = 1.0,
    gae_lambda: float = 0.95,
) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """Compute GAE and value targets for one player's decision trajectory."""
    if not (len(rewards) == len(values) == len(dones)):
        raise ValueError("rewards, values, and dones must have equal lengths")
    advantages = [0.0] * len(rewards)
    next_advantage = 0.0
    next_value = bootstrap_value
    for index in range(len(rewards) - 1, -1, -1):
        nonterminal = 0.0 if dones[index] else 1.0
        delta = rewards[index] + gamma * next_value * nonterminal - values[index]
        advantage = (
            delta
            + gamma * gae_lambda * nonterminal * next_advantage
        )
        advantages[index] = advantage
        next_advantage = advantage
        next_value = values[index]
    returns = tuple(
        advantages[index] + values[index] for index in range(len(values))
    )
    return tuple(advantages), returns


class PolicyAgent:
    """Use a trained policy as a stochastic or greedy opponent."""

    def __init__(
        self,
        model: ActorCritic,
        deterministic: bool = True,
        device: str = "cpu",
    ) -> None:
        _require_torch()
        self.model = model.to(device)
        self.model.eval()
        self.deterministic = deterministic
        self.device = device

    def select_action(
        self, state: GameState, actions: Sequence[Action]
    ) -> Action:
        torch_module = _require_torch()
        if not actions:
            raise ValueError("no legal actions are available")
        player = state.current_player
        observation = torch_module.tensor(
            encode_observation(state, player),
            dtype=torch_module.float32,
            device=self.device,
        ).unsqueeze(0)
        mask = torch_module.tensor(
            legal_action_mask(state, actions),
            dtype=torch_module.bool,
            device=self.device,
        ).unsqueeze(0)
        with torch_module.no_grad():
            logits, _ = self.model(observation)
            logits = logits.masked_fill(~mask, -1e9)
            if self.deterministic:
                action_index = int(torch_module.argmax(logits, dim=-1).item())
            else:
                action_index = int(
                    torch_module.distributions.Categorical(logits=logits)
                    .sample()
                    .item()
                )
        action = index_to_action(action_index)
        if action not in actions:
            raise AssertionError("legal-action mask selected an illegal action")
        return action


def save_checkpoint(
    model: ActorCritic,
    path: str,
    config: Optional[PPOConfig] = None,
    update: Optional[int] = None,
    optimizer=None,
    training_state: Optional[Dict[str, object]] = None,
) -> None:
    """Save policy weights and, when supplied, a resumable trainer snapshot."""
    torch_module = _require_torch()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 2,
        "feature_size": FEATURE_SIZE,
        "action_size": ACTION_SIZE,
        "hidden_size": getattr(model, "encoder")[0].out_features,
        "model_state": model.state_dict(),
        "config": asdict(config) if config is not None else None,
        "update": update,
        "optimizer_state": optimizer.state_dict() if optimizer is not None else None,
        "training_state": training_state,
    }
    handle, temporary_path = tempfile.mkstemp(
        prefix=destination.name + ".", suffix=".tmp", dir=str(destination.parent)
    )
    os.close(handle)
    try:
        torch_module.save(payload, temporary_path)
        os.replace(temporary_path, str(destination))
    finally:
        if os.path.exists(temporary_path):
            os.unlink(temporary_path)


def _load_checkpoint_payload(path: str, device: str) -> Dict[str, object]:
    torch_module = _require_torch()
    try:
        payload = torch_module.load(path, map_location=device, weights_only=False)
    except TypeError:  # PyTorch versions before the weights_only option.
        payload = torch_module.load(path, map_location=device)
    if not isinstance(payload, dict):
        raise ValueError("checkpoint must contain a mapping")
    return payload


def load_training_config(path: str, device: str = "cpu") -> PPOConfig:
    """Load the PPO settings saved in a checkpoint, if it has any."""
    payload = _load_checkpoint_payload(path, device)
    saved_config = payload.get("config")
    if not isinstance(saved_config, dict):
        return PPOConfig()
    supported_fields = set(PPOConfig.__dataclass_fields__)
    config_values = {
        key: value for key, value in saved_config.items() if key in supported_fields
    }
    return PPOConfig(**config_values)


def load_policy_checkpoint(
    path: str, device: str = "cpu"
) -> Tuple[ActorCritic, Dict[str, object]]:
    """Load a policy checkpoint and reject incompatible encodings."""
    payload = _load_checkpoint_payload(path, device)
    if payload.get("feature_size") != FEATURE_SIZE:
        raise ValueError("checkpoint observation encoding does not match this version")
    if payload.get("action_size") != ACTION_SIZE:
        raise ValueError("checkpoint action encoding does not match this version")
    model = ActorCritic(hidden_size=int(payload.get("hidden_size", 128)))
    model.load_state_dict(payload["model_state"])
    model.to(device)
    model.eval()
    return model, payload


def _value_of(model: ActorCritic, observation: Sequence[float], device: str) -> float:
    torch_module = _require_torch()
    tensor = torch_module.tensor(
        observation, dtype=torch_module.float32, device=device
    ).unsqueeze(0)
    with torch_module.no_grad():
        _, value = model(tensor)
    return float(value.item())


def _sample_current_policy(
    model: ActorCritic,
    observation: Sequence[float],
    legal_mask: Sequence[bool],
    actions: Sequence[Action],
    device: str,
) -> Tuple[Action, float, float]:
    torch_module = _require_torch()
    observation = torch_module.tensor(
        observation,
        dtype=torch_module.float32,
        device=device,
    ).unsqueeze(0)
    mask = torch_module.tensor(legal_mask, dtype=torch_module.bool, device=device)
    with torch_module.no_grad():
        logits, value = model(observation)
        masked_logits = logits.squeeze(0).masked_fill(~mask, -1e9)
        distribution = torch_module.distributions.Categorical(logits=masked_logits)
        action_index_tensor = distribution.sample()
        action_index = int(action_index_tensor.item())
        log_probability = float(distribution.log_prob(action_index_tensor).item())
    action = index_to_action(action_index)
    if action not in actions:
        raise AssertionError("policy selected an illegal action")
    return action, log_probability, float(value.squeeze(0).item())


def _collect_game(
    model: ActorCritic,
    game_seed: int,
    train_players: Tuple[bool, bool],
    opponent_agents: Dict[int, Agent],
    max_actions: int,
    device: str,
    reward_objective: str,
    score_reward_scale: float,
    reward_function: Optional[RewardFunction],
) -> Tuple[
    Tuple[List[PolicyTransition], List[PolicyTransition]],
    Tuple[float, float],
    bool,
    int,
    Optional[float],
    Optional[float],
]:
    state = new_game(seed=game_seed)
    trajectories: Tuple[List[PolicyTransition], List[PolicyTransition]] = ([], [])
    last_transition_index: List[Optional[int]] = [None, None]
    actions_taken = 0

    while not state.game_over and actions_taken < max_actions:
        available = legal_actions(state)
        if not available:
            raise RuntimeError("nonterminal state has no legal actions")
        player = state.current_player
        if train_players[player]:
            observation = encode_observation(state, player)
            mask = legal_action_mask(state, available)
            action, log_probability, value = _sample_current_policy(
                model, observation, mask, available, device
            )
            trajectory = trajectories[player]
            trajectory.append(
                PolicyTransition(
                    observation=observation,
                    legal_mask=mask,
                    action_index=action_to_index(action),
                    old_log_probability=log_probability,
                    value=value,
                )
            )
            last_transition_index[player] = len(trajectory) - 1
        else:
            action = opponent_agents[player].select_action(state, available)

        result = step(state, action)
        state = result.state
        actions_taken += 1
        if result.round_result is not None:
            if reward_function is None:
                rewards = rewards_for_objective(
                    result.round_result,
                    result.game_result,
                    objective=reward_objective,
                    score_scale=score_reward_scale,
                )
            else:
                rewards = reward_function(result.round_result, result.game_result)
            if len(rewards) != 2:
                raise ValueError("reward function must return one value per player")
            rewards = (float(rewards[0]), float(rewards[1]))
            _assign_round_feedback(
                trajectories,
                last_transition_index,
                rewards,
                terminal=result.game_result is not None,
            )

    truncated = not state.game_over
    bootstraps = [0.0, 0.0]
    if truncated:
        for player_index in (0, 1):
            trajectory = trajectories[player_index]
            if trajectory and not trajectory[-1].done:
                bootstraps[player_index] = _value_of(
                    model,
                    encode_observation(state, player_index),
                    device,
                )
    score_difference = None
    outcome = None
    if state.game_over:
        controlled_seats = [
            player_index
            for player_index, is_controlled in enumerate(train_players)
            if is_controlled
        ]
        if controlled_seats:
            score_difference = sum(
                state.scores[player_index] - state.scores[1 - player_index]
                for player_index in controlled_seats
            ) / float(len(controlled_seats))
            outcome = sum(
                state.result.outcome(player_index)
                for player_index in controlled_seats
            ) / float(len(controlled_seats))
    return (
        trajectories,
        (bootstraps[0], bootstraps[1]),
        truncated,
        actions_taken,
        score_difference,
        outcome,
    )


def _snapshot_model(model: ActorCritic, hidden_size: int, state_dict=None) -> ActorCritic:
    clone = ActorCritic(hidden_size=hidden_size)
    clone.load_state_dict(
        copy.deepcopy(state_dict if state_dict is not None else model.state_dict())
    )
    clone.eval()
    return clone


def _prepare_batch(
    episode_trajectories: Sequence[
        Tuple[Tuple[List[PolicyTransition], List[PolicyTransition]], Tuple[float, float]]
    ],
    config: PPOConfig,
):
    observations = []
    masks = []
    action_indices = []
    old_log_probabilities = []
    advantages = []
    returns = []

    for trajectories, bootstraps in episode_trajectories:
        for player in (0, 1):
            trajectory = trajectories[player]
            if not trajectory:
                continue
            player_advantages, player_returns = compute_gae(
                rewards=[transition.reward for transition in trajectory],
                values=[transition.value for transition in trajectory],
                dones=[transition.done for transition in trajectory],
                bootstrap_value=bootstraps[player],
                gamma=config.gamma,
                gae_lambda=config.gae_lambda,
            )
            for index, transition in enumerate(trajectory):
                observations.append(transition.observation)
                masks.append(transition.legal_mask)
                action_indices.append(transition.action_index)
                old_log_probabilities.append(transition.old_log_probability)
                advantages.append(player_advantages[index])
                returns.append(player_returns[index])

    return (
        observations,
        masks,
        action_indices,
        old_log_probabilities,
        advantages,
        returns,
    )


def _ppo_update(model: ActorCritic, optimizer, batch, config: PPOConfig) -> Dict[str, float]:
    torch_module = _require_torch()
    (
        observations,
        masks,
        action_indices,
        old_log_probabilities,
        advantages,
        returns,
    ) = batch
    if not observations:
        return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "steps": 0.0}

    device = config.device
    observation_tensor = torch_module.tensor(
        observations, dtype=torch_module.float32, device=device
    )
    mask_tensor = torch_module.tensor(masks, dtype=torch_module.bool, device=device)
    action_tensor = torch_module.tensor(
        action_indices, dtype=torch_module.int64, device=device
    )
    old_log_tensor = torch_module.tensor(
        old_log_probabilities, dtype=torch_module.float32, device=device
    )
    advantage_tensor = torch_module.tensor(
        advantages, dtype=torch_module.float32, device=device
    )
    return_tensor = torch_module.tensor(
        returns, dtype=torch_module.float32, device=device
    )
    if len(advantage_tensor) > 1:
        advantage_tensor = (
            advantage_tensor - advantage_tensor.mean()
        ) / (advantage_tensor.std(unbiased=False) + 1e-8)

    count = len(observation_tensor)
    policy_losses = []
    value_losses = []
    entropies = []
    for _ in range(config.update_epochs):
        indices = torch_module.randperm(count, device=device)
        for start in range(0, count, config.minibatch_size):
            minibatch = indices[start : start + config.minibatch_size]
            logits, values = model(observation_tensor[minibatch])
            logits = logits.masked_fill(~mask_tensor[minibatch], -1e9)
            distribution = torch_module.distributions.Categorical(logits=logits)
            new_log_probabilities = distribution.log_prob(action_tensor[minibatch])
            ratio = torch_module.exp(
                new_log_probabilities - old_log_tensor[minibatch]
            )
            unclipped = ratio * advantage_tensor[minibatch]
            clipped = torch_module.clamp(
                ratio,
                1.0 - config.clip_coefficient,
                1.0 + config.clip_coefficient,
            ) * advantage_tensor[minibatch]
            policy_loss = -torch_module.minimum(unclipped, clipped).mean()
            value_loss = 0.5 * (
                values - return_tensor[minibatch]
            ).pow(2).mean()
            entropy = distribution.entropy().mean()
            loss = (
                policy_loss
                + config.value_coefficient * value_loss
                - config.entropy_coefficient * entropy
            )

            optimizer.zero_grad()
            loss.backward()
            torch_module.nn.utils.clip_grad_norm_(
                model.parameters(), config.max_gradient_norm
            )
            optimizer.step()
            policy_losses.append(float(policy_loss.detach().item()))
            value_losses.append(float(value_loss.detach().item()))
            entropies.append(float(entropy.detach().item()))

    return {
        "policy_loss": sum(policy_losses) / len(policy_losses),
        "value_loss": sum(value_losses) / len(value_losses),
        "entropy": sum(entropies) / len(entropies),
        "steps": float(count),
    }


def train_self_play(
    config: PPOConfig = PPOConfig(),
    checkpoint_path: Optional[str] = None,
    progress_callback: Optional[Callable[[Dict[str, object]], None]] = None,
    resume_from: Optional[str] = None,
    reward_function: Optional[RewardFunction] = None,
) -> TrainingSummary:
    """Collect seeded games and update a shared policy with clipped PPO.

    When ``resume_from`` is supplied, continue from its policy, optimizer,
    counters and random-number-generator state when those are present. Older
    policy-only checkpoints are accepted as warm starts with a fresh optimizer.
    ``config.total_games`` is the number of additional games for this call.
    A custom ``reward_function`` is saved as ``reward_objective='custom'`` in
    the checkpoint config. Pass the same function again when resuming.
    """
    if config.reward_objective == "custom" and reward_function is None:
        raise ValueError(
            "reward_objective='custom' requires a reward_function callback"
        )
    if config.reward_objective != "custom" and reward_function is not None:
        raise ValueError(
            "set reward_objective='custom' when passing reward_function"
        )
    torch_module = _require_torch()
    checkpoint_payload = None
    training_state = None
    if resume_from:
        model, checkpoint_payload = load_policy_checkpoint(
            resume_from, device=config.device
        )
        checkpoint_hidden_size = int(checkpoint_payload.get("hidden_size", 128))
        if checkpoint_hidden_size != config.hidden_size:
            config = replace(config, hidden_size=checkpoint_hidden_size)
        saved_training_state = checkpoint_payload.get("training_state")
        if isinstance(saved_training_state, dict):
            training_state = saved_training_state
    else:
        model = None

    random.seed(config.seed)
    rng = random.Random(config.seed)
    torch_module.manual_seed(config.seed)
    if config.device.startswith("cuda") and torch_module.cuda.is_available():
        torch_module.cuda.manual_seed_all(config.seed)

    if model is None:
        model = ActorCritic(hidden_size=config.hidden_size).to(config.device)
    else:
        model = model.to(config.device)
    model.train()
    optimizer = torch_module.optim.Adam(model.parameters(), lr=config.learning_rate)
    if checkpoint_payload is not None:
        optimizer_state = checkpoint_payload.get("optimizer_state")
        if isinstance(optimizer_state, dict):
            optimizer.load_state_dict(optimizer_state)
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = config.learning_rate

    games_seen = 0
    total_updates = (
        int(checkpoint_payload.get("update") or 0)
        if checkpoint_payload is not None
        else 0
    )
    total_completed = 0
    total_truncated = 0
    old_checkpoints: List[Dict[str, object]] = []
    if training_state is not None:
        games_seen = int(training_state.get("games_seen", 0))
        total_updates = int(training_state.get("updates", total_updates))
        total_completed = int(training_state.get("games_completed", 0))
        total_truncated = int(training_state.get("games_truncated", 0))
        saved_snapshots = training_state.get("old_checkpoints", [])
        if isinstance(saved_snapshots, list):
            for snapshot in saved_snapshots:
                if isinstance(snapshot, dict):
                    old_checkpoints.append(
                        {
                            key: value.detach().cpu().clone()
                            for key, value in snapshot.items()
                            if hasattr(value, "detach")
                        }
                    )
        if config.max_old_checkpoints > 0:
            old_checkpoints = old_checkpoints[-config.max_old_checkpoints :]
        else:
            old_checkpoints = []
        if "python_random_state" in training_state:
            random.setstate(training_state["python_random_state"])
        if "game_rng_state" in training_state:
            rng.setstate(training_state["game_rng_state"])
        saved_torch_state = training_state.get("torch_rng_state")
        if saved_torch_state is not None:
            torch_module.set_rng_state(saved_torch_state.cpu())
        saved_cuda_states = training_state.get("cuda_rng_state_all")
        if (
            isinstance(saved_cuda_states, list)
            and torch_module.cuda.is_available()
            and len(saved_cuda_states) == torch_module.cuda.device_count()
        ):
            torch_module.cuda.set_rng_state_all(
                [state.cpu() for state in saved_cuda_states]
            )
    elif resume_from:
        # A policy-only checkpoint can still be improved, but has no optimizer
        # or sampling state to continue exactly.
        old_checkpoints = []

    training_started_at = time.perf_counter()
    games_finished = games_truncated = updates = games_run = 0
    final_score_differences = []
    final_outcomes = []

    while games_run < config.total_games:
        batch_games = min(config.games_per_update, config.total_games - games_run)
        episode_trajectories = []
        batch_completed = batch_truncated = 0
        batch_score_differences = []
        batch_outcomes = []

        for _ in range(batch_games):
            game_number = games_seen
            if rng.random() < config.self_play_fraction:
                train_players = (True, True)
                opponents = {}
            else:
                train_seat = rng.randrange(2)
                other_seat = 1 - train_seat
                train_players = (
                    train_seat == 0,
                    train_seat == 1,
                )
                non_self_play_mass = max(1e-8, 1.0 - config.self_play_fraction)
                checkpoint_chance = min(
                    1.0,
                    config.checkpoint_opponent_fraction / non_self_play_mass,
                )
                use_checkpoint = bool(old_checkpoints) and rng.random() < checkpoint_chance
                if use_checkpoint:
                    snapshot = rng.choice(old_checkpoints)
                    opponent_model = _snapshot_model(
                        model,
                        config.hidden_size,
                        state_dict=snapshot,
                    ).to(config.device)
                    opponents = {
                        other_seat: PolicyAgent(
                            opponent_model,
                            deterministic=False,
                            device=config.device,
                        )
                    }
                else:
                    opponents = {
                        other_seat: HeuristicAgent(seed=rng.randrange(2 ** 32))
                    }

            (
                trajectories,
                bootstraps,
                truncated,
                _,
                score_difference,
                outcome,
            ) = _collect_game(
                model=model,
                game_seed=config.seed + game_number,
                train_players=train_players,
                opponent_agents=opponents,
                max_actions=config.max_actions_per_game,
                device=config.device,
                reward_objective=config.reward_objective,
                score_reward_scale=config.score_reward_scale,
                reward_function=reward_function,
            )
            episode_trajectories.append((trajectories, bootstraps))
            if truncated:
                batch_truncated += 1
                games_truncated += 1
            else:
                batch_completed += 1
                games_finished += 1
                if score_difference is not None:
                    batch_score_differences.append(score_difference)
                    final_score_differences.append(score_difference)
                if outcome is not None:
                    batch_outcomes.append(outcome)
                    final_outcomes.append(outcome)
            games_run += 1
            games_seen += 1

        batch = _prepare_batch(episode_trajectories, config)
        update_stats = _ppo_update(model, optimizer, batch, config)
        updates += 1
        total_updates += 1
        if config.max_old_checkpoints > 0:
            state_snapshot = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            old_checkpoints.append(state_snapshot)
            old_checkpoints = old_checkpoints[-config.max_old_checkpoints :]
        if checkpoint_path:
            resumable_state = {
                "games_seen": games_seen,
                "updates": total_updates,
                "games_completed": total_completed + games_finished,
                "games_truncated": total_truncated + games_truncated,
                "base_seed": config.seed,
                "python_random_state": random.getstate(),
                "game_rng_state": rng.getstate(),
                "torch_rng_state": torch_module.get_rng_state(),
                "cuda_rng_state_all": (
                    torch_module.cuda.get_rng_state_all()
                    if torch_module.cuda.is_available()
                    else None
                ),
                "old_checkpoints": old_checkpoints,
            }
            save_checkpoint(
                model,
                checkpoint_path,
                config=config,
                update=total_updates,
                optimizer=optimizer,
                training_state=resumable_state,
            )

        elapsed_seconds = time.perf_counter() - training_started_at
        games_per_second = games_run / max(elapsed_seconds, 1e-12)
        if progress_callback is not None:
            progress_callback(
                {
                    "update": updates,
                    "total_updates": total_updates,
                    "games": games_run,
                    "total_games_trained": games_seen,
                    "elapsed_seconds": elapsed_seconds,
                    "games_per_second": games_per_second,
                    "batch_completed": batch_completed,
                    "batch_truncated": batch_truncated,
                    "batch_mean_outcome": (
                        sum(batch_outcomes) / len(batch_outcomes)
                        if batch_outcomes
                        else None
                    ),
                    "batch_mean_score_difference": (
                        sum(batch_score_differences) / len(batch_score_differences)
                        if batch_score_differences
                        else None
                    ),
                    "ppo": update_stats,
                }
            )

    elapsed_seconds = time.perf_counter() - training_started_at
    return TrainingSummary(
        games=games_run,
        completed_games=games_finished,
        truncated_games=games_truncated,
        updates=updates,
        total_games_trained=games_seen,
        total_updates=total_updates,
        elapsed_seconds=elapsed_seconds,
        games_per_second=games_run / max(elapsed_seconds, 1e-12),
        mean_final_score_difference=(
            sum(final_score_differences) / len(final_score_differences)
            if final_score_differences
            else None
        ),
        mean_outcome=(
            sum(final_outcomes) / len(final_outcomes) if final_outcomes else None
        ),
        checkpoint_path=checkpoint_path,
    )
