"""The search bot: bundled weights play legally and well, never see hidden information, and the Rust search and
network match their references. Needs the azul_fast extension (pip install ./azul_fast); the training tests also
need PyTorch."""
import dataclasses
import random

import pytest

azul_fast = pytest.importorskip("azul_fast")
if any(
    not callable(getattr(azul_fast, name, None))
    for name in ("AzNet", "Bot", "FastGame")
):
    pytest.skip("the compiled azul_fast extension is unavailable", allow_module_level=True)

from azul_ai.alphazero.evaluate import DEFAULT_WEIGHTS, AlphaZeroAgent, load_net  # noqa: E402
from azul_ai.evaluation import play_game  # noqa: E402
from azul_ai.game import legal_actions, new_game, step  # noqa: E402
from azul_ai.heuristic_v2 import StrategicHeuristicAgent  # noqa: E402


@pytest.fixture(scope="module")
def net():
    return load_net(DEFAULT_WEIGHTS)


def test_agent_plays_legal_moves_on_python_engine(net):
    agent = AlphaZeroAgent(net, sims=16)
    state = new_game(seed=3)
    while not state.game_over:
        actions = legal_actions(state)
        action = agent.select_action(state, actions)
        assert action in actions
        state = step(state, action).state


def test_bundled_bot_beats_heuristic_v2():
    """Deterministic regression check (fixed seeds, deterministic search): weights, features and search fit together."""
    agent = AlphaZeroAgent(load_net(DEFAULT_WEIGHTS), sims=128)
    wins = 0
    for seed in range(4):
        first = play_game(agent, StrategicHeuristicAgent(seed=seed * 4 + 1), seed=seed)
        second = play_game(StrategicHeuristicAgent(seed=seed * 4 + 2), agent, seed=seed)
        wins += (first.result.outcome(0) == 1) + (second.result.outcome(1) == 1)
    assert wins >= 7


def test_batched_search_matches_reference(net):
    for seed in range(10):
        game, rng = azul_fast.FastGame(seed), random.Random(seed)
        for _ in range(rng.randint(0, 30)):
            game.step(rng.choice(game.legal_actions()))
        _, ref, v = game.search_reference(net, sims=64)
        _, fast, v2 = game.search(net, sims=64)
        assert dict(ref) == dict(fast)
        assert abs(v - v2) < 1e-4


def test_bot_cache_across_moves_is_exact(net):
    """A Bot keeps its evaluation cache between moves; results must equal a fresh search every time."""
    bot = azul_fast.Bot(net, sims=48)
    game, rng = azul_fast.FastGame(21), random.Random(2)
    while not game.game_over:
        a, visits, v = bot.choose(game)
        b, visits_fresh, v_fresh = game.search(net, sims=48)
        assert dict(visits) == dict(visits_fresh) and a == b
        game.step(a if rng.random() < 0.7 else rng.choice(game.legal_actions()))


def test_bot_never_uses_hidden_information(net):
    """Bag order and RNG state are hidden. Scrambling them (keeping the public bag composition) must never change
    the bot's features, search or move. The search also never simulates a refill."""
    for seed in range(25):
        rng = random.Random(seed)
        state = new_game(seed=seed)
        for _ in range(rng.randint(0, 60)):
            if state.game_over:
                break
            state = step(state, rng.choice(legal_actions(state))).state
        if state.game_over:
            continue
        bag = list(state.bag)
        rng.shuffle(bag)
        other_rng = random.Random(rng.random()).getstate()
        scrambled = dataclasses.replace(state, bag=tuple(bag), rng_state=other_rng, seed=seed + 999)
        a = azul_fast.FastGame.from_state(state)
        b = azul_fast.FastGame.from_state(scrambled)
        assert a.features() == b.features()
        assert a.search(net, sims=200) == b.search(net, sims=200)


def test_cli_and_web_offer_the_bot(tmp_path):
    from azul_ai.cli import main
    from azul_ai.web import _WebApplication

    assert main(["play", "--agent-a", "alphazero", "--agent-b", "random", "--seed", "5"]) == 0
    app = _WebApplication(default_bot="alphazero", checkpoint_path=None, device="cpu", max_actions=1000, store=None)
    assert "alphazero" in app.bot_options
    game = app.create_game({"human_player": 1, "starting_player": 0, "bot": "alphazero"})
    assert game["human_turn"] and game["total_actions"] == 1


def test_rust_forward_matches_torch():
    torch = pytest.importorskip("torch")
    from azul_ai.alphazero.model import AzulNet, export_bytes

    torch.manual_seed(0)
    model = AzulNet(azul_fast.FEATURE_SIZE, hidden=64, blocks=2).eval()
    net = azul_fast.AzNet(export_bytes(model))
    game, rng = azul_fast.FastGame(11), random.Random(0)
    for _ in range(30):
        x = game.features()
        v, m, logits = net.forward(x)
        with torch.no_grad():
            tl, tv, tm = model(torch.tensor([x]))
        assert abs(v - tv.item()) < 1e-5 and abs(m - tm.item()) < 1e-4
        assert max(abs(a - b) for a, b in zip(logits, tl[0].tolist())) < 1e-4
        game.step(rng.choice(game.legal_actions()))


def test_selfplay_targets(net):
    np = pytest.importorskip("numpy")
    d = azul_fast.selfplay(net, list(range(8)), threads=2, sims=16, fast_sims=4, p_full=0.5)
    n = d["n"]
    pi = np.frombuffer(d["pi"], dtype="<f4").reshape(n, 180)
    mask = np.frombuffer(d["mask"], dtype=np.uint8).reshape(n, 180).astype(bool)
    after = np.frombuffer(d["after"], dtype=np.uint8).astype(bool)
    z = np.frombuffer(d["z"], dtype="<f4")
    assert d["games"] == 8 and n > 0
    assert np.allclose(pi[~after].sum(1), 1.0, atol=1e-5)
    assert not (pi[~mask] > 0).any()
    assert (pi[after] == 0).all() and after.any()
    assert set(np.unique(z)) <= {-1.0, 0.0, 1.0}
