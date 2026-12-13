# azul_fast

An optional Rust engine for `azul_ai`, about 90 times faster than the pure-Python engine:
4.0 M moves per second on one Apple M6 core, versus 46 k.

It reproduces `azul_ai.game` exactly:

* the same rules and legal-action order;
* the same discard-lid order;
* the same Mersenne Twister draws as `random.Random`.

A seed and an action list therefore give the identical game, including every refill.
`tests/test_parity.py` checks every state field after every move in 400 random games.

`azul_ai` keeps working without this package. The pure-Python engine remains the reference.

## Build

Needs a Rust toolchain (https://rustup.rs). From the repository root:

    pip install ./azul_fast                        # or, for development: cd azul_fast && maturin develop --release
    pytest azul_fast/tests                         # parity with the Python engine

## Use

    import azul_fast
    g = azul_fast.FastGame(seed=1234, starting_player=0)
    g.legal_actions()          # [(source, color, destination), ...], same order as azul_ai
    g.step((0, 2, 1))          # -> (round_finished, game_finished)
    g.result()                 # final scores, bonuses and winners once the game is over
    azul_fast.FastGame.from_state(state)   # from an azul_ai GameState (mid-game, including RNG)
    azul_fast.to_game_state(g)            # back to an azul_ai GameState
    azul_fast.random_playouts(10_000, 1)  # speed check: (games, moves) of uniformly random play
