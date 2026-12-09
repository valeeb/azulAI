import unittest
from dataclasses import replace

from azul_ai.game import (
    Action,
    CENTER_SOURCE,
    EMPTY,
    FLOOR_DESTINATION,
    GameResult,
    PlayerBoard,
    WALL_PATTERN,
    _finish_game,
    legal_actions,
    new_game,
    placement_score,
    replay_actions,
    step,
    tile_counts,
)

from test_support import state_with


class GameEngineTests(unittest.TestCase):
    def test_seeded_setup_and_tile_conservation(self):
        first = new_game(seed=123, starting_player=1)
        second = new_game(seed=123, starting_player=1)
        self.assertEqual(first, second)
        self.assertEqual(tile_counts(first), (20, 20, 20, 20, 20))
        self.assertEqual(sum(sum(factory) for factory in first.factories), 20)
        self.assertEqual(len(first.bag), 80)
        self.assertEqual(first.current_player, 1)

    def test_legal_actions_include_lines_and_voluntary_floor(self):
        state = state_with(factory_tiles=[[0, 0, 1]])
        actions = set(legal_actions(state))
        for color in (0, 1):
            for destination in range(6):
                self.assertIn(Action(0, color, destination), actions)
        self.assertFalse(any(action.source == CENTER_SOURCE for action in actions))

    def test_action_validation_matches_legal_actions(self):
        state = new_game(seed=83)
        for _ in range(25):
            available = legal_actions(state)
            for source in range(6):
                for color in range(5):
                    for destination in range(6):
                        action = Action(source, color, destination)
                        if action not in available:
                            with self.assertRaises(ValueError):
                                step(state, action)
            state = step(state, available[len(available) // 2]).state
            if state.game_over:
                break

    def test_legal_actions_match_independent_rules_and_order(self):
        state = new_game(seed=91)
        for _ in range(50):
            board = state.players[state.current_player]
            expected = []
            for source, counts in enumerate(state.factories + (state.center,)):
                for color, count in enumerate(counts):
                    if not count:
                        continue
                    for row, line in enumerate(board.pattern_lines):
                        if (len(line) < row + 1 and (not line or line[0] == color)
                                and board.wall[row][(color + row) % 5] == EMPTY):
                            expected.append(Action(source, color, row))
                    expected.append(Action(source, color, FLOOR_DESTINATION))
            self.assertEqual(legal_actions(state), tuple(expected))
            state = step(state, expected[len(expected) // 2]).state
            if state.game_over:
                break

    def test_factory_remainder_moves_to_center_and_pick_overflows(self):
        state = state_with(factory_tiles=[[0, 0, 1, 2]])
        result = step(state, Action(0, 0, 0))
        self.assertEqual(result.turn_event.picked_count, 2)
        self.assertEqual(result.turn_event.placed_in_pattern_line, 1)
        self.assertEqual(result.turn_event.placed_on_floor, 1)
        self.assertEqual(result.state.players[0].pattern_lines[0], (0,))
        self.assertEqual(result.state.players[0].floor_tiles, (0,))
        self.assertEqual(result.state.factories[0], (0, 0, 0, 0, 0))
        self.assertEqual(result.state.center, (0, 1, 1, 0, 0))

    def test_center_marker_counts_as_floor_tile_and_changes_next_starter(self):
        players = (PlayerBoard.empty(), replace(PlayerBoard.empty(), score=5))
        state = state_with(
            center_tiles=(0,),
            players=players,
            current_player=1,
            starting_player=0,
            first_marker=True,
        )
        result = step(
            state,
            Action(CENTER_SOURCE, 0, FLOOR_DESTINATION),
        )
        self.assertTrue(result.turn_event.marker_taken)
        self.assertIsNotNone(result.round_result)
        self.assertEqual(result.round_result.floor_penalties, (0, -2))
        self.assertEqual(result.round_result.scores_after_penalties, (0, 3))
        self.assertEqual(result.state.starting_player, 1)
        self.assertEqual(result.state.current_player, 1)
        self.assertTrue(result.state.first_player_marker_in_center)
        self.assertFalse(result.state.players[1].marker_on_floor)
        self.assertEqual(result.state.players[1].floor_tiles, ())

    def test_unclaimed_marker_keeps_previous_starting_player(self):
        state = state_with(
            factory_tiles=[[0]],
            starting_player=0,
            current_player=0,
            first_marker=True,
        )
        result = step(state, Action(0, 0, 0))
        self.assertIsNotNone(result.round_result)
        self.assertEqual(result.round_result.next_starting_player, 0)
        self.assertEqual(result.state.starting_player, 0)
        self.assertTrue(result.state.first_player_marker_in_center)

    def test_floor_penalty_is_clamped_at_zero(self):
        players = (replace(PlayerBoard.empty(), score=1), PlayerBoard.empty())
        state = state_with(factory_tiles=[[0, 0, 0, 0]], players=players)
        result = step(state, Action(0, 0, 0))
        self.assertEqual(result.round_result.floor_penalties[0], -4)
        self.assertEqual(result.round_result.placement_points[0], 1)
        self.assertEqual(result.round_result.score_deltas[0], -1)
        self.assertEqual(result.state.players[0].score, 0)

    def test_adjacency_scoring_in_horizontal_vertical_and_cross(self):
        empty = tuple(tuple(EMPTY for _ in range(5)) for _ in range(5))
        self.assertEqual(placement_score(empty, 2, 2), 1)

        horizontal = [list(row) for row in empty]
        horizontal[2][1] = 0
        horizontal[2][2] = 1
        self.assertEqual(placement_score(tuple(tuple(row) for row in horizontal), 2, 3), 3)

        vertical = [list(row) for row in empty]
        vertical[1][2] = 0
        vertical[2][2] = 1
        self.assertEqual(placement_score(tuple(tuple(row) for row in vertical), 3, 2), 3)

        cross = [list(row) for row in empty]
        cross[2][1] = cross[2][3] = 0
        cross[1][2] = cross[3][2] = 0
        self.assertEqual(placement_score(tuple(tuple(row) for row in cross), 2, 2), 6)

    def test_completed_line_places_one_wall_tile_and_scores(self):
        state = state_with(factory_tiles=[[0]])
        result = step(state, Action(0, 0, 0))
        self.assertEqual(result.round_result.placement_points[0], 1)
        self.assertEqual(result.round_result.completed_pattern_lines[0], (0,))
        self.assertEqual(result.state.players[0].wall[0][0], 0)
        self.assertEqual(result.state.players[0].pattern_lines[0], ())

    def test_final_bonuses_and_game_end_after_completed_wall_row(self):
        wall = [list(row) for row in PlayerBoard.empty().wall]
        for column in range(1, 5):
            wall[0][column] = WALL_PATTERN[0][column]
        player = PlayerBoard(
            wall=tuple(tuple(row) for row in wall),
            pattern_lines=((), (), (), (), ()),
        )
        state = state_with(factory_tiles=[[0]], players=(player, PlayerBoard.empty()))
        result = step(state, Action(0, 0, 0))
        self.assertTrue(result.state.game_over)
        self.assertEqual(result.round_result.placements[0].points, 5)
        self.assertEqual(result.game_result.scores_before_bonuses, (5, 0))
        self.assertEqual(result.game_result.endgame_bonuses, (2, 0))
        self.assertEqual(result.game_result.final_scores, (7, 0))
        self.assertEqual(result.game_result.winners, (0,))

    def test_full_wall_receives_all_endgame_bonuses(self):
        full_wall = PlayerBoard(wall=WALL_PATTERN)
        _, result = _finish_game(
            (full_wall, PlayerBoard.empty()),
            scores_before_bonuses=(0, 0),
        )
        self.assertEqual(result.endgame_bonuses[0], 95)
        self.assertEqual(result.completed_rows[0], 5)

    def test_completed_color_bonuses_do_not_require_other_colors(self):
        wall = tuple(
            tuple(color if color in (0, 1) else EMPTY for color in row)
            for row in WALL_PATTERN
        )
        _, result = _finish_game(
            (PlayerBoard(wall=wall), PlayerBoard.empty()),
            scores_before_bonuses=(0, 0),
        )
        self.assertEqual(result.endgame_bonuses, (20, 0))

    def test_tiebreaker_and_shared_victory(self):
        two_rows = PlayerBoard(
            wall=tuple(tuple(row) for row in WALL_PATTERN[:2])
            + tuple(tuple(EMPTY for _ in range(5)) for _ in range(3)),
            score=0,
        )
        one_row = PlayerBoard(
            wall=tuple(tuple(row) for row in WALL_PATTERN[:1])
            + tuple(tuple(EMPTY for _ in range(5)) for _ in range(4)),
            score=2,
        )
        _, tiebreak_result = _finish_game(
            (two_rows, one_row), scores_before_bonuses=(0, 2)
        )
        self.assertEqual(tiebreak_result.final_scores, (4, 4))
        self.assertEqual(tiebreak_result.winners, (0,))

        one_row_equal = replace(one_row, score=0)
        _, shared_result = _finish_game(
            (one_row_equal, one_row_equal), scores_before_bonuses=(0, 0)
        )
        self.assertEqual(shared_result.final_scores, (2, 2))
        self.assertEqual(shared_result.winners, (0, 1))

    def test_recycles_discard_lid_only_when_bag_is_empty(self):
        lid = tuple([0] * 19 + [1] * 20 + [2] * 20 + [3] * 20 + [4] * 20)
        state = state_with(factory_tiles=[[0]], discard=lid)
        state = replace(state, bag=())
        result = step(state, Action(0, 0, 0))
        self.assertEqual(sum(sum(factory) for factory in result.state.factories), 20)
        self.assertEqual(len(result.state.bag), 79)
        self.assertEqual(result.state.discard, ())

    def test_seeded_action_replay_is_exact(self):
        import random

        seed = 41
        rng = random.Random(900)
        state = new_game(seed=seed)
        actions = []
        for _ in range(60):
            if state.game_over:
                break
            available = legal_actions(state)
            action = rng.choice(available)
            actions.append(action)
            state = step(state, action).state
        replayed = replay_actions(seed, tuple(actions))
        self.assertEqual(state, replayed)


if __name__ == "__main__":
    unittest.main()
