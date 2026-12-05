import os
import unittest
from types import SimpleNamespace

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np

from connect_four import (
    ACTIONS,
    PLAYER,
    RED,
    RESULT,
    TERMINAL,
    UTILITY,
    YELLOW,
    ConnectFourGUI,
    alpha_beta,
    board_from_moves,
    heuristic,
    initial_state,
    minimax,
    winner,
)


class ConnectFourTests(unittest.TestCase):
    def tearDown(self):
        plt.close("all")

    def test_initial_state_player_and_gravity(self):
        board = initial_state()
        self.assertEqual(board.shape, (6, 7))
        self.assertEqual(PLAYER(board), RED)
        board = RESULT(board, 3)
        board = RESULT(board, 3)
        self.assertEqual(board[5, 3], RED)
        self.assertEqual(board[4, 3], YELLOW)

    def test_legal_and_illegal_moves(self):
        board = initial_state()
        for col in (0, 0, 0, 0, 0, 0):
            board = RESULT(board, col)
        self.assertNotIn(0, ACTIONS(board))
        with self.assertRaises(ValueError):
            RESULT(board, 0)
        with self.assertRaises(ValueError):
            RESULT(board, 7)

    def test_horizontal_win(self):
        board = board_from_moves([0, 0, 1, 1, 2, 2, 3])
        self.assertEqual(winner(board), RED)
        self.assertTrue(TERMINAL(board))
        self.assertEqual(UTILITY(board), RED)

    def test_vertical_win(self):
        board = board_from_moves([0, 1, 0, 1, 0, 1, 0])
        self.assertEqual(winner(board), RED)

    def test_both_diagonal_wins(self):
        down_right = board_from_moves([0, 1, 1, 2, 4, 2, 2, 3, 4, 3, 5, 3, 3])
        up_right = board_from_moves([3, 2, 2, 1, 6, 1, 1, 0, 6, 0, 5, 0, 0])
        self.assertEqual(winner(down_right), RED)
        self.assertEqual(winner(up_right), RED)

    def test_draw_detection(self):
        board = np.array(
            [
                [1, 1, -1, -1, 1, 1, -1],
                [-1, -1, 1, 1, -1, -1, 1],
                [1, 1, -1, -1, 1, 1, -1],
                [-1, -1, 1, 1, -1, -1, 1],
                [1, 1, -1, -1, 1, 1, -1],
                [-1, -1, 1, 1, -1, -1, 1],
            ],
            dtype=np.int8,
        )
        self.assertIsNone(winner(board))
        self.assertTrue(TERMINAL(board))
        self.assertEqual(UTILITY(board), 0)

    def test_heuristic_perspective(self):
        board = board_from_moves([3, 0, 3, 0, 3])
        self.assertGreater(heuristic(board, RED), 0)
        self.assertLess(heuristic(board, YELLOW), 0)

    def test_minimax_and_alpha_beta_equivalence(self):
        board = board_from_moves([3, 2, 3, 2, 4, 1])
        plain = minimax(board, depth=4)
        pruned = alpha_beta(board, depth=4)
        self.assertEqual((plain.move, plain.value), (pruned.move, pruned.value))
        self.assertLessEqual(pruned.nodes, plain.nodes)
        self.assertGreater(pruned.cutoffs, 0)

    def test_game_ending_ai_move(self):
        board = board_from_moves([0, 6, 1, 6, 2, 5])
        result = alpha_beta(board, depth=3)
        self.assertEqual(result.move, 3)
        self.assertEqual(winner(RESULT(board, result.move)), RED)

    def test_human_vs_human_callback_and_reset(self):
        game = ConnectFourGUI(mode="hvh", depth=1)
        click = SimpleNamespace(inaxes=game.ax, xdata=3.2)
        game.on_click(click)
        self.assertEqual(game.board[5, 3], RED)
        self.assertIsNotNone(game._click_id)
        game.reset()
        self.assertTrue(np.array_equal(game.board, initial_state()))

    def test_human_vs_ai_callback_and_reset(self):
        game = ConnectFourGUI(mode="hvai", depth=1)
        click = SimpleNamespace(inaxes=game.ax, xdata=3.2)
        game.on_click(click)
        self.assertEqual(np.count_nonzero(game.board), 2)
        self.assertEqual(PLAYER(game.board), RED)
        self.assertIsNotNone(game.last_ai_move)
        game.reset()
        self.assertTrue(np.array_equal(game.board, initial_state()))


if __name__ == "__main__":
    unittest.main(verbosity=2)
