"""Connect Four environment, search algorithms, and Matplotlib interface."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyBboxPatch
from matplotlib.widgets import Button

ROWS, COLS = 6, 7
EMPTY, RED, YELLOW = 0, 1, -1
WIN_SCORE = 1_000_000
CENTER_FIRST = (3, 2, 4, 1, 5, 0, 6)


def initial_state() -> np.ndarray:
    """Return the empty 6 x 7 integer board."""
    return np.zeros((ROWS, COLS), dtype=np.int8)


def _validate_board(board: np.ndarray) -> None:
    if not isinstance(board, np.ndarray) or board.shape != (ROWS, COLS):
        raise ValueError(f"board must be a NumPy array with shape {(ROWS, COLS)}")
    if not np.isin(board, (EMPTY, RED, YELLOW)).all():
        raise ValueError("board cells must contain only -1, 0, or 1")


def PLAYER(board: np.ndarray) -> int:
    """Return the player to move: RED (1) starts, then players alternate."""
    _validate_board(board)
    red_count = int(np.count_nonzero(board == RED))
    yellow_count = int(np.count_nonzero(board == YELLOW))
    if red_count == yellow_count:
        return RED
    if red_count == yellow_count + 1:
        return YELLOW
    raise ValueError("board has an invalid number of Red and Yellow pieces")


def ACTIONS(board: np.ndarray) -> list[int]:
    """Return non-full columns in center-first order."""
    _validate_board(board)
    return [col for col in CENTER_FIRST if board[0, col] == EMPTY]


def RESULT(board: np.ndarray, col: int) -> np.ndarray:
    """Return a copy after the current player drops a piece in ``col``."""
    _validate_board(board)
    if isinstance(col, bool) or not isinstance(col, (int, np.integer)):
        raise ValueError("column must be an integer from 0 through 6")
    col = int(col)
    if TERMINAL(board):
        raise ValueError("cannot move from a terminal position")
    if col < 0 or col >= COLS:
        raise ValueError("column must be an integer from 0 through 6")
    if board[0, col] != EMPTY:
        raise ValueError(f"column {col} is full")

    next_board = board.copy()
    empty_rows = np.flatnonzero(next_board[:, col] == EMPTY)
    next_board[int(empty_rows[-1]), col] = PLAYER(board)
    return next_board


def winner(board: np.ndarray) -> int | None:
    """Return RED, YELLOW, or None after checking all four directions."""
    _validate_board(board)
    for row in range(ROWS):
        for col in range(COLS - 3):
            token = int(board[row, col])
            if token and np.all(board[row, col : col + 4] == token):
                return token
    for row in range(ROWS - 3):
        for col in range(COLS):
            token = int(board[row, col])
            if token and np.all(board[row : row + 4, col] == token):
                return token
    for row in range(ROWS - 3):
        for col in range(COLS - 3):
            token = int(board[row, col])
            if token and all(board[row + i, col + i] == token for i in range(4)):
                return token
    for row in range(3, ROWS):
        for col in range(COLS - 3):
            token = int(board[row, col])
            if token and all(board[row - i, col + i] == token for i in range(4)):
                return token
    return None


def TERMINAL(board: np.ndarray) -> bool:
    """Return True for a win or a full-board draw."""
    return winner(board) is not None or not np.any(board[0] == EMPTY)


def UTILITY(board: np.ndarray) -> int:
    """Return +1 for Red, -1 for Yellow, and 0 for a terminal draw."""
    if not TERMINAL(board):
        raise ValueError("UTILITY is defined only for terminal positions")
    return winner(board) or 0


def _score_window(window: Iterable[int], player: int) -> int:
    """Score one four-cell window from ``player``'s perspective."""
    values = np.asarray(tuple(window))
    own = int(np.count_nonzero(values == player))
    opposing = int(np.count_nonzero(values == -player))
    empty = int(np.count_nonzero(values == EMPTY))
    if own == 4:
        return 100_000
    if opposing == 4:
        return -100_000
    score = 0
    if own == 3 and empty == 1:
        score += 100
    elif own == 2 and empty == 2:
        score += 10
    if opposing == 3 and empty == 1:
        score -= 120
    elif opposing == 2 and empty == 2:
        score -= 12
    return score


def heuristic(board: np.ndarray, player: int = RED) -> int:
    """Evaluate all windows and center control from ``player``'s view."""
    _validate_board(board)
    if player not in (RED, YELLOW):
        raise ValueError("player must be RED (1) or YELLOW (-1)")
    score = int(np.count_nonzero(board[:, COLS // 2] == player) * 6)
    score -= int(np.count_nonzero(board[:, COLS // 2] == -player) * 6)

    for row in range(ROWS):
        for col in range(COLS - 3):
            score += _score_window(board[row, col : col + 4], player)
    for col in range(COLS):
        for row in range(ROWS - 3):
            score += _score_window(board[row : row + 4, col], player)
    for row in range(ROWS - 3):
        for col in range(COLS - 3):
            score += _score_window((board[row + i, col + i] for i in range(4)), player)
    for row in range(3, ROWS):
        for col in range(COLS - 3):
            score += _score_window((board[row - i, col + i] for i in range(4)), player)
    return score


@dataclass
class SearchStats:
    nodes: int = 0
    cutoffs: int = 0


@dataclass(frozen=True)
class SearchResult:
    move: int | None
    value: int
    nodes: int
    cutoffs: int
    elapsed_seconds: float


def _minimax_value(
    board: np.ndarray,
    depth: int,
    alpha: float,
    beta: float,
    use_alpha_beta: bool,
    stats: SearchStats,
) -> int:
    stats.nodes += 1
    if TERMINAL(board):
        return UTILITY(board) * WIN_SCORE
    if depth == 0:
        return heuristic(board, RED)

    maximizing = PLAYER(board) == RED
    best = -np.inf if maximizing else np.inf
    for col in ACTIONS(board):
        value = _minimax_value(
            RESULT(board, col), depth - 1, alpha, beta, use_alpha_beta, stats
        )
        if maximizing:
            best = max(best, value)
            alpha = max(alpha, best)
        else:
            best = min(best, value)
            beta = min(beta, best)
        if use_alpha_beta and alpha >= beta:
            stats.cutoffs += 1
            break
    return int(best)


def select_best_move(
    board: np.ndarray, depth: int = 5, *, use_alpha_beta: bool = True
) -> SearchResult:
    """Choose an optimal depth-limited move and return search measurements."""
    _validate_board(board)
    if depth < 1:
        raise ValueError("depth must be at least 1")
    if TERMINAL(board):
        return SearchResult(None, UTILITY(board) * WIN_SCORE, 1, 0, 0.0)

    stats = SearchStats(nodes=1)
    maximizing = PLAYER(board) == RED
    best_value = -np.inf if maximizing else np.inf
    best_move: int | None = None
    alpha, beta = -np.inf, np.inf
    start = perf_counter()
    for col in ACTIONS(board):
        value = _minimax_value(
            RESULT(board, col), depth - 1, alpha, beta, use_alpha_beta, stats
        )
        improves = value > best_value if maximizing else value < best_value
        if improves:
            best_value, best_move = value, col
        if use_alpha_beta:
            if maximizing:
                alpha = max(alpha, best_value)
            else:
                beta = min(beta, best_value)
    elapsed = perf_counter() - start
    return SearchResult(best_move, int(best_value), stats.nodes, stats.cutoffs, elapsed)


def minimax(board: np.ndarray, depth: int = 5) -> SearchResult:
    """Run ordinary depth-limited Minimax without pruning."""
    return select_best_move(board, depth, use_alpha_beta=False)


def alpha_beta(board: np.ndarray, depth: int = 5) -> SearchResult:
    """Run depth-limited Minimax with alpha-beta pruning."""
    return select_best_move(board, depth, use_alpha_beta=True)


def draw_board(ax, board: np.ndarray, title: str = "") -> None:
    """Render a Connect Four position on a Matplotlib axes."""
    _validate_board(board)
    ax.clear()
    ax.set_xlim(0, COLS)
    ax.set_ylim(-0.65, ROWS)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(
        FancyBboxPatch(
            (0, 0), COLS, ROWS, boxstyle="round,pad=0.05", color="#1457d9", zorder=0
        )
    )
    for row in range(ROWS):
        for col in range(COLS):
            color = "#e9f2ff"
            if board[row, col] == RED:
                color = "#e94444"
            elif board[row, col] == YELLOW:
                color = "#ffd33d"
            center = (col + 0.5, ROWS - row - 0.5)
            ax.add_patch(Circle(center, 0.4, color=color, ec="#0d3d99", lw=0.8, zorder=1))
    for col in range(COLS):
        ax.text(col + 0.5, -0.35, str(col), ha="center", va="center", color="#425466")
    ax.set_title(title, fontsize=12, pad=7)


class ConnectFourGUI:
    """Interactive Human-v-Human or Human-v-AI Matplotlib game."""

    def __init__(self, mode: str = "hvh", depth: int = 5, human_player: int = RED):
        if mode not in {"hvh", "hvai"}:
            raise ValueError("mode must be 'hvh' or 'hvai'")
        if human_player not in (RED, YELLOW):
            raise ValueError("human_player must be RED or YELLOW")
        self.mode = mode
        self.depth = depth
        self.human_player = human_player
        self.board = initial_state()
        self.last_ai_move: int | None = None
        self.fig, self.ax = plt.subplots(figsize=(6.4, 5.4))
        self.fig.subplots_adjust(bottom=0.17)
        button_ax = self.fig.add_axes((0.41, 0.035, 0.18, 0.07))
        self.reset_button = Button(button_ax, "Reset")
        self.reset_button.on_clicked(self.reset)
        self._click_id: int | None = None
        self._connect_handler()
        self._redraw()
        if self.mode == "hvai" and self.human_player == YELLOW:
            self._ai_turn()

    def _connect_handler(self) -> None:
        if self._click_id is not None:
            self.fig.canvas.mpl_disconnect(self._click_id)
        self._click_id = self.fig.canvas.mpl_connect("button_press_event", self.on_click)

    def _status(self) -> str:
        if TERMINAL(self.board):
            outcome = UTILITY(self.board)
            return "Red wins!" if outcome == RED else "Yellow wins!" if outcome == YELLOW else "Draw!"
        name = "Red" if PLAYER(self.board) == RED else "Yellow"
        suffix = f" | AI chose column {self.last_ai_move}" if self.last_ai_move is not None else ""
        return f"{name}'s turn{suffix}"

    def _redraw(self) -> None:
        draw_board(self.ax, self.board, self._status())
        self.fig.canvas.draw_idle()

    def on_click(self, event) -> None:
        if event.inaxes is not self.ax or event.xdata is None or TERMINAL(self.board):
            return
        if self.mode == "hvai" and PLAYER(self.board) != self.human_player:
            return
        col = int(event.xdata)
        if col not in ACTIONS(self.board):
            return
        self.last_ai_move = None
        self.board = RESULT(self.board, col)
        self._redraw()
        if self.mode == "hvai" and not TERMINAL(self.board):
            self._ai_turn()

    def _ai_turn(self) -> None:
        result = alpha_beta(self.board, self.depth)
        if result.move is not None:
            self.last_ai_move = result.move
            self.board = RESULT(self.board, result.move)
        self._redraw()

    def reset(self, _event=None) -> None:
        self.board = initial_state()
        self.last_ai_move = None
        self._redraw()
        if self.mode == "hvai" and self.human_player == YELLOW:
            self._ai_turn()


def board_from_moves(moves: Iterable[int]) -> np.ndarray:
    """Convenience helper used by demonstrations and tests."""
    board = initial_state()
    for col in moves:
        board = RESULT(board, col)
    return board
