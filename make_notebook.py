"""Build the submission notebook from reproducible source cells."""

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parent
nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {
        "display_name": "Python (adversarial)",
        "language": "python",
        "name": "python3",
    },
    "language_info": {"name": "python", "version": "3.13"},
}

cells = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip()))


md(
    r"""
# Adversarial Search Optimization - Connect Four

This notebook implements a complete 6 x 7 Connect Four environment and uses it to study depth-limited Minimax and Alpha-Beta Pruning. Red (`1`) is the maximizing player, Yellow (`-1`) is the minimizing player, and `0` is an empty cell.

The notebook follows the assignment's six steps:

1. Game environment
2. Formal game functions
3. Heuristic evaluation
4. Human vs Human
5. Minimax with Alpha-Beta Pruning
6. Human vs AI

It also includes automated checks and a measured Minimax/Alpha-Beta comparison. The implementation is in `connect_four.py` so the same tested logic is used by the notebook and the interactive games.
"""
)

code(
    r"""
import os

HEADLESS = os.environ.get("CONNECT4_HEADLESS") == "1"
get_ipython().run_line_magic("matplotlib", "inline" if HEADLESS else "widget")

import matplotlib.pyplot as plt
import numpy as np
from time import perf_counter

from connect_four import (
    ACTIONS, COLS, PLAYER, RED, RESULT, ROWS, TERMINAL, UTILITY, YELLOW,
    ConnectFourGUI, alpha_beta, board_from_moves, draw_board, heuristic,
    initial_state, minimax, select_best_move, winner,
)

print("Backend:", plt.get_backend())
print("Mode:", "headless validation" if HEADLESS else "interactive widget")
"""
)

md(
    r"""
## Step 1 - Game environment

The state is a NumPy integer array with 6 rows and 7 columns. Row 0 is the top; gravity always fills the lowest empty row in a chosen column.
"""
)

code(
    r"""
S0 = initial_state()
print(f"Initial state S0 ({ROWS} x {COLS}):")
print(S0)

gravity_demo = RESULT(RESULT(S0, 3), 3)
print("\nTwo pieces dropped in column 3 (Red below Yellow):")
print(gravity_demo)
"""
)

md(
    r"""
## Step 2 - Formal game functions

- `PLAYER(board)` determines whose turn follows from the piece counts.
- `ACTIONS(board)` returns legal columns in center-first order.
- `RESULT(board, col)` validates the move, copies the board, and applies gravity.
- `TERMINAL(board)` detects a win or a full-board draw.
- `UTILITY(board)` returns `+1`, `-1`, or `0` for a terminal state.

Winning detection checks horizontal, vertical, down-right diagonal, and up-right diagonal windows. Invalid columns, full columns, impossible piece counts, and moves after game over raise `ValueError`.
"""
)

code(
    r"""
horizontal = board_from_moves([0, 0, 1, 1, 2, 2, 3])
vertical = board_from_moves([0, 1, 0, 1, 0, 1, 0])
down_right = board_from_moves([0, 1, 1, 2, 4, 2, 2, 3, 4, 3, 5, 3, 3])
up_right = board_from_moves([3, 2, 2, 1, 6, 1, 1, 0, 6, 0, 5, 0, 0])

for name, board in {
    "horizontal": horizontal,
    "vertical": vertical,
    "down-right diagonal": down_right,
    "up-right diagonal": up_right,
}.items():
    print(f"{name:22s} winner={winner(board):2d}, terminal={TERMINAL(board)}, utility={UTILITY(board):2d}")
"""
)

code(
    r"""
fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
draw_board(axes[0], horizontal, "Horizontal win")
draw_board(axes[1], down_right, "Diagonal win")
plt.tight_layout()
plt.show()
"""
)

md(
    r"""
## Step 3 - Heuristic evaluation

At a depth cutoff, the search evaluates every four-cell window from Red's perspective. It rewards Red's open two- and three-piece configurations, penalizes Yellow threats slightly more strongly so immediate blocks are prioritized, and rewards center-column control because the center participates in more possible winning windows.

The helper accepts an explicit `player` argument for every horizontal, vertical, and diagonal call. The search consistently requests the score from Red's perspective: Red maximizes and Yellow minimizes.
"""
)

code(
    r"""
threat_board = board_from_moves([3, 0, 3, 0, 3])
print("Heuristic from Red's perspective:  ", heuristic(threat_board, RED))
print("Heuristic from Yellow's perspective:", heuristic(threat_board, YELLOW))

fig, ax = plt.subplots(figsize=(6, 4.8))
draw_board(ax, threat_board, "Red controls the center and threatens four")
plt.show()
"""
)

md(
    r"""
## Step 4 - Human vs Human

Run this cell with the `adversarial` kernel and `%matplotlib widget`. Click a column to drop a piece. Red and Yellow alternate automatically. The title reports the turn, winner, or draw. The Reset button clears the board without registering a duplicate click handler.
"""
)

code(
    r"""
if HEADLESS:
    fig, ax = plt.subplots(figsize=(6, 4.8))
    draw_board(ax, initial_state(), "Human vs Human - interactive after local Run All")
    plt.show()
    print("Headless validation used a static board. Rerun locally to activate clicks and Reset.")
else:
    game_hvh = ConnectFourGUI(mode="hvh")
    plt.show()
"""
)

md(
    r"""
## Step 5 - Depth-limited Minimax with Alpha-Beta Pruning

**Minimax.** Red chooses the child with the largest value; Yellow chooses the smallest. A terminal win/loss uses an exact score of `+1,000,000` or `-1,000,000`, while a draw is `0`. A nonterminal state at depth zero uses the heuristic.

**Alpha-Beta Pruning.** `alpha` is the best lower bound Red can already guarantee and `beta` is the best upper bound Yellow can already guarantee. Once `alpha >= beta`, remaining siblings cannot alter the ancestor's choice, so the branch is cut off. This changes the amount of work but not the Minimax result.

**Search depth.** Depth limits make the enormous game tree tractable. Increasing depth improves tactical lookahead but grows work approximately as `O(b^d)`, where the branching factor `b` is at most 7. Memory for this depth-first recursion is approximately `O(d)` plus board copies along the active path.

**Move ordering.** Legal moves are tried center-first (`3, 2, 4, 1, 5, 0, 6`). Strong moves found early tighten alpha or beta sooner and usually increase pruning. In the ideal ordering case, alpha-beta can approach `O(b^(d/2))`; in the worst case it remains `O(b^d)` like ordinary Minimax.
"""
)

code(
    r"""
tactical = board_from_moves([0, 6, 1, 6, 2, 5])
decision = alpha_beta(tactical, depth=5)
print("AI decision:", decision)
print("Winning move selected:", decision.move)

fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
draw_board(axes[0], tactical, "Before AI move")
draw_board(axes[1], RESULT(tactical, decision.move), f"After AI chooses column {decision.move}")
plt.tight_layout()
plt.show()
"""
)

md(
    r"""
### Experiment - ordinary Minimax vs Alpha-Beta

Both algorithms use the same board, heuristic, center-first ordering, terminal scoring, and depth limits. The table records wall-clock time, evaluated nodes, pruning cutoffs, selected move, and value. Timing varies by machine, so the conclusions use the measurements generated in this run rather than assuming a fixed speedup.
"""
)

code(
    r"""
experiment_board = board_from_moves([3, 2, 3, 2, 4, 1, 4, 1])
results = []
for depth in (3, 4, 5):
    for algorithm, search in (("Minimax", minimax), ("Alpha-Beta", alpha_beta)):
        result = search(experiment_board, depth)
        results.append((depth, algorithm, result))

header = f"{'Depth':>5}  {'Algorithm':<10}  {'Time (s)':>10}  {'Nodes':>8}  {'Cutoffs':>8}  {'Move':>5}  {'Value':>8}"
print(header)
print("-" * len(header))
for depth, algorithm, result in results:
    print(f"{depth:5d}  {algorithm:<10}  {result.elapsed_seconds:10.6f}  {result.nodes:8d}  "
          f"{result.cutoffs:8d}  {result.move:5d}  {result.value:8d}")

for depth in (3, 4, 5):
    plain = next(r for d, a, r in results if d == depth and a == "Minimax")
    pruned = next(r for d, a, r in results if d == depth and a == "Alpha-Beta")
    assert (plain.move, plain.value) == (pruned.move, pruned.value)

depths = [3, 4, 5]
plain_nodes = [next(r.nodes for d, a, r in results if d == depth and a == "Minimax") for depth in depths]
pruned_nodes = [next(r.nodes for d, a, r in results if d == depth and a == "Alpha-Beta") for depth in depths]
plain_times = [next(r.elapsed_seconds for d, a, r in results if d == depth and a == "Minimax") for depth in depths]
pruned_times = [next(r.elapsed_seconds for d, a, r in results if d == depth and a == "Alpha-Beta") for depth in depths]

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].plot(depths, plain_nodes, "o-", label="Minimax")
axes[0].plot(depths, pruned_nodes, "o-", label="Alpha-Beta")
axes[0].set(title="Nodes evaluated", xlabel="Depth", ylabel="Nodes", xticks=depths)
axes[1].plot(depths, plain_times, "o-", label="Minimax")
axes[1].plot(depths, pruned_times, "o-", label="Alpha-Beta")
axes[1].set(title="Measured execution time", xlabel="Depth", ylabel="Seconds", xticks=depths)
for ax in axes:
    ax.grid(alpha=0.25)
    ax.legend()
plt.tight_layout()
plt.show()

deep_plain = next(r for d, a, r in results if d == 5 and a == "Minimax")
deep_pruned = next(r for d, a, r in results if d == 5 and a == "Alpha-Beta")
print(f"At depth 5, Alpha-Beta evaluated {deep_pruned.nodes:,} nodes versus {deep_plain.nodes:,} for Minimax.")
print(f"This run's measured time ratio (Minimax / Alpha-Beta) was "
      f"{deep_plain.elapsed_seconds / max(deep_pruned.elapsed_seconds, 1e-12):.2f}x.")
print("Both selected the same move and value at every tested depth.")
"""
)

md(
    r"""
The measurements above demonstrate why pruning helps: center-first ordering often establishes useful bounds early, so many later subtrees cannot affect the final choice. The number of cutoffs is not the same as the number of skipped nodes, but a positive cutoff count confirms that complete subtrees were avoided. Exact wall-clock improvement is hardware- and position-dependent.
"""
)

md(
    r"""
## Step 6 - Human vs AI

The human plays Red and moves first. After a legal human click, the computer uses depth-5 Alpha-Beta search as Yellow. The title shows the selected AI column and reports the final result. Change `depth=5` below to trade speed for search depth. Reset starts a clean game and preserves exactly one click handler.
"""
)

code(
    r"""
if HEADLESS:
    preview = board_from_moves([3, 2])
    fig, ax = plt.subplots(figsize=(6, 4.8))
    draw_board(ax, preview, "Human vs AI preview - AI selected column 2")
    plt.show()
    print("Headless validation used a static preview. Rerun locally for the playable widget.")
else:
    game_hvai = ConnectFourGUI(mode="hvai", depth=5, human_player=RED)
    plt.show()
"""
)

md(
    r"""
## Automated verification

These checks cover gravity, invalid moves, all four winning directions, a draw, heuristic behavior, a game-ending AI move, and equivalent Minimax/Alpha-Beta decisions. The repository test suite additionally exercises Human-v-Human and Human-v-AI callbacks and Reset under a noninteractive backend.
"""
)

code(
    r"""
# Initial board and gravity
assert initial_state().shape == (6, 7)
assert RESULT(RESULT(initial_state(), 3), 3)[5, 3] == RED

# Every win direction
assert winner(horizontal) == RED
assert winner(vertical) == RED
assert winner(down_right) == RED
assert winner(up_right) == RED

# Full draw board with no four in a row
draw = np.array([
    [ 1,  1, -1, -1,  1,  1, -1],
    [-1, -1,  1,  1, -1, -1,  1],
    [ 1,  1, -1, -1,  1,  1, -1],
    [-1, -1,  1,  1, -1, -1,  1],
    [ 1,  1, -1, -1,  1,  1, -1],
    [-1, -1,  1,  1, -1, -1,  1],
], dtype=np.int8)
assert winner(draw) is None and TERMINAL(draw) and UTILITY(draw) == 0

# Search equivalence and winning move
plain = minimax(experiment_board, depth=4)
pruned = alpha_beta(experiment_board, depth=4)
assert (plain.move, plain.value) == (pruned.move, pruned.value)
assert alpha_beta(tactical, depth=3).move == 3

# Invalid move handling
full_column = board_from_moves([0, 0, 0, 0, 0, 0])
try:
    RESULT(full_column, 0)
    raise AssertionError("a full column should be rejected")
except ValueError:
    pass

print("All notebook verification checks passed.")
"""
)

md(
    r"""
## Conclusion

The completed system models Connect Four formally, evaluates nonterminal states, supports two interactive play modes, and selects AI moves with depth-limited Minimax. Alpha-Beta Pruning returns the same decisions as ordinary Minimax while the measured experiment shows how many nodes and how much time were saved for this position. Center-first ordering improves the opportunity for early cutoffs without changing correctness.
"""
)

nb.cells = cells
nbf.write(nb, ROOT / "game2.ipynb")
print(f"Wrote {ROOT / 'game2.ipynb'} with {len(cells)} cells")
