# Connect Four Adversarial Search Optimization

A complete Connect Four implementation for the Week 4 assignment on adversarial search optimization in decision making. The project models the game as a formal search problem, provides interactive Human-v-Human and Human-v-AI play in Jupyter, and compares ordinary depth-limited Minimax with Alpha-Beta Pruning.

## Assignment objective

The objective is to demonstrate how a rational agent can make decisions in a large, competitive state space. Connect Four has a branching factor of up to seven and a maximum of 42 moves, so exhaustive search is impractical. This project uses a depth cutoff, a game-specific heuristic, center-first move ordering, and Alpha-Beta Pruning to choose moves efficiently.

## Algorithms and features

- Standard 6 x 7 NumPy board with gravity-based placement
- Formal `PLAYER`, `ACTIONS`, `RESULT`, `TERMINAL`, and `UTILITY` functions
- Horizontal, vertical, and both diagonal win detection
- Draw and invalid-move handling
- Four-cell-window heuristic with opponent-threat penalties and center control
- Ordinary depth-limited Minimax for comparison
- Minimax with Alpha-Beta Pruning and center-first move ordering
- Configurable search depth (default: 5)
- Interactive Matplotlib Human-v-Human game
- Interactive Human-v-AI game that displays the AI's selected move
- Winner/draw status and Reset button in both game modes
- Saved demonstrations, visualizations, experiment output, and automated checks

## Project structure

```text
.
├── game2.ipynb                 # Completed assignment with saved outputs
├── connect_four.py             # Game rules, heuristic, search, and GUI
├── environment.yml             # Reproducible Conda environment
├── tests/
│   └── test_connect_four.py    # Automated logic, search, callback, and reset tests
├── make_notebook.py            # Reproducibly generates the notebook source cells
├── .gitignore
└── README.md
```

## Requirements

- macOS (tested on Apple Silicon)
- Conda or Miniconda
- VS Code with the Python and Jupyter extensions, or JupyterLab
- Python 3.13 and the packages declared in `environment.yml`

## Installation with Conda

From Terminal:

```bash
cd /path/to/AdverasialSeachOptimization
```

Check whether the environment already exists:

```bash
conda env list
```

Create it when it does not exist:

```bash
conda env create -f environment.yml
```

Update it when it already exists:

```bash
conda env update -f environment.yml --prune
```

Activate and verify it:

```bash
conda activate adversarial
which python
python --version
conda env list
```

The verified environment in this submission used Python 3.13.18 at `/Users/keshab/.conda/envs/adversarial/bin/python`.

## Open and run in VS Code

1. Open this repository folder in VS Code.
2. Open `game2.ipynb`.
3. Click **Select Kernel** in the upper-right corner.
4. Choose **Python Environments**, then select the `adversarial` Conda environment.
5. Choose **Restart** and then **Run All**.

The notebook intentionally uses `%matplotlib widget` during normal interactive execution. Its committed outputs were produced with a temporary inline backend for automated validation, so static boards, plots, tables, and results are visible before a live kernel is started.

To use JupyterLab instead:

```bash
conda activate adversarial
jupyter lab
```

Open `game2.ipynb`, select **Python (adversarial)**, and run all cells.

## Play Human vs Human

Run through **Step 4 - Human vs Human**. Click anywhere inside a legal column to drop a piece. Red moves first and turns alternate automatically. The title reports the current turn, win, or draw. Click **Reset** to start a new game.

## Play Human vs AI

Run through **Step 6 - Human vs AI**. The human is Red and moves first. After each legal click, Yellow responds using Alpha-Beta search. The title shows the selected AI column. Click **Reset** to start over.

To change the AI search depth, edit the constructor in Step 6:

```python
game_hvai = ConnectFourGUI(mode="hvai", depth=5, human_player=RED)
```

Lower depths respond faster but see fewer moves ahead. Higher depths can make stronger tactical decisions but require more computation.

## Algorithm comparison

The notebook compares ordinary Minimax and Alpha-Beta on the same mid-game position at depths 3, 4, and 5. Both algorithms use identical terminal scores, cutoff heuristic, and move ordering.

| Depth | Algorithm | Time (s) | Nodes | Cutoffs | Move | Value |
|---:|---|---:|---:|---:|---:|---:|
| 3 | Minimax | 0.077581 | 400 | 0 | 5 | 254 |
| 3 | Alpha-Beta | 0.029109 | 162 | 20 | 5 | 254 |
| 4 | Minimax | 0.529810 | 2,626 | 0 | 5 | 100 |
| 4 | Alpha-Beta | 0.051312 | 335 | 124 | 5 | 100 |
| 5 | Minimax | 3.426126 | 17,637 | 0 | 3 | 354 |
| 5 | Alpha-Beta | 0.330907 | 1,813 | 286 | 3 | 354 |

In this recorded run, Alpha-Beta evaluated 1,813 nodes instead of 17,637 at depth 5, and the measured time ratio was 10.35x. Both methods selected the same move and value at every tested depth. These timings describe this specific machine and position; they are not a universal speedup claim.

## Tests

Activate the environment and run:

```bash
MPLBACKEND=Agg python -m unittest discover -s tests -v
```

The suite covers:

- Initial state and turn calculation
- Legal, illegal, and full-column moves
- Gravity placement
- Horizontal, vertical, and both diagonal wins
- Full-board draw detection
- Heuristic behavior
- Game-ending AI move selection
- Minimax/Alpha-Beta value and move equivalence
- Human-v-Human callback and reset
- Human-v-AI callback, response, and reset

Automated notebook execution can be repeated with:

```bash
CONNECT4_HEADLESS=1 jupyter execute game2.ipynb --inplace --timeout=300
```

The `CONNECT4_HEADLESS` flag is used only for automated execution. It does not replace the notebook's normal interactive widget behavior.

## Troubleshooting interactive widgets

- **Board appears but clicks do nothing:** Confirm the `adversarial` kernel is selected, restart it, and run all cells. The notebook must report an `ipympl` widget backend rather than the headless validation mode.
- **`Error displaying widget`:** Activate the environment and run `conda env update -f environment.yml --prune`, then restart VS Code or JupyterLab.
- **No Reset button:** Run the Human-v-Human or Human-v-AI cell again after the imports. Avoid repeatedly running only fragments of the notebook.
- **AI response is slow:** Reduce `depth=5` to `depth=4` or `depth=3`.
- **Wrong kernel in VS Code:** Use **Select Kernel > Python Environments** and choose the interpreter inside the `adversarial` environment.

## Repository

Public GitHub repository: <https://github.com/keshabbhattarai126/AdverasialSearchOptimization>
