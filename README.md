# Pac-Man Intelligent Agents (Single-File Project)

This project contains a grid-based Pac-Man environment with multiple AI agents, GUI play, and headless evaluation tools.

Main implementation: `Pacman.py`

## Features

- GUI mode using Pygame
- Headless evaluation mode across multiple agents and difficulties
- Agent comparison metrics (score, steps, win rate)
- Plot generation for experiment results
- Per-agent CSV export for reporting

## Implemented Agents

- random
- bfs
- astar
- rule
- expectimax
- qlearning
- master

## Requirements

Install dependencies from `requirements.txt`:

```bash
python -m pip install -r requirements.txt
```

Pinned versions currently used:

- pygame==2.6.1
- matplotlib==3.10.9

## Quick Start (Step-by-Step)

1. Go to project folder:

```bash
cd /Users/adityaraj/Desktop/20804661_Pacman_Code
```

2. Create virtual environment (first time only):

```bash
python3 -m venv .venv
```

3. Activate virtual environment:

```bash
source .venv/bin/activate
```

4. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

5. Run the game:

```bash
python Pacman.py
```

## Run (GUI)

```bash
python Pacman.py
```

Supported difficulties:

- easy
- normal
- hard
- expert

Set difficulty at launch:

```bash
python Pacman.py --gui --difficulty easy
python Pacman.py --gui --difficulty hard
python Pacman.py --gui --difficulty expert
```

In-GUI controls for difficulty (live switch):

- `E` -> easy
- `N` -> normal
- `H` -> hard
- `X` -> expert

Optional examples:

```bash
python Pacman.py --gui --agent master --difficulty normal
python Pacman.py --gui --agent expectimax --difficulty hard
```

## Run Evaluation + Plots

```bash
python Pacman.py --eval --plots --episodes 8 --q-train-episodes 120 --output-dir .
```

Evaluate all four difficulties explicitly:

```bash
python Pacman.py --eval --difficulties easy,normal,hard,expert --plots --episodes 8 --q-train-episodes 120 --output-dir .
```

This produces:

- `pacman_agent_results.csv`
- difficulty-wise plot files (score/steps boxplots and win-rate charts)

## Existing Output Artifacts in This Workspace

### Overall comparison plots

- `boxplot_score.png`
- `boxplot_steps.png`
- `plot_Score.png`
- `plot_Steps.png`

### Difficulty-wise plots

- `score_boxplot_easy.png`
- `score_boxplot_normal.png`
- `score_boxplot_hard.png`
- `steps_boxplot_easy.png`
- `steps_boxplot_normal.png`
- `steps_boxplot_hard.png`
- `win_rate_easy.png`
- `win_rate_normal.png`
- `win_rate_hard.png`

### Result CSV files

- `pacman_agent_results.csv`
- `results_astar.csv`
- `results_bfs.csv`
- `results_expectimax.csv`
- `results_master.csv`
- `results_qlearning.csv`
- `results_random.csv`
- `results_rule.csv`

## Notes

- `output.log` exists as an empty placeholder log file.
- `q_table.pkl` stores the Q-learning table.
