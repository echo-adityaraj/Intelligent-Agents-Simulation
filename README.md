
# Intelligent Agents Simulation

An academic project developed for the COMP4105 Designing Intelligent Agents module at the University of Nottingham.

This project investigates autonomous decision-making strategies within a grid-based simulation environment, comparing classical search algorithms, heuristic approaches and reinforcement learning under varying difficulty conditions.

## Implemented Agents

- Random baseline
- Breadth-First Search (BFS)
- A* Search
- Rule-Based Agent
- Expectimax Agent
- Q-Learning Agent
- Master Heuristic Agent

## Technologies

- Python
- Pygame
- Matplotlib
- Reinforcement Learning
- Search Algorithms

## Key Features

- Interactive graphical simulation
- Seven autonomous decision-making agents
- Four configurable difficulty levels
- Automated headless evaluation
- Score, steps and win-rate analysis
- CSV result export
- Performance comparison visualisations

## Installation

Open the project folder in VS Code and create a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the Simulation

```bash
python Pacman.py --gui --agent master --difficulty easy
```

Supported difficulty levels:

- Easy
- Normal
- Hard
- Expert

Other agents can be selected using the `--agent` argument.

## Run Automated Evaluation

```bash
python Pacman.py --eval --difficulties easy,normal,hard,expert --plots --episodes 3 --q-train-episodes 120 --train-q --q-table pacman_results/q_table.pkl --output-dir pacman_results
```

This evaluates seven agents across four difficulty levels, with three episodes per agent and difficulty, producing 84 evaluation episodes.

Generated results and visualisations are saved in the `pacman_results/` directory.

## Experimental Results

The repository includes `pacman_agent_results.csv`, containing 84 observations from the original exploratory evaluation.

The evaluation compares:

- Agent scores
- Number of steps
- Win rates
- Cumulative rewards
- Remaining objectives

Generate overall score and step comparison plots from the included results:

```bash
python generate_plots.py
```

## Limitations

The simulation uses simplified environmental dynamics and a limited number of evaluation episodes. Q-learning performance depends on state representation, reward design and training duration.

The experimental findings are specific to this simulation and should not be interpreted as general evidence of agent performance.

## Academic Context

Developed as part of the MSc Computer Science (Artificial Intelligence) programme at the University of Nottingham.

Module: COMP4105 Designing Intelligent Agents.

Author: Aditya Raj

This project is an educational simulation for studying intelligent-agent behaviour and is not affiliated with the original commercial game.
