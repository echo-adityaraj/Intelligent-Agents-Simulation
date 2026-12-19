#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import heapq
import math
import os
import pickle
import random
import statistics
from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Deque, Dict, Iterable, List, Optional, Sequence, Set, Tuple

Position = Tuple[int, int]
Action = str

ACTIONS: Dict[Action, Position] = {
    "UP": (0, -1),
    "DOWN": (0, 1),
    "LEFT": (-1, 0),
    "RIGHT": (1, 0),
    "STOP": (0, 0),
}
MOVE_ACTIONS: Tuple[Action, ...] = ("UP", "DOWN", "LEFT", "RIGHT")
ACTION_LIST: Tuple[Action, ...] = ("UP", "DOWN", "LEFT", "RIGHT", "STOP")
OPPOSITE: Dict[Action, Action] = {
    "UP": "DOWN",
    "DOWN": "UP",
    "LEFT": "RIGHT",
    "RIGHT": "LEFT",
    "STOP": "STOP",
}

DEFAULT_LEVEL = [
    "#####################",
    "#.........#.........#",
    "#.###.###.#.###.###.#",
    "#o#.....#...#.....#o#",
    "#.###.#.#####.#.###.#",
    "#.....#...P...#.....#",
    "#####.### # ###.#####",
    "#.......#G G#.......#",
    "#.###.#.#####.#.###.#",
    "#o..#.#.......#.#..o#",
    "###.#.#.#####.#.#.###",
    "#.....#...#...#.....#",
    "#.#######.#.#######.#",
    "#...................#",
    "#####################",
]

GHOST_COLORS = [
    (230, 40, 55),
    (245, 135, 210),
    (40, 220, 220),
    (245, 150, 35),
]


@dataclass(frozen=True)
class Difficulty:
    name: str = "normal"
    ghost_speed: float = 1.0
    aggressiveness: float = 0.75
    power_prob: float = 0.035
    frightened_duration: int = 35
    max_steps: int = 700


DIFFICULTIES: Dict[str, Difficulty] = {
    "easy": Difficulty("easy", ghost_speed=0.65, aggressiveness=0.45, power_prob=0.060, frightened_duration=45, max_steps=750),
    "normal": Difficulty("normal", ghost_speed=1.00, aggressiveness=0.75, power_prob=0.035, frightened_duration=35, max_steps=700),
    "hard": Difficulty("hard", ghost_speed=1.20, aggressiveness=0.88, power_prob=0.020, frightened_duration=28, max_steps=650),
    "expert": Difficulty("expert", ghost_speed=1.45, aggressiveness=0.95, power_prob=0.012, frightened_duration=22, max_steps=600),
}


@dataclass
class StepResult:
    reward: float
    done: bool
    win: bool
    info: Dict[str, float]


class LRUCache:
    """Small LRU cache used for pathfinding helpers."""

    def __init__(self, capacity: int = 512):
        self.capacity = capacity
        self._data: OrderedDict = OrderedDict()

    def get(self, key, default=None):
        if key not in self._data:
            return default
        value = self._data.pop(key)
        self._data[key] = value
        return value

    def put(self, key, value) -> None:
        if key in self._data:
            self._data.pop(key)
        elif len(self._data) >= self.capacity:
            self._data.popitem(last=False)
        self._data[key] = value


class Level:
    """Immutable grid geometry with cached shortest-path distances."""

    def __init__(self, rows: Sequence[str]):
        self.rows = [row.rstrip("\n") for row in rows]
        self.height = len(self.rows)
        self.width = max(len(row) for row in self.rows)
        self.walls: Set[Position] = set()
        self.base_food: Set[Position] = set()
        self.base_powers: Set[Position] = set()
        self.pacman_start: Position = (1, 1)
        self.ghost_starts: List[Position] = []

        for y, row in enumerate(self.rows):
            for x in range(self.width):
                ch = row[x] if x < len(row) else "#"
                if ch == "#":
                    self.walls.add((x, y))
                elif ch == ".":
                    self.base_food.add((x, y))
                elif ch in ("o", "O"):
                    self.base_powers.add((x, y))
                elif ch == "P":
                    self.pacman_start = (x, y)
                elif ch == "G":
                    self.ghost_starts.append((x, y))

        if not self.ghost_starts:
            self.ghost_starts = [(self.width // 2, self.height // 2)]

        self._distance_cache = LRUCache(capacity=1024)
        self._neighbors_cache: Dict[Position, Tuple[Position, ...]] = {}

    def in_bounds(self, pos: Position) -> bool:
        x, y = pos
        return 0 <= x < self.width and 0 <= y < self.height

    def passable(self, pos: Position) -> bool:
        return self.in_bounds(pos) and pos not in self.walls

    def neighbors(self, pos: Position) -> Tuple[Position, ...]:
        cached = self._neighbors_cache.get(pos)
        if cached is not None:
            return cached
        out: List[Position] = []
        for dx, dy in ACTIONS.values():
            if dx == 0 and dy == 0:
                continue
            nxt = (pos[0] + dx, pos[1] + dy)
            if self.passable(nxt):
                out.append(nxt)
        self._neighbors_cache[pos] = tuple(out)
        return self._neighbors_cache[pos]

    def all_distances_from(self, start: Position) -> Dict[Position, int]:
        cached = self._distance_cache.get(start)
        if cached is not None:
            return cached
        distances: Dict[Position, int] = {start: 0}
        q: Deque[Position] = deque([start])
        while q:
            cur = q.popleft()
            for nxt in self.neighbors(cur):
                if nxt not in distances:
                    distances[nxt] = distances[cur] + 1
                    q.append(nxt)
        self._distance_cache.put(start, distances)
        return distances

    def distance(self, a: Position, b: Position, default: int = 9999) -> int:
        if a == b:
            return 0
        return self.all_distances_from(a).get(b, default)


class GameState:
    """Mutable episode state. Copy is intentionally lightweight for planning agents."""

    def __init__(
        self,
        level: Level,
        difficulty: Difficulty,
        seed: Optional[int] = None,
    ):
        self.level = level
        self.difficulty = difficulty
        self.rng = random.Random(seed)
        self.reset(seed=seed)

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.rng.seed(seed)
        self.pacman: Position = self.level.pacman_start
        self.ghosts: List[Position] = list(self.level.ghost_starts)
        self.ghost_spawn: List[Position] = list(self.level.ghost_starts)
        self.ghost_last_actions: List[Action] = ["STOP" for _ in self.ghosts]
        self.food: Set[Position] = set()
        self.powers: Set[Position] = set(self.level.base_powers)
        self.score = 0
        self.steps = 0
        self.done = False
        self.win = False
        self.frightened_timer = 0
        self.ghost_move_credit = 0.0

        for pos in self.level.base_food:
            if self.rng.random() < self.difficulty.power_prob:
                self.powers.add(pos)
            else:
                self.food.add(pos)

    def copy(self) -> "GameState":
        clone = object.__new__(GameState)
        clone.level = self.level
        clone.difficulty = self.difficulty
        clone.rng = random.Random()
        clone.rng.setstate(self.rng.getstate())
        clone.pacman = self.pacman
        clone.ghosts = list(self.ghosts)
        clone.ghost_spawn = list(self.ghost_spawn)
        clone.ghost_last_actions = list(self.ghost_last_actions)
        clone.food = set(self.food)
        clone.powers = set(self.powers)
        clone.score = self.score
        clone.steps = self.steps
        clone.done = self.done
        clone.win = self.win
        clone.frightened_timer = self.frightened_timer
        clone.ghost_move_credit = self.ghost_move_credit
        return clone

    def is_frightened(self) -> bool:
        return self.frightened_timer > 0

    def next_position(self, pos: Position, action: Action) -> Position:
        dx, dy = ACTIONS[action]
        nxt = (pos[0] + dx, pos[1] + dy)
        return nxt if self.level.passable(nxt) else pos

    def action_from_to(self, a: Position, b: Position) -> Action:
        dx, dy = b[0] - a[0], b[1] - a[1]
        for action, delta in ACTIONS.items():
            if delta == (dx, dy):
                return action
        return "STOP"

    def legal_actions(self, pos: Optional[Position] = None, include_stop: bool = True) -> List[Action]:
        if pos is None:
            pos = self.pacman
        actions: List[Action] = []
        for action, (dx, dy) in ACTIONS.items():
            if action == "STOP" and not include_stop:
                continue
            nxt = (pos[0] + dx, pos[1] + dy)
            if action == "STOP" or self.level.passable(nxt):
                actions.append(action)
        return actions

    def ghost_danger_positions(self, radius: int = 1) -> Set[Position]:
        if self.is_frightened():
            return set()
        danger: Set[Position] = set(self.ghosts)
        if radius <= 0:
            return danger
        for ghost in self.ghosts:
            q = deque([(ghost, 0)])
            seen = {ghost}
            while q:
                cur, d = q.popleft()
                if d >= radius:
                    continue
                for nxt in self.level.neighbors(cur):
                    if nxt not in seen:
                        seen.add(nxt)
                        danger.add(nxt)
                        q.append((nxt, d + 1))
        return danger

    def nearest_target(self, targets: Iterable[Position], start: Optional[Position] = None) -> Tuple[Optional[Position], int]:
        if start is None:
            start = self.pacman
        best_target = None
        best_dist = 9999
        for target in targets:
            d = self.level.distance(start, target)
            if d < best_dist:
                best_target, best_dist = target, d
        return best_target, best_dist

    def _resolve_collision(self) -> float:
        reward = 0.0
        for i, ghost in enumerate(list(self.ghosts)):
            if ghost == self.pacman:
                if self.is_frightened():
                    reward += 200.0
                    self.score += 200
                    self.ghosts[i] = self.ghost_spawn[i % len(self.ghost_spawn)]
                    self.ghost_last_actions[i] = "STOP"
                else:
                    reward -= 500.0
                    self.score -= 500
                    self.done = True
                    self.win = False
        return reward

    def _move_one_ghost(self, idx: int) -> None:
        ghost = self.ghosts[idx]
        legal = self.legal_actions(ghost, include_stop=False)
        if not legal:
            return

        # Avoid jittering backward unless there is no other choice.
        last = self.ghost_last_actions[idx]
        non_reverse = [a for a in legal if a != OPPOSITE.get(last, "STOP")]
        candidates = non_reverse if non_reverse else legal

        frightened = self.is_frightened()
        choose_directed = frightened or (self.rng.random() < self.difficulty.aggressiveness)

        if choose_directed:
            scored: List[Tuple[float, Action]] = []
            for action in candidates:
                nxt = self.next_position(ghost, action)
                dist = self.level.distance(nxt, self.pacman)
                # Normal ghosts chase; frightened ghosts run away. Random jitter prevents ties looking robotic.
                value = dist if frightened else -dist
                value += self.rng.uniform(-0.15, 0.15)
                scored.append((value, action))
            action = max(scored, key=lambda item: item[0])[1]
        else:
            action = self.rng.choice(candidates)

        self.ghosts[idx] = self.next_position(ghost, action)
        self.ghost_last_actions[idx] = action

    def _move_ghosts(self) -> None:
        self.ghost_move_credit += max(0.0, self.difficulty.ghost_speed)
        moves_to_take = int(self.ghost_move_credit)
        self.ghost_move_credit -= moves_to_take
        # Safety cap prevents runaway ghost movement if a very high speed is configured.
        moves_to_take = min(moves_to_take, 3)
        for _ in range(moves_to_take):
            for idx in range(len(self.ghosts)):
                self._move_one_ghost(idx)
            self._resolve_collision()
            if self.done:
                return

    def step(self, action: Action) -> StepResult:
        if self.done:
            return StepResult(0.0, True, self.win, {"score": self.score})

        self.steps += 1
        reward = -1.0  # time pressure encourages shorter, cleaner solutions

        if action not in self.legal_actions(self.pacman, include_stop=True):
            action = "STOP"

        self.pacman = self.next_position(self.pacman, action)
        reward += self._resolve_collision()
        if self.done:
            return StepResult(reward, self.done, self.win, {"score": self.score})

        if self.pacman in self.food:
            self.food.remove(self.pacman)
            self.score += 10
            reward += 10.0
        if self.pacman in self.powers:
            self.powers.remove(self.pacman)
            self.score += 50
            reward += 50.0
            self.frightened_timer = self.difficulty.frightened_duration

        self._move_ghosts()
        if self.done:
            return StepResult(reward, self.done, self.win, {"score": self.score})

        if self.frightened_timer > 0:
            self.frightened_timer -= 1

        if not self.food and not self.powers:
            self.done = True
            self.win = True
            self.score += 1000
            reward += 1000.0
        elif self.steps >= self.difficulty.max_steps:
            self.done = True
            self.win = False
            reward -= 100.0

        return StepResult(reward, self.done, self.win, {"score": self.score})


# ---------------------------------------------------------------------------
# Pathfinding helpers
# ---------------------------------------------------------------------------


def manhattan(a: Position, b: Position) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def safe_nonstop_actions(state: GameState) -> List[Action]:
    actions = state.legal_actions(include_stop=False)
    return actions or ["STOP"]


def bfs_first_action(
    state: GameState,
    targets: Iterable[Position],
    forbidden: Optional[Set[Position]] = None,
    start: Optional[Position] = None,
    max_expansions: int = 5000,
) -> Action:
    targets = set(targets)
    if not targets:
        return "STOP"
    if start is None:
        start = state.pacman
    forbidden = forbidden or set()
    if start in targets:
        return "STOP"

    q: Deque[Position] = deque([start])
    parent: Dict[Position, Tuple[Optional[Position], Optional[Action]]] = {start: (None, None)}
    expansions = 0

    while q and expansions < max_expansions:
        cur = q.popleft()
        expansions += 1
        for action in MOVE_ACTIONS:
            nxt = state.next_position(cur, action)
            if nxt == cur or nxt in parent or nxt in forbidden:
                continue
            parent[nxt] = (cur, action)
            if nxt in targets:
                # Reconstruct only the first move.
                node = nxt
                first = action
                while parent[node][0] != start:
                    prev, prev_action = parent[node]
                    if prev is None or prev_action is None:
                        break
                    node = prev
                    first = prev_action
                return first
            q.append(nxt)
    return "STOP"


def astar_first_action(
    state: GameState,
    target: Optional[Position],
    forbidden: Optional[Set[Position]] = None,
    start: Optional[Position] = None,
    max_expansions: int = 2500,
) -> Action:
    if target is None:
        return "STOP"
    if start is None:
        start = state.pacman
    if start == target:
        return "STOP"
    forbidden = forbidden or set()

    heap: List[Tuple[float, int, Position, Action]] = []
    counter = 0
    heapq.heappush(heap, (manhattan(start, target), counter, start, "STOP"))
    best_g: Dict[Position, int] = {start: 0}
    expansions = 0

    while heap and expansions < max_expansions:
        _, _, cur, first_action = heapq.heappop(heap)
        expansions += 1
        if cur == target:
            return first_action
        for action in MOVE_ACTIONS:
            nxt = state.next_position(cur, action)
            if nxt == cur or nxt in forbidden:
                continue
            new_g = best_g[cur] + 1
            if new_g < best_g.get(nxt, 999999):
                best_g[nxt] = new_g
                first = action if cur == start else first_action
                counter += 1
                f = new_g + manhattan(nxt, target)
                heapq.heappush(heap, (f, counter, nxt, first))
    return "STOP"


def nearest_food_or_power(state: GameState) -> Tuple[Optional[Position], int]:
    return state.nearest_target(state.food | state.powers)


def min_ghost_distance(state: GameState, pos: Optional[Position] = None) -> int:
    if pos is None:
        pos = state.pacman
    if not state.ghosts:
        return 9999
    return min(state.level.distance(pos, ghost) for ghost in state.ghosts)


# ---------------------------------------------------------------------------
# Agent implementations
# ---------------------------------------------------------------------------


class BaseAgent:
    name = "base"

    def choose_action(self, state: GameState) -> Action:
        raise NotImplementedError

    def reset_episode(self) -> None:
        pass

    def observe(self, reward: float, next_state: GameState, done: bool) -> None:
        pass


class RandomAgent(BaseAgent):
    name = "random"

    def choose_action(self, state: GameState) -> Action:
        return random.choice(safe_nonstop_actions(state))


class BFSAgent(BaseAgent):
    name = "bfs"

    def choose_action(self, state: GameState) -> Action:
        forbidden = state.ghost_danger_positions(radius=1)
        targets = state.food | state.powers
        action = bfs_first_action(state, targets, forbidden=forbidden)
        if action != "STOP":
            return action
        # Fallback: choose the legal move that maximizes distance from nearby ghosts.
        return max(safe_nonstop_actions(state), key=lambda a: min_ghost_distance(state, state.next_position(state.pacman, a)))


class AStarAgent(BaseAgent):
    name = "astar"

    def choose_action(self, state: GameState) -> Action:
        forbidden = state.ghost_danger_positions(radius=1)
        all_targets = state.food | state.powers
        if not all_targets:
            return "STOP"

        danger = min_ghost_distance(state) <= 5 and not state.is_frightened()
        candidate_targets = list(all_targets)
        # Prefer power pellets when danger is close enough.
        if danger and state.powers:
            candidate_targets = list(state.powers)

        target = min(candidate_targets, key=lambda t: state.level.distance(state.pacman, t) + (0 if t in state.powers else 3 if danger else 0))
        action = astar_first_action(state, target, forbidden=forbidden)
        if action != "STOP":
            return action
        return bfs_first_action(state, all_targets, forbidden=set())


class RuleBasedAgent(BaseAgent):
    name = "rule"

    def choose_action(self, state: GameState) -> Action:
        actions = safe_nonstop_actions(state)
        best_action = actions[0]
        best_score = -10**9
        danger_now = min_ghost_distance(state) <= 5 and not state.is_frightened()

        for action in actions:
            nxt = state.next_position(state.pacman, action)
            score = 0.0

            if nxt in state.food:
                score += 35
            if nxt in state.powers:
                score += 100 if danger_now else 55

            ghost_d = min_ghost_distance(state, nxt)
            if state.is_frightened():
                score += max(0, 80 - 8 * ghost_d)
            else:
                if ghost_d == 0:
                    score -= 10000
                elif ghost_d == 1:
                    score -= 750
                elif ghost_d == 2:
                    score -= 160
                else:
                    score += min(ghost_d, 8) * 10

            food_target, food_d = state.nearest_target(state.food | state.powers, start=nxt)
            if food_target is not None:
                score -= 2.2 * food_d

            if danger_now and state.powers:
                _, power_d = state.nearest_target(state.powers, start=nxt)
                score -= 4.0 * power_d

            # Slight preference for corridors with more exits.
            score += 1.5 * len(state.level.neighbors(nxt))
            if score > best_score:
                best_score = score
                best_action = action
        return best_action


class ExpectimaxAgent(BaseAgent):
    name = "expectimax"

    def __init__(self, depth: int = 2, samples: int = 3):
        self.depth = depth
        self.samples = samples

    def choose_action(self, state: GameState) -> Action:
        actions = safe_nonstop_actions(state)
        best_action = actions[0]
        best_value = -float("inf")
        for action in actions:
            total = 0.0
            # Sample stochastic ghost outcomes. This is much faster than enumerating every joint ghost action.
            for sample in range(self.samples):
                nxt = state.copy()
                # Perturb the RNG stream differently for each sampled chance branch.
                nxt.rng.random()
                result = nxt.step(action)
                total += result.reward + 0.92 * self._value(nxt, self.depth - 1)
            value = total / max(1, self.samples)
            if value > best_value:
                best_value = value
                best_action = action
        return best_action

    def _value(self, state: GameState, depth: int) -> float:
        if state.done or depth <= 0:
            return evaluation_function(state)
        actions = safe_nonstop_actions(state)
        best = -float("inf")
        for action in actions:
            branch_total = 0.0
            for _ in range(self.samples):
                nxt = state.copy()
                result = nxt.step(action)
                branch_total += result.reward + 0.92 * self._value(nxt, depth - 1)
            best = max(best, branch_total / max(1, self.samples))
        return best


class QLearningAgent(BaseAgent):
    name = "qlearning"

    def __init__(
        self,
        alpha: float = 0.18,
        gamma: float = 0.92,
        epsilon: float = 0.08,
        epsilon_min: float = 0.02,
        epsilon_decay: float = 0.995,
    ):
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.q: Dict[Tuple, Dict[Action, float]] = defaultdict(lambda: {a: 0.0 for a in ACTION_LIST})
        self.last_state_key: Optional[Tuple] = None
        self.last_action: Optional[Action] = None
        self.training = True

    def encode(self, state: GameState) -> Tuple:
        px, py = state.pacman
        food_target, food_d = nearest_food_or_power(state)
        if food_target is None:
            food_dir = (0, 0)
            food_bucket = 0
        else:
            food_dir = (sign(food_target[0] - px), sign(food_target[1] - py))
            food_bucket = bucket_distance(food_d)

        ghost = min(state.ghosts, key=lambda g: state.level.distance(state.pacman, g)) if state.ghosts else state.pacman
        ghost_d = state.level.distance(state.pacman, ghost)
        ghost_dir = (sign(ghost[0] - px), sign(ghost[1] - py))
        ghost_bucket = bucket_distance(ghost_d)

        legal_mask = tuple(1 if a in state.legal_actions(include_stop=False) else 0 for a in MOVE_ACTIONS)
        immediate_danger = tuple(
            1 if (not state.is_frightened() and state.next_position(state.pacman, a) in state.ghost_danger_positions(radius=0)) else 0
            for a in MOVE_ACTIONS
        )
        return (
            food_dir,
            food_bucket,
            ghost_dir,
            ghost_bucket,
            1 if state.is_frightened() else 0,
            min(len(state.food) // 10, 9),
            legal_mask,
            immediate_danger,
        )

    def choose_action(self, state: GameState) -> Action:
        legal = safe_nonstop_actions(state)
        key = self.encode(state)
        self.last_state_key = key

        if self.training and random.random() < self.epsilon:
            action = random.choice(legal)
        else:
            row = self.q[key]
            action = max(legal, key=lambda a: row.get(a, 0.0))
        self.last_action = action
        return action

    def observe(self, reward: float, next_state: GameState, done: bool) -> None:
        if not self.training or self.last_state_key is None or self.last_action is None:
            return
        row = self.q[self.last_state_key]
        old_q = row[self.last_action]
        if done:
            target = reward
        else:
            next_key = self.encode(next_state)
            legal_next = safe_nonstop_actions(next_state)
            target = reward + self.gamma * max(self.q[next_key][a] for a in legal_next)
        row[self.last_action] = old_q + self.alpha * (target - old_q)

    def reset_episode(self) -> None:
        self.last_state_key = None
        self.last_action = None
        if self.training:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path: Path) -> None:
        serializable = {key: dict(values) for key, values in self.q.items()}
        with path.open("wb") as f:
            pickle.dump(serializable, f)

    def load(self, path: Path) -> None:
        with path.open("rb") as f:
            data = pickle.load(f)
        self.q = defaultdict(lambda: {a: 0.0 for a in ACTION_LIST})
        for key, values in data.items():
            self.q[key].update(values)


class MasterHeuristicAgent(BaseAgent):
    name = "master"

    def __init__(self):
        self.recent_positions: Deque[Position] = deque(maxlen=16)

    def reset_episode(self) -> None:
        self.recent_positions.clear()

    def choose_action(self, state: GameState) -> Action:
        actions = safe_nonstop_actions(state)
        best_action = actions[0]
        best_score = -float("inf")
        self.recent_positions.append(state.pacman)

        for action in actions:
            nxt = state.next_position(state.pacman, action)
            score = self._evaluate_candidate(state, nxt, action)
            if score > best_score:
                best_score = score
                best_action = action
        return best_action

    def _evaluate_candidate(self, state: GameState, nxt: Position, action: Action) -> float:
        value = 0.0
        danger = not state.is_frightened()
        ghost_d = min_ghost_distance(state, nxt)
        food_targets = state.food | state.powers

        # Immediate rewards.
        if nxt in state.food:
            value += 70.0
        if nxt in state.powers:
            value += 180.0 if danger and ghost_d <= 7 else 95.0

        # Food pressure.
        _, food_d = state.nearest_target(food_targets, start=nxt)
        if food_d < 9999:
            value -= 4.0 * food_d
            value += 24.0 / (food_d + 1)

        # Power pellets become more valuable when ghosts are close.
        if state.powers:
            _, power_d = state.nearest_target(state.powers, start=nxt)
            threat_multiplier = max(1.0, 8.0 - ghost_d) if danger else 0.5
            value += threat_multiplier * (18.0 / (power_d + 1))
            value -= (2.0 if danger else 0.25) * power_d

        # Ghost handling.
        if state.is_frightened():
            value += max(0.0, 140.0 - 18.0 * ghost_d)
        else:
            if ghost_d == 0:
                value -= 100000.0
            elif ghost_d == 1:
                value -= 3000.0
            elif ghost_d == 2:
                value -= 700.0
            elif ghost_d == 3:
                value -= 140.0
            else:
                value += min(ghost_d, 10) * 12.0

        # More exits usually means better escape potential.
        exits = len(state.level.neighbors(nxt))
        value += exits * 8.0

        # Avoid tiny loops and immediate backtracking.
        value -= 18.0 * self.recent_positions.count(nxt)

        # Prefer central lanes a little; it reduces dead-end trapping.
        cx, cy = state.level.width / 2, state.level.height / 2
        value -= 0.18 * (abs(nxt[0] - cx) + abs(nxt[1] - cy))

        # One-step lookahead with a cheap deterministic reward approximation.
        value += 0.25 * evaluation_function_after_position(state, nxt)
        return value


# ---------------------------------------------------------------------------
# Evaluation functions
# ---------------------------------------------------------------------------


def sign(value: int) -> int:
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def bucket_distance(d: int) -> int:
    if d <= 1:
        return 0
    if d <= 3:
        return 1
    if d <= 6:
        return 2
    if d <= 10:
        return 3
    return 4


def evaluation_function(state: GameState) -> float:
    if state.done and state.win:
        return 100000.0 + state.score
    if state.done and not state.win:
        return -100000.0 + state.score

    value = float(state.score)
    value -= 12.0 * len(state.food)
    value -= 18.0 * len(state.powers)

    _, food_d = nearest_food_or_power(state)
    if food_d < 9999:
        value -= 4.0 * food_d
        value += 30.0 / (food_d + 1)

    ghost_d = min_ghost_distance(state)
    if state.is_frightened():
        value += max(0.0, 180.0 - 12.0 * ghost_d)
    else:
        if ghost_d <= 1:
            value -= 4000.0
        elif ghost_d == 2:
            value -= 700.0
        elif ghost_d == 3:
            value -= 180.0
        else:
            value += min(ghost_d, 10) * 9.0

    if state.powers and not state.is_frightened() and ghost_d <= 7:
        _, power_d = state.nearest_target(state.powers)
        value -= 6.0 * power_d

    return value


def evaluation_function_after_position(state: GameState, pos: Position) -> float:
    value = 0.0
    if pos in state.food:
        value += 10.0
    if pos in state.powers:
        value += 50.0
    if not state.is_frightened():
        gd = min(state.level.distance(pos, g) for g in state.ghosts) if state.ghosts else 9999
        value += min(gd, 8) * 4.0
    _, fd = state.nearest_target(state.food | state.powers, start=pos)
    if fd < 9999:
        value -= fd
    return value


AGENT_FACTORY = {
    "random": RandomAgent,
    "bfs": BFSAgent,
    "astar": AStarAgent,
    "rule": RuleBasedAgent,
    "expectimax": ExpectimaxAgent,
    "qlearning": QLearningAgent,
    "master": MasterHeuristicAgent,
}


# ---------------------------------------------------------------------------
# Experiment execution
# ---------------------------------------------------------------------------


def make_agent(name: str, args: Optional[argparse.Namespace] = None) -> BaseAgent:
    name = name.lower()
    if name == "expectimax":
        depth = getattr(args, "expectimax_depth", 2) if args is not None else 2
        samples = getattr(args, "expectimax_samples", 3) if args is not None else 3
        return ExpectimaxAgent(depth=depth, samples=samples)
    if name == "qlearning":
        eps = getattr(args, "q_epsilon", 0.08) if args is not None else 0.08
        alpha = getattr(args, "q_alpha", 0.18) if args is not None else 0.18
        gamma = getattr(args, "q_gamma", 0.92) if args is not None else 0.92
        return QLearningAgent(alpha=alpha, gamma=gamma, epsilon=eps)
    if name not in AGENT_FACTORY:
        raise ValueError(f"Unknown agent '{name}'. Choose from: {', '.join(AGENT_FACTORY)}")
    return AGENT_FACTORY[name]()


def run_episode(
    agent: BaseAgent,
    difficulty: Difficulty,
    level: Level,
    seed: Optional[int] = None,
    render_callback=None,
) -> Dict[str, float]:
    env = GameState(level, difficulty, seed=seed)
    agent.reset_episode()
    total_reward = 0.0

    while not env.done:
        action = agent.choose_action(env)
        result = env.step(action)
        agent.observe(result.reward, env, result.done)
        total_reward += result.reward
        if render_callback is not None:
            render_callback(env, agent.name)

    return {
        "score": float(env.score),
        "reward": float(total_reward),
        "steps": float(env.steps),
        "win": 1.0 if env.win else 0.0,
        "remaining_food": float(len(env.food) + len(env.powers)),
    }


def train_q_agent(
    agent: QLearningAgent,
    difficulty: Difficulty,
    level: Level,
    episodes: int,
    seed: int = 1000,
    quiet: bool = False,
) -> QLearningAgent:
    agent.training = True
    for ep in range(episodes):
        run_episode(agent, difficulty, level, seed=seed + ep)
        if not quiet and episodes >= 10 and (ep + 1) % max(1, episodes // 10) == 0:
            print(f"Q-learning training: {ep + 1}/{episodes} episodes, epsilon={agent.epsilon:.3f}")
    agent.training = False
    agent.epsilon = 0.0
    return agent


def evaluate_agents(args: argparse.Namespace) -> None:
    level = Level(load_level(args.level_file) if args.level_file else DEFAULT_LEVEL)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "pacman_agent_results.csv"

    selected_agents = parse_csv_list(args.agents) or list(AGENT_FACTORY.keys())
    selected_difficulties = parse_csv_list(args.difficulties) or ["easy", "normal", "hard"]

    rows: List[Dict[str, object]] = []

    for diff_name in selected_difficulties:
        difficulty = difficulty_from_args(args, fallback=DIFFICULTIES.get(diff_name, DIFFICULTIES["normal"]), force_name=diff_name)
        print(f"\n=== Difficulty: {difficulty.name} ===")

        trained_q: Optional[QLearningAgent] = None
        if "qlearning" in selected_agents:
            trained_q = QLearningAgent(alpha=args.q_alpha, gamma=args.q_gamma, epsilon=args.q_epsilon)
            q_path = Path(args.q_table)
            if args.q_table and q_path.exists() and not args.train_q:
                trained_q.load(q_path)
                trained_q.training = False
                trained_q.epsilon = 0.0
                print(f"Loaded Q-table from {q_path}")
            else:
                train_q_agent(trained_q, difficulty, level, episodes=args.q_train_episodes, seed=args.seed + 50000, quiet=args.quiet)
                if args.q_table:
                    trained_q.save(q_path)
                    print(f"Saved Q-table to {q_path}")

        for agent_name in selected_agents:
            agent = trained_q if agent_name == "qlearning" and trained_q is not None else make_agent(agent_name, args)
            if isinstance(agent, QLearningAgent):
                agent.training = False
                agent.epsilon = 0.0
            print(f"Running {agent_name} for {args.episodes} episodes...")
            episode_metrics: List[Dict[str, float]] = []
            for ep in range(args.episodes):
                metrics = run_episode(agent, difficulty, level, seed=args.seed + ep + 1000 * len(rows))
                episode_metrics.append(metrics)
                row = {
                    "difficulty": difficulty.name,
                    "agent": agent_name,
                    "episode": ep + 1,
                    **metrics,
                }
                rows.append(row)

            mean_score = statistics.mean(m["score"] for m in episode_metrics)
            win_rate = statistics.mean(m["win"] for m in episode_metrics)
            mean_steps = statistics.mean(m["steps"] for m in episode_metrics)
            print(f"  mean score={mean_score:.1f}, win rate={win_rate:.2%}, mean survival={mean_steps:.1f} steps")

    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["difficulty", "agent", "episode", "score", "reward", "steps", "win", "remaining_food"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved results to: {csv_path}")

    if args.plots:
        make_plots(rows, output_dir)


def make_plots(rows: List[Dict[str, object]], output_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed; skipping plots. Install with: python -m pip install matplotlib")
        return

    if not rows:
        return

    # Group by difficulty, then agent.
    difficulties = sorted({str(r["difficulty"]) for r in rows})
    agents = sorted({str(r["agent"]) for r in rows})

    for metric in ("score", "steps"):
        for difficulty in difficulties:
            grouped = [[float(r[metric]) for r in rows if r["difficulty"] == difficulty and r["agent"] == agent] for agent in agents]
            plt.figure(figsize=(11, 5))
            plt.boxplot(grouped, tick_labels=agents, showmeans=True)
            plt.title(f"{metric.title()} distribution - {difficulty}")
            plt.ylabel(metric.title())
            plt.xticks(rotation=35, ha="right")
            plt.tight_layout()
            path = output_dir / f"{metric}_boxplot_{difficulty}.png"
            plt.savefig(path, dpi=150)
            plt.close()
            print(f"Saved plot: {path}")

    for difficulty in difficulties:
        rates = []
        for agent in agents:
            wins = [float(r["win"]) for r in rows if r["difficulty"] == difficulty and r["agent"] == agent]
            rates.append(statistics.mean(wins) if wins else 0.0)
        plt.figure(figsize=(10, 5))
        plt.bar(agents, rates)
        plt.title(f"Win rate - {difficulty}")
        plt.ylabel("Win rate")
        plt.ylim(0, 1)
        plt.xticks(rotation=35, ha="right")
        plt.tight_layout()
        path = output_dir / f"win_rate_{difficulty}.png"
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"Saved plot: {path}")


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------


def run_gui(args: argparse.Namespace) -> None:
    try:
        import pygame
    except ImportError as exc:
        raise SystemExit("pygame is required for GUI mode. Install it with: python -m pip install pygame") from exc

    level = Level(load_level(args.level_file) if args.level_file else DEFAULT_LEVEL)
    difficulty = difficulty_from_args(args, fallback=DIFFICULTIES[args.difficulty], force_name=args.difficulty)
    env = GameState(level, difficulty, seed=args.seed)

    agent = make_agent(args.agent, args)
    if isinstance(agent, QLearningAgent):
        q_path = Path(args.q_table)
        if q_path.exists() and not args.train_q:
            agent.load(q_path)
            agent.training = False
            agent.epsilon = 0.0
            print(f"Loaded Q-table from {q_path}")
        elif args.train_q:
            print("Training Q-learning agent before GUI run...")
            train_q_agent(agent, difficulty, level, episodes=args.q_train_episodes, seed=args.seed + 20000, quiet=args.quiet)
            if args.q_table:
                agent.save(q_path)
                print(f"Saved Q-table to {q_path}")
        else:
            print("Q-learning GUI run is using online learning from scratch. Add --train-q for stronger play.")
            agent.training = True

    # On macOS the title bar, Retina scaling, and font metrics can make a
    # content-sized Pygame window appear slightly clipped at the bottom.  The GUI
    # now uses a fixed logical window size and clamps the tile size so the maze
    # and dashboard always fit inside the visible content area.
    os.environ.setdefault("SDL_VIDEO_CENTERED", "1")
    pygame.init()

    window_w = max(640, int(args.window_width))
    window_h = max(520, int(args.window_height))
    min_dashboard_h = 118

    # Treat --tile as the requested maximum tile size. If the requested tile is
    # too large for the fixed window, shrink it while keeping the window size the
    # same on every OS.
    tile_limit_w = max(8, window_w // level.width)
    tile_limit_h = max(8, (window_h - min_dashboard_h) // level.height)
    tile = max(12, min(int(args.tile), tile_limit_w, tile_limit_h))

    grid_w = level.width * tile
    grid_h = level.height * tile
    window_w = max(window_w, grid_w)
    window_h = max(window_h, grid_h + min_dashboard_h)
    dashboard_h = window_h - grid_h

    screen = pygame.display.set_mode((window_w, window_h))
    pygame.display.set_caption("Grid Pac-Man Intelligent Agents")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("arial", max(14, tile // 2))
    big_font = pygame.font.SysFont("arial", max(18, int(tile * 0.75)), bold=True)

    paused = False
    manual_action = "STOP"
    episode = 1
    last_action = "STOP"
    episode_scores: List[int] = []

    def switch_agent(new_name: str) -> None:
        nonlocal agent
        agent = make_agent(new_name, args)
        print(f"Switched to agent: {new_name}")

    def switch_difficulty(new_name: str) -> None:
        nonlocal difficulty, manual_action, episode
        if new_name not in DIFFICULTIES:
            return
        difficulty = difficulty_from_args(args, fallback=DIFFICULTIES[new_name], force_name=new_name)
        env.difficulty = difficulty
        episode += 1
        env.reset(seed=args.seed + episode)
        agent.reset_episode()
        manual_action = "STOP"
        print(f"Switched to difficulty: {new_name}")

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_r:
                    env.reset(seed=args.seed + episode)
                    agent.reset_episode()
                elif event.key == pygame.K_UP:
                    manual_action = "UP"
                elif event.key == pygame.K_DOWN:
                    manual_action = "DOWN"
                elif event.key == pygame.K_LEFT:
                    manual_action = "LEFT"
                elif event.key == pygame.K_RIGHT:
                    manual_action = "RIGHT"
                elif event.key in (pygame.K_1, pygame.K_KP1):
                    switch_agent("random")
                elif event.key in (pygame.K_2, pygame.K_KP2):
                    switch_agent("bfs")
                elif event.key in (pygame.K_3, pygame.K_KP3):
                    switch_agent("astar")
                elif event.key in (pygame.K_4, pygame.K_KP4):
                    switch_agent("rule")
                elif event.key in (pygame.K_5, pygame.K_KP5):
                    switch_agent("expectimax")
                elif event.key in (pygame.K_6, pygame.K_KP6):
                    switch_agent("qlearning")
                elif event.key in (pygame.K_7, pygame.K_KP7):
                    switch_agent("master")
                elif event.key == pygame.K_e:
                    switch_difficulty("easy")
                elif event.key == pygame.K_n:
                    switch_difficulty("normal")
                elif event.key == pygame.K_h:
                    switch_difficulty("hard")
                elif event.key == pygame.K_x:
                    switch_difficulty("expert")

        if not paused:
            if args.human:
                action = manual_action
            else:
                action = agent.choose_action(env)
            last_action = action
            result = env.step(action)
            agent.observe(result.reward, env, result.done)

            if env.done:
                episode_scores.append(env.score)
                draw(screen, env, tile, dashboard_h, font, big_font, agent.name, difficulty, paused, episode, last_action, episode_scores)
                pygame.display.flip()
                pygame.time.wait(args.reset_delay_ms)
                episode += 1
                env.reset(seed=args.seed + episode)
                agent.reset_episode()
                manual_action = "STOP"

        draw(screen, env, tile, dashboard_h, font, big_font, agent.name if not args.human else "human", difficulty, paused, episode, last_action, episode_scores)
        pygame.display.flip()
        clock.tick(args.fps)

    pygame.quit()


def draw(screen, state: GameState, tile: int, dashboard_h: int, font, big_font, agent_name: str, difficulty: Difficulty, paused: bool, episode: int, last_action: str, episode_scores: Sequence[int]) -> None:
    import pygame

    bg = (8, 9, 16)
    wall = (30, 45, 110)
    wall_edge = (70, 100, 210)
    food_color = (245, 220, 165)
    power_color = (255, 180, 80)
    pac_color = (255, 222, 45)
    frightened_color = (55, 115, 255)
    text_color = (235, 238, 245)

    screen_w, screen_h = screen.get_size()
    grid_w = state.level.width * tile
    grid_h = state.level.height * tile
    maze_x = max(0, (screen_w - grid_w) // 2)
    maze_y = 0
    screen.fill(bg)

    # Maze.
    for y in range(state.level.height):
        for x in range(state.level.width):
            rect = pygame.Rect(maze_x + x * tile, maze_y + y * tile, tile, tile)
            if (x, y) in state.level.walls:
                pygame.draw.rect(screen, wall, rect)
                pygame.draw.rect(screen, wall_edge, rect, max(1, tile // 14))

    # Pellets.
    for x, y in state.food:
        pygame.draw.circle(screen, food_color, (maze_x + x * tile + tile // 2, maze_y + y * tile + tile // 2), max(2, tile // 9))
    for x, y in state.powers:
        pygame.draw.circle(screen, power_color, (maze_x + x * tile + tile // 2, maze_y + y * tile + tile // 2), max(4, tile // 4))

    # Pac-Man with small mouth indicator.
    px, py = state.pacman
    center = (maze_x + px * tile + tile // 2, maze_y + py * tile + tile // 2)
    pygame.draw.circle(screen, pac_color, center, max(5, int(tile * 0.42)))
    pygame.draw.circle(screen, (20, 20, 20), (center[0] + tile // 7, center[1] - tile // 8), max(1, tile // 15))

    # Ghosts.
    for idx, (gx, gy) in enumerate(state.ghosts):
        color = frightened_color if state.is_frightened() else GHOST_COLORS[idx % len(GHOST_COLORS)]
        cx, cy = maze_x + gx * tile + tile // 2, maze_y + gy * tile + tile // 2
        body = pygame.Rect(maze_x + gx * tile + tile // 5, maze_y + gy * tile + tile // 5, int(tile * 0.6), int(tile * 0.65))
        pygame.draw.ellipse(screen, color, body)
        pygame.draw.rect(screen, color, pygame.Rect(body.x, body.y + body.h // 2, body.w, body.h // 2))
        eye_r = max(1, tile // 12)
        pygame.draw.circle(screen, (255, 255, 255), (cx - tile // 8, cy - tile // 10), eye_r)
        pygame.draw.circle(screen, (255, 255, 255), (cx + tile // 8, cy - tile // 10), eye_r)

    # Dashboard.
    dash_y = min(screen_h - dashboard_h, grid_h)
    dash_rect = pygame.Rect(0, dash_y, screen_w, screen_h - dash_y)
    pygame.draw.rect(screen, (17, 19, 30), dash_rect)
    pygame.draw.line(screen, (75, 80, 110), (0, dash_rect.y), (screen_w, dash_rect.y), 2)

    status = "PAUSED" if paused else ("FRIGHTENED" if state.is_frightened() else "RUNNING")
    avg_score = statistics.mean(episode_scores[-10:]) if episode_scores else 0.0
    line1 = f"Agent: {agent_name} | Difficulty: {difficulty.name} | Episode: {episode} | Status: {status}"
    line2 = f"Score: {state.score} | Steps: {state.steps}/{difficulty.max_steps} | Food left: {len(state.food) + len(state.powers)} | Last action: {last_action} | Avg last 10: {avg_score:.1f}"
    line3 = "Keys: Space pause | R reset | 1 Random 2 BFS 3 A* 4 Rule 5 Expectimax 6 Q 7 Master | E/N/H/X Difficulty | Esc quit"
    y = dash_rect.y + 10
    screen.blit(big_font.render(line1, True, text_color), (12, y))
    y += big_font.get_linesize() + 4
    screen.blit(font.render(line2, True, text_color), (12, y))
    y += font.get_linesize() + 4
    screen.blit(font.render(line3, True, (180, 185, 205)), (12, y))


# ---------------------------------------------------------------------------
# CLI and utilities
# ---------------------------------------------------------------------------


def parse_csv_list(text: str) -> List[str]:
    if not text:
        return []
    return [part.strip().lower() for part in text.split(",") if part.strip()]


def load_level(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        rows = [line.rstrip("\n") for line in f if line.strip("\n")]
    if not rows:
        raise ValueError(f"Level file is empty: {path}")
    return rows


def difficulty_from_args(args: argparse.Namespace, fallback: Difficulty, force_name: Optional[str] = None) -> Difficulty:
    difficulty = fallback
    name = force_name or fallback.name
    if args.ghost_speed is not None:
        difficulty = replace(difficulty, ghost_speed=args.ghost_speed)
    if args.aggressiveness is not None:
        difficulty = replace(difficulty, aggressiveness=args.aggressiveness)
    if args.power_prob is not None:
        difficulty = replace(difficulty, power_prob=args.power_prob)
    if args.frightened_duration is not None:
        difficulty = replace(difficulty, frightened_duration=args.frightened_duration)
    if args.max_steps is not None:
        difficulty = replace(difficulty, max_steps=args.max_steps)
    return replace(difficulty, name=name)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Grid-based Pac-Man intelligent agent comparison environment")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--gui", action="store_true", help="Run the Pygame visual GUI")
    mode.add_argument("--eval", action="store_true", help="Run headless comparative evaluation")

    parser.add_argument("--agent", default="master", choices=list(AGENT_FACTORY.keys()), help="Agent to run in GUI mode")
    parser.add_argument("--agents", default="random,bfs,astar,rule,expectimax,qlearning,master", help="Comma-separated agents for evaluation")
    parser.add_argument("--difficulty", default="normal", choices=list(DIFFICULTIES.keys()), help="Difficulty preset for GUI")
    parser.add_argument("--difficulties", default="easy,normal,hard", help="Comma-separated difficulties for evaluation")
    parser.add_argument("--episodes", type=int, default=25, help="Episodes per agent/difficulty in evaluation")
    parser.add_argument("--seed", type=int, default=7, help="Random seed")
    parser.add_argument("--level-file", default="", help="Optional text level file")
    parser.add_argument("--output-dir", default="pacman_results", help="Output directory for CSV and plots")
    parser.add_argument("--plots", action="store_true", help="Generate matplotlib boxplots and win-rate plots after evaluation")
    parser.add_argument("--quiet", action="store_true", help="Reduce progress output")

    # Difficulty controls.
    parser.add_argument("--ghost-speed", type=float, default=None, help="Override ghost speed; 1.0 means about one ghost move per Pac-Man step")
    parser.add_argument("--aggressiveness", type=float, default=None, help="Override ghost chase probability from 0 to 1")
    parser.add_argument("--power-prob", type=float, default=None, help="Override chance that a normal pellet becomes a power pellet")
    parser.add_argument("--frightened-duration", type=int, default=None, help="Override frightened ghost duration in steps")
    parser.add_argument("--max-steps", type=int, default=None, help="Override max steps per episode")

    # GUI controls.
    parser.add_argument("--human", action="store_true", help="Use keyboard control instead of an agent in GUI mode")
    parser.add_argument("--fps", type=int, default=10, help="GUI frames/steps per second")
    parser.add_argument("--tile", type=int, default=30, help="Requested maximum GUI tile size in pixels; it is auto-clamped to fit the fixed window")
    parser.add_argument("--window-width", type=int, default=900, help="Fixed GUI window width in pixels")
    parser.add_argument("--window-height", type=int, default=620, help="Fixed GUI window height in pixels")
    parser.add_argument("--reset-delay-ms", type=int, default=850, help="Pause before resetting after terminal state")

    # Planning and RL controls.
    parser.add_argument("--expectimax-depth", type=int, default=2, help="Expectimax search depth")
    parser.add_argument("--expectimax-samples", type=int, default=3, help="Sampled chance outcomes per expectimax branch")
    parser.add_argument("--train-q", action="store_true", help="Train Q-learning before GUI/evaluation use")
    parser.add_argument("--q-train-episodes", type=int, default=500, help="Q-learning training episodes")
    parser.add_argument("--q-table", default="q_table.pkl", help="Path for saving/loading Q-table")
    parser.add_argument("--q-alpha", type=float, default=0.18, help="Q-learning alpha")
    parser.add_argument("--q-gamma", type=float, default=0.92, help="Q-learning gamma")
    parser.add_argument("--q-epsilon", type=float, default=0.12, help="Q-learning initial epsilon")

    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    random.seed(args.seed)

    if args.eval:
        evaluate_agents(args)
    else:
        # Default is GUI because the project request asks for GUI mode.
        run_gui(args)


if __name__ == "__main__":
    main()
