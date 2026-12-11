"""Synthetic student-support MDP and tabular Q-learning experiment."""

from dataclasses import dataclass

import numpy as np
import pandas as pd


WEEKS = 4
BUDGET = 2
READY = 2
SUPPORT_COST = 0.10
# Rows are risk levels (high, moderate, ready). Columns are no support/support.
PROGRESS_PROBABILITY = ((0.15, 0.40), (0.25, 0.85), (0.0, 0.0))
@dataclass(frozen=True)
class Scenario:
    budget: int = BUDGET
    support_cost: float = SUPPORT_COST
    progress: tuple = PROGRESS_PROBABILITY

    @property
    def initial_state(self):
        return WEEKS, self.budget, 0, 1


DEFAULT_SCENARIO = Scenario()


def actions(state):
    _, budget, *levels = state
    return [0] + [i for i, level in enumerate(levels, start=1) if budget and level < READY]


def transition(state, action, draws, scenario=DEFAULT_SCENARIO):
    """Advance one week. Action 0 waits, and 1 or 2 supports a student."""
    weeks, budget, *levels = state
    next_levels = tuple(
        level + int(draw < scenario.progress[level][int(action == student)])
        for student, (level, draw) in enumerate(zip(levels, draws), start=1)
    )
    spent = int(action != 0)
    next_state = (weeks - 1, budget - spent, *next_levels)
    ready = next_levels.count(READY) if weeks == 1 else 0
    return next_state, ready - scenario.support_cost * spent


def greedy_action(state, q):
    return max(actions(state), key=lambda action: q.get((state, action), 0.0))


def train(episodes=40_000, seed=42, scenario=DEFAULT_SCENARIO):
    rng = np.random.default_rng(seed)
    q = {}
    for episode in range(episodes):
        state = scenario.initial_state
        epsilon = 0.25 - 0.20 * episode / episodes
        while state[0]:
            action = (
                int(rng.choice(actions(state)))
                if rng.random() < epsilon
                else greedy_action(state, q)
            )
            next_state, reward = transition(state, action, rng.random(2), scenario)
            continuation = (
                max(q.get((next_state, a), 0.0) for a in actions(next_state))
                if next_state[0]
                else 0.0
            )
            old = q.get((state, action), 0.0)
            q[state, action] = old + 0.05 * (reward + continuation - old)
            state = next_state
    return q


def highest_risk(state):
    eligible = actions(state)[1:]
    return min(eligible, key=lambda student: state[student + 1], default=0)


@dataclass
class Episode:
    reward: float
    ready: int
    sessions: int


def roll_out(policy, draws, scenario=DEFAULT_SCENARIO):
    state = scenario.initial_state
    total = 0.0
    for week in draws:
        state, reward = transition(state, policy(state), week, scenario)
        total += reward
    return Episode(total, state[2:].count(READY), scenario.budget - state[1])


def evaluate(episodes=10_000, seed=2026, scenario=DEFAULT_SCENARIO, q=None):
    if q is None:
        q = train(scenario=scenario)
    draws = np.random.default_rng(seed).random((episodes, WEEKS, 2))
    rows = {}
    for name, policy in {
        "No support": lambda state: 0,
        "Highest risk first": highest_risk,
        "Q-learning": lambda state: greedy_action(state, q),
    }.items():
        outcomes = [roll_out(policy, episode, scenario) for episode in draws]
        rows[name] = {
            "Mean reward": np.mean([episode.reward for episode in outcomes]),
            "Mean ready students": np.mean([episode.ready for episode in outcomes]),
            "Mean sessions": np.mean([episode.sessions for episode in outcomes]),
        }
    return pd.DataFrame.from_dict(rows, orient="index"), greedy_action(scenario.initial_state, q)


def main():
    results, opening_action = evaluate()
    print("Synthetic MDP: 10,000 matched evaluation episodes")
    print(results.to_string(float_format="{:.3f}".format))
    labels = {0: "wait", 1: "support the initially high-risk student",
              2: "support the initially moderate-risk student"}
    print("Q-learning opening action:", labels[opening_action])


if __name__ == "__main__":
    main()
