"""Run repeated prediction splits and synthetic MDP sensitivity checks."""

from dataclasses import replace
from pathlib import Path

import pandas as pd

from .phase2 import evaluate_holdout, evaluate_stream
from .rl_support import DEFAULT_SCENARIO, evaluate, train
from .student_project import _features_and_target, load_data


SEEDS = range(42, 52)


def prediction_checks(X, y):
    holdouts = []
    streams = []
    for seed in SEEDS:
        holdout, _, _, _, _ = evaluate_holdout(X, y, seed)
        stream, _, _ = evaluate_stream(X, y, seed)
        holdouts.append(holdout.assign(seed=seed))
        streams.append(stream.assign(seed=seed))
    return pd.concat(holdouts), pd.concat(streams)


def paired_deltas(frame, method, reference):
    metrics = frame.reset_index(names="model").set_index(["model", "seed"])
    diff = metrics.loc[method] - metrics.loc[reference]
    return {"F1 delta": diff["F1"].mean(), "F1 wins": int((diff["F1"] > 0).sum()),
            "AUC delta": diff["ROC-AUC"].mean(), "AUC wins": int((diff["ROC-AUC"] > 0).sum())}


def rl_checks():
    nominal = DEFAULT_SCENARIO
    scenarios = {
        "Nominal": nominal,
        "One support session": replace(nominal, budget=1),
        "Three support sessions": replace(nominal, budget=3),
        "Higher support cost": replace(nominal, support_cost=0.35),
        "Weaker support effect": replace(nominal, progress=((0.15, 0.25), (0.25, 0.45), (0, 0))),
        "Greater benefit at high risk": replace(nominal, progress=((0.15, 0.75), (0.25, 0.45), (0, 0))),
    }
    nominal_q = train()
    rows = []
    for name, scenario in scenarios.items():
        reward = evaluate(scenario=scenario, q=nominal_q if scenario == nominal else None)[0]["Mean reward"]
        rows.append({
            "Scenario": name,
            "No support": reward["No support"],
            "Highest risk": reward["Highest risk first"],
            "Retrained Q": reward["Q-learning"],
            "Frozen nominal Q": (
                evaluate(scenario=scenario, q=nominal_q)[0]["Mean reward"]["Q-learning"]
                if scenario.budget == nominal.budget
                else float("nan")
            ),
        })
    return pd.DataFrame(rows).set_index("Scenario")


def main():
    X, y = _features_and_target(load_data(Path(__file__).resolve().parents[1] / "datasets/student-mat.csv"))
    holdouts, streams = prediction_checks(X, y)
    for title, frame in (("Repeated holdouts", holdouts), ("Repeated streams", streams)):
        print(title, "over seeds 42–51 (mean and sample SD)")
        print(frame.drop(columns="seed").groupby(level=0, sort=False).agg(["mean", "std"]).round(3))
        print()
    pairs = {
        "Reduced vs full GB": paired_deltas(holdouts, "Reduced Gradient Boosting", "Gradient Boosting"),
        "Stack vs GB": paired_deltas(holdouts, "Stacked ensemble", "Gradient Boosting"),
        "Stack vs RF": paired_deltas(holdouts, "Stacked ensemble", "Scratch Random Forest"),
        "Online vs frozen SGD": paired_deltas(streams, "Online SGD", "Frozen SGD"),
        "Online SGD vs frozen GB": paired_deltas(streams, "Online SGD", "Frozen Gradient Boosting"),
    }
    print("Paired prediction comparisons")
    print(pd.DataFrame.from_dict(pairs, orient="index").round(3).to_string())
    print("\nSynthetic RL sensitivity (mean return in 10,000 matched episodes per scenario)")
    print(rl_checks().round(3).to_string(na_rep="—"))


if __name__ == "__main__":
    main()
