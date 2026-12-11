## Start Here — Course Project

This repo contains the starter code and tests for the Foundations of AI project.

### Project Instructions

Please read the Phase 1 project guides before coding:

> /docs/Phase1_Instructions.md
>
> /docs/Phase1_Instructions_FAQs.md

### Install dependencies
We highly suggest using the same python verison/environment you used for pacman projects to avoid compatibility issues.

```bash
pip install -r requirements.txt
```

### To verify your work

```bash
pytest tests/test_phase1_public.py
```

## Phase 2 experiments

From the repository root, run `python -m student_project.phase2` in an
environment with the dependencies from `requirements.txt`. The runner uses all
395 rows in `datasets/student-mat.csv`. It predicts whether the final grade is
below 10 and excludes all three grade columns from the predictors.

### Feature selection and stacking

The 30% stratified holdout uses seed 42. Within the remaining 70%, five stratified
folds select the encoded feature fraction by mean F1 and produce out-of-fold base
predictions for the stacker. Preprocessing, feature importance ranking, and base
models are fitted independently within each fold. The stacker's logistic
regression uses three probability inputs from Gradient Boosting, the scratch
Random Forest, and logistic regression. For the holdout, base models and the
feature ranking are refit using all training rows.

| Holdout model | F1 | ROC-AUC |
| --- | ---: | ---: |
| Gradient Boosting | 0.424 | 0.679 |
| Scratch Random Forest | 0.400 | 0.686 |
| Logistic Regression | 0.406 | 0.643 |
| Reduced Gradient Boosting | 0.508 | 0.677 |
| Stacked ensemble | 0.364 | 0.686 |

Retaining 25% of encoded features gave the highest mean cross-validation F1
(0.465, compared with 0.418 at 50% and 0.433 at 75%). On the holdout, the
14-feature Gradient Boosting model gained 0.084 F1 with a 0.002 drop in
ROC-AUC. The stack's ROC-AUC rounded to the same value as the scratch forest,
while its F1 fell below all three base learners. This run shows no clear gain
from stacking.

### Online learning

A separate seeded simulation starts with 118 labeled rows and distributes the
rest across five stratified batches. The encoder is fitted on the initial rows.
Before each update, the online logistic-loss SGD model predicts the current
batch. Its frozen comparator starts from the same fitted SGD model and receives
zero batch updates. Frozen Gradient Boosting is a comparison against the Phase 1
approach. Aggregate metrics pool predictions made before each batch update.

| Stream model | F1 | ROC-AUC |
| --- | ---: | ---: |
| Frozen Gradient Boosting | 0.434 | 0.669 |
| Frozen SGD | 0.000 | 0.503 |
| Online SGD | 0.358 | 0.534 |

Updating SGD improved its F1 in four of five batches over frozen SGD. Frozen
Gradient Boosting still scored higher overall. The batches are simulated from a
randomized static dataset, so the results do not establish how the models would
handle changes over a real school year. These are single-seed comparisons.

### References

- Cortez, P. (2008). [Student Performance](https://doi.org/10.24432/C5TG7T).
  UCI Machine Learning Repository.

### Synthetic reinforcement learning example

Run `python -m student_project.rl_support`. This separate teaching simulation
uses hand-set transition probabilities, with no empirical estimate of tutoring
effects. The original prediction experiments still use the full dataset.

An episode lasts four weeks and starts with two students, one high risk and one
moderate risk, with two support sessions available. The state tracks time,
remaining budget, and both risk levels. Each week the policy can wait or use a
session on one eligible student. Risk can fall one level per week. In high-risk
states, the probability of progress is 0.15 without support and 0.40 with it.
At moderate risk the probabilities are 0.25 and 0.85. Ready is absorbing.
A support session costs 0.10 reward and each student who is ready at the end
earns one reward unit.

Tabular Q-learning trains on 40,000 episodes with seed 42, learning rate 0.05,
undiscounted return, and epsilon decreasing from 0.25 toward 0.05. All policies
use the same 10,000 separate evaluation draws generated with seed 2026.

| Policy | Mean reward | Mean ready students | Mean sessions |
| --- | ---: | ---: | ---: |
| No support | 0.862 | 0.862 | 0.000 |
| Highest risk first | 0.972 | 1.172 | 2.000 |
| Q-learning | 1.227 | 1.361 | 1.350 |

The learned policy waits in the opening state. In this synthetic environment,
it can reserve scarce sessions for states where support produces more
progress. These local rewards have no leaderboard interpretation.

### Repeated runs and sensitivity checks

Run `python -m student_project.robustness` from the project root. Seeds 42–51
repeat both the stratified prediction holdout and the simulated stream. Feature
selection and stacking are re-fit using only the training portion of each
split. The script prints descriptive means, sample standard deviations and
paired win counts. Splits reuse the same 395 students, so wins are descriptive.

For the synthetic MDP, the sensitivity check varies budget, support cost and
the probability of progress with support. It compares retrained policies on
10,000 matched evaluation episodes per scenario and tests the frozen nominal
policy under cost and transition shifts at its original budget. Holding out
evaluation draws prevents training episodes from entering the results.

The [official CS5100 challenge](https://cs5100-rl-server.vercel.app/instructions)
uses a different cohort environment. An official run requires a standalone
Python Agent, valid resource levels within the round budget, and a student ID
submission on the correct track. See the course brief for the score thresholds.
The results in this repository are local and do not claim leaderboard credit.
