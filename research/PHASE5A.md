# Phase 5A · English admissions topic suggestions

Run python demo/kia_campus.py from the branch root with Python 3.11+. No network,
API key, external data, package install or GPU is needed. Type annual tuition fee,
choose 1, then try Is the application fee refundable? and quit. All values are
fictional. Enter at a menu requests review locally. No staff notification is sent.

The router uses TF-IDF word and character features over 32 English phrases for
eight topic keys. Similarity and margin gates use a 30-question development set.
Scores are not calibrated probabilities. There is no generative model or neural
memory in this path. Confirmation is a user choice of a specific labeled topic.
The adapter resolves that topic against the authorized record history and returns
the verified value and source. The sample scope and demo handbook are fixtures.
Never derive approval or permissions from question text.

[First evaluation](https://github.com/Shubham142856/knowledge-intelligence-assistant/actions/runs/49796526583)
found a mixed refund and amount false suggestion. The original panel is now a
regression set. [Final run](https://github.com/Shubham142856/knowledge-intelligence-assistant/actions/runs/49796756201)
verified nine tests and checked both standalone and modular execution.

| Synthetic panel | Correct topic in menu | Correct single-option menu | Review cases offered a menu |
|---|---:|---:|---:|
| Original | 32/32 | 19/32 | 7/24 |
| Follow-up | 21/24 | 14/24 | 7/12 |

Menu coverage is not accuracy. On the original panel the stricter one-key
suggestion path correctly suggested 12/32, abstained on 20, and deferred all
24 review cases after the regression fix. The menu broadens coverage at a cost.
There is no independent real-user evaluation. Do not deploy for automatic answers.
Before an external pilot use a new independently labeled set of ambiguous requests,
measure wrong confirmations, and validate authenticated scope and complete history.

Run from research with python -m unittest -v test_guarded test_router,
python route_eval.py and python campus.py --evaluate.
