# TrialWeave

TrialWeave checks whether a registered speaker verification model can explain a set of displayed similarity scores. It allows the normalization to use a different offset and scale at each enrollment and test endpoint. Reusing endpoints across trials creates constraints that can rule out a candidate even when the reference cohort is hidden.

For each exclusion the solver returns balanced integer weights. A separate verifier checks the weighted scores using integer arithmetic. A surviving candidate is consistent with a relaxed score model. Its survival alone does not establish ownership, reuse or authorization.

## Quick start

Use a Python 3.10 environment outside the checkout. From the project root run

```sh
python -m pip install -r requirements.txt
python -B src/example.py
python -B scripts/check.py
python -B scripts/release_audit.py
```

The small example uses only constructed matrices and requires NumPy and SciPy. Its three lines give the response index, decision and compatible candidate indices.

```text
0 unique [0]
1 unique [1]
2 empty []
```

The test suite includes exact boundary cases, damaged evidence, clipping, missing observations, alternative input paths, calibration and grouped aggregation. Keep Python assertions enabled.

## Working with scores

```python
import sys
sys.path.insert(0, "src")
import numpy as np
from panel import inspect, decisions

eye = np.eye(4)
X = np.stack([0.4 * eye, -0.4 * eye])
Y = np.stack([eye, -eye, np.roll(eye, 1, axis=1)])
record = inspect(X, Y, step=0.1)
print(decisions(record["status"]))
print(record["w"][0, 1], record["margin"][0, 1])
```

Supply five-decimal raw cosines in `X[K,n,n]` and displayed scores on a known grid in `Y[M,n,n]`. Align both endpoint lists exactly. Each service returns one scalar per observed edge. All candidates share the same responses.

| Status | Meaning |
|---|---|
| −1 | Strict exclusion with an integer witness |
| +1 | Interior fit checked by substituting bounded gains and free offsets |
| 0 | Unresolved numerical or boundary case |

An unresolved candidate makes the panel unresolved. Otherwise the result is empty, unique or ambiguous. An empty set may indicate a missing candidate or a mismatch in the assumed channel. For known clipping at ±3, use `inspect(X, Y, step=0.1, cap=3.0)`. For a finite choice of audio paths, apply `panel.union` to their status arrays after each path has been tested on the whole panel.

## Reproduction

[Running the speech experiments](docs/RUNNING.md) explains input verification, local preparation, adaptation and aggregate evaluation. [Protocol](docs/PROTOCOL.md) gives the equations, sampling rules, calibration and additional conditions. [Sources](docs/SOURCES.md) lists the four corpora, three encoders, method references and optional dependencies.

| Directory | Contents |
|---|---|
| `src/` | Score solvers, independent verification, normalization, ranking controls, adaptation and trial selection |
| `experiments/` | Optional local feature construction and evaluation of complete panels |
| `configs/` | Source digests and speech dependencies |
| `tests/` | Synthetic numerical and distribution tests |
| `scripts/` | Test runner and offline source audit |
| `docs/` | Protocol, scope and external sources |

The primary evaluation driver covers two trial budgets and two residual strengths. Additional tests such as changes to microphone, clipping, gallery size and query selection have separate methods and recipes. The driver does not automate those full studies. There are no bundled empirical outputs or model checkpoints.

## Boundaries and data handling

The verifier assumes a fixed service, stable endpoint statistics, an accurate display contract and a valid bound on raw score discrepancies. Crossed cohort selection, an unmodeled codec or an unannounced display limit can invalidate a decision. Use only services and data you are authorized to evaluate.

Obtain speech and models separately under the terms of their providers. Keep source recordings, derived vectors, parameters and identifiers outside this checkout. See [SECURITY.md](SECURITY.md) for sensitive reports and [CONTRIBUTING.md](CONTRIBUTING.md) for reproducible issue reports.

## Citation and licensing

Cite *TrialWeave* as software, with the exact commit and repository address used. See [CITATION.cff](CITATION.cff). No project license has been specified. No rights to third-party data, dependencies or model weights are granted here.
