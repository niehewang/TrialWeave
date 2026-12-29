"""Small deterministic example using constructed matrices only."""

import numpy as np
from panel import inspect, decisions


def example():
    eye = np.eye(4)
    X = np.stack((0.4 * eye, -0.4 * eye))
    Y = np.stack((eye, -eye, np.roll(eye, 1, axis=1)))
    evidence = inspect(X, Y, step=0.1)
    np.testing.assert_array_equal(evidence["status"], [[1, -1], [-1, 1], [-1, -1]])
    return evidence


if __name__ == "__main__":
    proof = example()
    for i, event in enumerate(decisions(proof["status"])):
        print(i, event["state"], event["compatible"])
