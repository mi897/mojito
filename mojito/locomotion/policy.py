"""A small feed-forward policy in NumPy (no PyTorch needed: work package 7's first learner is evolution strategies).

    hidden_1 = tanh(observation W0 + b0),  hidden_2 = tanh(hidden_1 W1 + b1),  action = tanh(hidden_2 W2 + b2)

with every weight matrix shaped (inputs, outputs) as in `mojito/learning`. The last layer starts at zero, so an untrained
policy outputs a zero action, which is exactly the scripted trot (`env.LocomotionEnv`): training starts from the baseline.
The parameters are also reachable as one flat vector (`parameters`, `set_parameters`), which is what the optimiser perturbs.

A policy also records what its actions mean: `action_mode` and `ik` of `env.EnvConfig`, saved in the weight file. The same 12
numbers are foot offsets on the scripted trot in one mode and absolute foot positions in the other, so running a policy in
the wrong environment gives nonsense without any error; `rollout.rollout` refuses it. Files without these keys are older than
the absolute mode: residual, closed-form IK. Files with 47 inputs are older than the attitude set point (the observation's
last two values, env.py): `load` gives them two more inputs with zero weights, so they act as they did and ignore it.
"""
from __future__ import annotations

import numpy as np

INPUTS_WITHOUT_ATTITUDE, ATTITUDE_INPUTS = 47, 2  # the observation before the attitude set point, and what it added


class MLPPolicy:
    def __init__(self, n_inputs: int, n_outputs: int, hidden=(64, 64), seed: int = 0, action_mode: str = "residual",
                 ik: str = "analytic"):
        self.action_mode, self.ik = action_mode, ik
        rng = np.random.default_rng(seed)
        sizes = [n_inputs, *hidden, n_outputs]
        # He-style scale for the hidden layers; zero for the last, so the first action is zero
        self.weights = [rng.normal(0.0, np.sqrt(1.0 / size_in), (size_in, size_out)) for size_in, size_out in zip(sizes[:-1], sizes[1:])]
        self.weights[-1] = np.zeros_like(self.weights[-1])
        self.biases = [np.zeros(size_out) for size_out in sizes[1:]]

    def act(self, observation) -> np.ndarray:
        """Action in [-1, 1] for one observation (n_inputs,)."""
        activations = np.asarray(observation, float)
        for weight, bias in zip(self.weights, self.biases):
            activations = np.tanh(activations @ weight + bias)
        return activations

    @property
    def n_parameters(self) -> int:
        return sum(weight.size + bias.size for weight, bias in zip(self.weights, self.biases))

    def parameters(self) -> np.ndarray:
        """All weights and biases as one vector, layer by layer (weights then biases), row-major."""
        return np.concatenate([np.concatenate([weight.ravel(), bias]) for weight, bias in zip(self.weights, self.biases)])

    def set_parameters(self, vector) -> None:
        """Inverse of `parameters`."""
        vector = np.asarray(vector, float)
        if vector.size != self.n_parameters:
            raise ValueError(f"expected {self.n_parameters} parameters, got {vector.size}")
        start = 0
        for layer, (weight, bias) in enumerate(zip(self.weights, self.biases)):
            self.weights[layer] = vector[start:start + weight.size].reshape(weight.shape).copy()
            start += weight.size
            self.biases[layer] = vector[start:start + bias.size].copy()
            start += bias.size

    def save(self, path) -> None:
        np.savez(path, **{f"W{i}": weight for i, weight in enumerate(self.weights)}, **{f"b{i}": bias for i, bias in enumerate(self.biases)},
                 action_mode=self.action_mode, ik=self.ik)

    @classmethod
    def load(cls, path) -> "MLPPolicy":
        with np.load(path) as archive:
            n_layers = len([key for key in archive.files if key.startswith("W")])
            weights = [archive[f"W{i}"] for i in range(n_layers)]
            biases = [archive[f"b{i}"] for i in range(n_layers)]
            meaning = {key: str(archive[key]) for key in ("action_mode", "ik") if key in archive.files}
        if weights[0].shape[0] == INPUTS_WITHOUT_ATTITUDE:
            weights[0] = np.vstack([weights[0], np.zeros((ATTITUDE_INPUTS, weights[0].shape[1]))])
        policy = cls(weights[0].shape[0], weights[-1].shape[1], hidden=tuple(weight.shape[1] for weight in weights[:-1]), **meaning)
        policy.weights, policy.biases = weights, biases
        return policy
