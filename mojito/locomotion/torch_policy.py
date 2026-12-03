"""The locomotion policy in PyTorch, for gradient training (PPO, `ppo.py`) on a GPU or the CPU.

The deterministic part is the same network as `policy.MLPPolicy`:

    hidden_1 = tanh(observation W0 + b0),  hidden_2 = tanh(hidden_1 W1 + b1),  mean_action = tanh(hidden_2 W2 + b2)

with the same initial weights for the same seed (it is built from an `MLPPolicy`), the same flat `parameters` order and the
same `.npz` keys (`W0.., b0..`, W shaped (inputs, outputs)), so a policy trained here loads in `MLPPolicy.load` and runs
without PyTorch. `tests/locomotion/test_torch_policy.py` checks the two agree.

For training it is a Gaussian policy: action ~ Normal(mean_action, exp(log_std)), with one learnable `log_std` per action.
The environment clips the action to [-1, 1]. `log_std` is saved as an extra `log_std` key, which `MLPPolicy.load` ignores.
"""
from __future__ import annotations

import numpy as np

try:
    import torch
except ImportError as error:  # pragma: no cover
    raise ImportError("mojito.locomotion.torch_policy needs PyTorch: ./scripts/setup.sh --torch") from error

from .policy import MLPPolicy


def resolve_device(device: str = "auto") -> "torch.device":
    """'auto' is CUDA when `torch.cuda.is_available()`, else the CPU; 'cuda' without a GPU raises."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("device 'cuda' asked for, but torch.cuda.is_available() is False")
    return torch.device(device)


def mlp_forward(observations, weights, biases):
    """tanh MLP on a batch (..., n_inputs) -> (..., n_outputs): every layer tanh(x W + b), the output layer too."""
    activations = observations
    for weight, bias in zip(weights, biases):
        activations = torch.tanh(activations @ weight + bias)
    return activations


class TorchMLPPolicy(torch.nn.Module):
    """`MLPPolicy` in PyTorch, plus a learnable `log_std` for sampling. Torch's own `parameters()` (what the optimiser
    updates) is kept; the flat NumPy vector of `MLPPolicy.parameters` is `flat_parameters` / `set_flat_parameters`."""

    def __init__(self, n_inputs: int, n_outputs: int, hidden=(64, 64), seed: int = 0, device: str = "auto",
                 initial_log_std: float = -1.0, dtype=torch.float32, action_mode: str = "residual", ik: str = "analytic"):
        super().__init__()
        self.action_mode, self.ik = action_mode, ik  # what the actions mean (policy.py)
        self.device = resolve_device(device)
        self.dtype = dtype
        reference = MLPPolicy(n_inputs, n_outputs, hidden=hidden, seed=seed)
        self.weights = torch.nn.ParameterList([torch.nn.Parameter(torch.tensor(weight, dtype=dtype)) for weight in reference.weights])
        self.biases = torch.nn.ParameterList([torch.nn.Parameter(torch.tensor(bias, dtype=dtype)) for bias in reference.biases])
        self.log_std = torch.nn.Parameter(torch.full((n_outputs,), float(initial_log_std), dtype=dtype))
        self.to(self.device)

    # ----- the network -----
    def mean_action(self, observations: "torch.Tensor") -> "torch.Tensor":
        """(..., n_inputs) tensor -> (..., n_outputs) mean action in [-1, 1]."""
        return mlp_forward(observations, self.weights, self.biases)

    def distribution(self, observations: "torch.Tensor") -> "torch.distributions.Normal":
        return torch.distributions.Normal(self.mean_action(observations), self.log_std.exp().expand(observations.shape[:-1] + self.log_std.shape))

    def as_tensor(self, array) -> "torch.Tensor":
        return torch.as_tensor(np.asarray(array), dtype=self.dtype, device=self.device)

    @torch.no_grad()
    def act(self, observation) -> np.ndarray:
        """Deterministic action (the mean) for one observation (n_inputs,) or a batch, NumPy in and out, as `MLPPolicy.act`."""
        return self.mean_action(self.as_tensor(observation)).cpu().numpy().astype(float)

    # ----- the same flat vector and file layout as MLPPolicy -----
    @property
    def n_parameters(self) -> int:
        return sum(weight.numel() + bias.numel() for weight, bias in zip(self.weights, self.biases))

    def flat_parameters(self) -> np.ndarray:
        """Weights and biases as one NumPy vector, in `MLPPolicy.parameters` order (`log_std` is not in it)."""
        return self.to_numpy().parameters()

    @torch.no_grad()
    def set_flat_parameters(self, vector) -> None:
        reference = self.to_numpy()
        reference.set_parameters(vector)
        for layer, (weight, bias) in enumerate(zip(reference.weights, reference.biases)):
            self.weights[layer].copy_(self.as_tensor(weight))
            self.biases[layer].copy_(self.as_tensor(bias))

    def to_numpy(self) -> MLPPolicy:
        """An `MLPPolicy` with these weights (float64), for evaluation without PyTorch."""
        weights = [weight.detach().cpu().double().numpy() for weight in self.weights]
        policy = MLPPolicy(weights[0].shape[0], weights[-1].shape[1], hidden=tuple(weight.shape[1] for weight in weights[:-1]),
                           action_mode=self.action_mode, ik=self.ik)
        policy.weights = weights
        policy.biases = [bias.detach().cpu().double().numpy() for bias in self.biases]
        return policy

    @classmethod
    def from_numpy(cls, policy: MLPPolicy, device: str = "auto", initial_log_std: float = -1.0, dtype=torch.float32) -> "TorchMLPPolicy":
        hidden = tuple(weight.shape[1] for weight in policy.weights[:-1])
        result = cls(policy.weights[0].shape[0], policy.weights[-1].shape[1], hidden=hidden, device=device,
                     initial_log_std=initial_log_std, dtype=dtype, action_mode=policy.action_mode, ik=policy.ik)
        result.set_flat_parameters(policy.parameters())
        return result

    def save(self, path) -> None:
        reference = self.to_numpy()
        np.savez(path, **{f"W{i}": weight for i, weight in enumerate(reference.weights)},
                 **{f"b{i}": bias for i, bias in enumerate(reference.biases)}, log_std=self.log_std.detach().cpu().double().numpy(),
                 action_mode=self.action_mode, ik=self.ik)

    @classmethod
    def load(cls, path, device: str = "auto", dtype=torch.float32) -> "TorchMLPPolicy":
        with np.load(path) as archive:
            log_std = archive["log_std"] if "log_std" in archive.files else None
        result = cls.from_numpy(MLPPolicy.load(path), device=device, dtype=dtype)
        if log_std is not None:
            with torch.no_grad():
                result.log_std.copy_(result.as_tensor(log_std))
        return result


class ValueNetwork(torch.nn.Module):
    """Critic for PPO: value = tanh MLP hidden layers, then a linear output (observation (..., n_inputs) -> (...,))."""

    def __init__(self, n_inputs: int, hidden=(64, 64), seed: int = 0, device: str = "auto", dtype=torch.float32):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        sizes = [n_inputs, *hidden, 1]
        layers = []
        for size_in, size_out in zip(sizes[:-1], sizes[1:]):
            linear = torch.nn.Linear(size_in, size_out, dtype=dtype)
            with torch.no_grad():
                linear.weight.normal_(0.0, float(np.sqrt(1.0 / size_in)), generator=generator)
                linear.bias.zero_()
            layers += [linear, torch.nn.Tanh()]
        self.network = torch.nn.Sequential(*layers[:-1])  # no tanh on the value itself
        self.to(resolve_device(device))

    def forward(self, observations: "torch.Tensor") -> "torch.Tensor":
        return self.network(observations).squeeze(-1)
