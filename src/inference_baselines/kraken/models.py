"""Model-specific fits using the shared normalized window interface."""

from dataclasses import dataclass
from time import monotonic

import numpy as np
import torch

from .data import FEATURES


@dataclass
class Fit:
    state: dict | None
    status: str
    details: dict


def batches(size, batch_size):
    for start in range(0, size, batch_size):
        yield slice(start, min(start + batch_size, size))


def shuffled_batches(size, batch_size, rng, deadline):
    """Shuffle bounded blocks while visiting each example once per epoch."""
    block_size = 65536
    blocks = (size + block_size - 1) // block_size
    first = rng.integers(blocks) if blocks > 1 else 0
    for offset in range(blocks):
        if monotonic() >= deadline:
            return
        start = (int(first) + offset) % blocks * block_size
        order = rng.permutation(min(block_size, size - start)) + start
        for sl in batches(len(order), batch_size):
            if monotonic() >= deadline:
                return
            yield order[sl]


class Ridge:
    @staticmethod
    def validate(recipe):
        if recipe["device"] != "cpu" or recipe["history"] * len(FEATURES) > 2048:
            raise ValueError("Pilot ridge needs CPU and at most 2048 flattened features")
        alpha = float(recipe["parameters"]["alpha"])
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("Ridge alpha must be positive and finite")

    def __init__(self, recipe, state=None):
        self.recipe = recipe
        self.state = state
        self.alpha = float(recipe["parameters"]["alpha"])

    def fit(self, train, validation_mse, deadline):
        if monotonic() >= deadline:
            return Fit(None, "budget-stopped", {"training_windows_processed": 0})
        dimension = train.history * len(FEATURES) + 1
        gram = np.zeros((dimension, dimension))
        rhs = np.zeros(dimension)
        seen = 0
        for sl in batches(len(train.targets), self.recipe["batch_size"]):
            if monotonic() >= deadline:
                return Fit(None, "budget-stopped", {"training_windows_processed": seen})
            x, y = train.batch(sl)
            design = np.ones((len(y), dimension))
            design[:, :-1] = x.reshape(len(y), -1)
            gram += design.T @ design
            rhs += design.T @ y
            seen += len(y)
        if monotonic() >= deadline:
            return Fit(None, "budget-stopped", {"training_windows_processed": seen})
        gram.flat[:dimension * (dimension - 1):dimension + 1] += self.alpha
        coefficients = np.linalg.solve(gram, rhs)
        if monotonic() >= deadline:
            return Fit(None, "budget-stopped", {"training_windows_processed": seen})
        self.state = {"coefficients": coefficients}
        return Fit(self.state, "completed", {"training_windows_processed": seen})

    def predict(self, x):
        weight = self.state["coefficients"]
        return x.reshape(len(x), -1).astype(np.float64) @ weight[:-1] + weight[-1]


class MLP:
    @staticmethod
    def validate(recipe):
        width = recipe["parameters"]["width"]
        if type(width) is not int or width < 1:
            raise ValueError("MLP width must be a positive integer")
        parameters = (recipe["history"] * len(FEATURES) + 2) * width + 1
        if parameters > 4_000_000 or recipe["batch_size"] * width > 16_000_000:
            raise ValueError("Pilot MLP allows at most 4M parameters and 16M hidden activations per batch")
        rate = float(recipe["parameters"]["learning_rate"])
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError("MLP learning rate must be positive and finite")

    def __init__(self, recipe, state=None):
        self.recipe = recipe
        width = recipe["parameters"]["width"]
        self.learning_rate = float(recipe["parameters"]["learning_rate"])
        torch.manual_seed(recipe["seed"])
        self.device = recipe["device"]
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("Requested training device CUDA is unavailable")
        self.model = torch.nn.Sequential(
            torch.nn.Flatten(), torch.nn.Linear(recipe["history"] * len(FEATURES), width),
            torch.nn.ReLU(), torch.nn.Linear(width, 1),
        ).to(self.device)
        if state is not None:
            self.model.load_state_dict({key: torch.from_numpy(value) for key, value in state.items()})

    def fit(self, train, validation_mse, deadline):
        best = Fit(None, "budget-stopped", {"epochs": []})
        if monotonic() >= deadline:
            return best
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        rng = np.random.default_rng(self.recipe["seed"])
        best_mse = float("inf")
        batch_size = self.recipe["batch_size"]
        for epoch in range(1, self.recipe["epochs"] + 1):
            if monotonic() >= deadline:
                return best
            self.model.train()
            for indices in shuffled_batches(len(train.targets), batch_size, rng, deadline):
                x, y = train.batch(indices)
                optimizer.zero_grad(set_to_none=True)
                prediction = self.model(torch.from_numpy(x).to(self.device)).flatten()
                expected = torch.as_tensor(y, dtype=torch.float32, device=self.device)
                loss = torch.nn.functional.mse_loss(prediction, expected)
                if not bool(torch.isfinite(loss)):
                    raise ValueError("Nonfinite MLP training loss")
                loss.backward()
                optimizer.step()
            if monotonic() >= deadline:
                return best
            mse = validation_mse(self.predict, deadline)
            if mse is None:
                return best
            if mse < best_mse:
                state = {key: value.detach().cpu().numpy().copy()
                         for key, value in self.model.state_dict().items()}
                if monotonic() >= deadline:
                    return best
                best_mse = mse
                best.details["selected_epoch"] = epoch
                best.state = state
            best.details["epochs"].append({"epoch": epoch, "validation_mse": mse})
        if monotonic() >= deadline:
            return best
        best.status = "completed"
        return best

    @torch.inference_mode()
    def predict(self, x):
        self.model.eval()
        return self.model(torch.from_numpy(x).to(self.device)).flatten().cpu().numpy()


MODELS = {"ridge": Ridge, "mlp": MLP}
