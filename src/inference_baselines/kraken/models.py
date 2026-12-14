"""Model-specific fits using the shared normalized window interface."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch

from ..model import MLPLOB
from .data import FEATURES
from .sequence import DualAxisTLOB, TemporalConvNet, WindowGRU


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
    def validate(recipe, n_features=len(FEATURES)):
        if recipe["device"] != "cpu" or recipe["history"] * n_features > 4096:
            raise ValueError("Pilot ridge needs CPU and at most 4096 flattened features")
        alpha = float(recipe["parameters"]["alpha"])
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("Ridge alpha must be positive and finite")

    def __init__(self, recipe, state=None, n_features=len(FEATURES)):
        self.recipe = recipe
        self.state = state
        self.n_features = n_features
        self.alpha = float(recipe["parameters"]["alpha"])

    def fit(self, train, validation, validation_mse, deadline):
        if monotonic() >= deadline:
            return Fit(None, "budget-stopped", {"training_windows_processed": 0})
        dimension = train.history * self.n_features + 1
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


class TorchRegressor:
    def __init__(self, recipe, state=None, n_features=len(FEATURES)):
        self.recipe = recipe
        self.n_features = n_features
        self.learning_rate = learning_rate(recipe)
        self.weight_decay = weight_decay(recipe)
        self.lr_schedule = lr_schedule(recipe)
        self.grad_clip = grad_clip(recipe)
        self.loss_name, self.huber_delta = loss_spec(recipe)
        self.dropout = dropout_rate(recipe)
        torch.manual_seed(recipe["seed"])
        self.device = recipe["device"]
        if self.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("Requested training device CUDA is unavailable")
        self.model = self.build(recipe, n_features=n_features).to(self.device)
        if state is not None:
            self.model.load_state_dict({key: torch.from_numpy(value) for key, value in state.items()})

    def fit(self, train, validation, validation_mse, deadline):
        best = Fit(None, "budget-stopped", {"epochs": []})
        if monotonic() >= deadline:
            return best
        if self.weight_decay > 0:
            optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate,
                                          weight_decay=self.weight_decay)
        else:
            optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.recipe["epochs"], eta_min=self.learning_rate * 0.01)
            if self.lr_schedule == "cosine" else None)
        rng = np.random.default_rng(self.recipe["seed"])
        best_mse = float("inf")
        batch_size = self.recipe["batch_size"]
        patience = self.recipe.get("patience")
        for epoch in range(1, self.recipe["epochs"] + 1):
            if monotonic() >= deadline:
                return best
            self.model.train()
            training_sse = torch.zeros((), dtype=torch.float64, device=self.device)
            for indices in shuffled_batches(len(train.targets), batch_size, rng, deadline):
                x, y = train.batch(indices)
                optimizer.zero_grad(set_to_none=True)
                prediction = self.model(torch.from_numpy(x).to(self.device)).flatten()
                expected = torch.as_tensor(y, dtype=torch.float32, device=self.device)
                if self.loss_name == "huber":
                    loss = torch.nn.functional.huber_loss(prediction, expected, delta=self.huber_delta)
                else:
                    loss = torch.nn.functional.mse_loss(prediction, expected)
                if not bool(torch.isfinite(loss)):
                    raise ValueError("Nonfinite neural training loss")
                with torch.no_grad():
                    training_sse += torch.nn.functional.mse_loss(prediction, expected, reduction="sum").to(torch.float64)
                loss.backward()
                if self.grad_clip is not None:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                optimizer.step()
            if scheduler is not None:
                scheduler.step()
            if monotonic() >= deadline:
                return best
            mse = validation_mse(self.predict, deadline)
            if mse is None:
                return best
            best.details["epochs"].append({
                "epoch": epoch, "training_mse": training_sse.item() / len(train.targets),
                "validation_mse": mse,
            })
            if mse < best_mse:
                if monotonic() >= deadline:
                    return best
                state = {key: value.detach().cpu().numpy().copy()
                         for key, value in self.model.state_dict().items()}
                if monotonic() >= deadline:
                    return best
                best_mse = mse
                best.details["selected_epoch"] = epoch
                best.state = state
            if patience is not None and epoch - best.details["selected_epoch"] >= patience:
                best.details["stop_reason"] = "patience"
                break
        if monotonic() >= deadline:
            return best
        best.status = "completed"
        return best

    @torch.inference_mode()
    def predict(self, x):
        self.model.eval()
        return self.model(torch.from_numpy(x).to(self.device)).flatten().cpu().numpy()


def learning_rate(recipe):
    rate = float(recipe["parameters"]["learning_rate"])
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("Learning rate must be positive and finite")
    return rate


def weight_decay(recipe):
    decay = float(recipe["parameters"].get("weight_decay", 0.0))
    if not np.isfinite(decay) or decay < 0:
        raise ValueError("Weight decay must be finite and nonnegative")
    return decay


def lr_schedule(recipe):
    schedule = recipe["parameters"].get("lr_schedule", "constant")
    if schedule not in ("constant", "cosine"):
        raise ValueError(f"Unsupported lr_schedule: {schedule}")
    return schedule


def grad_clip(recipe):
    clip = recipe["parameters"].get("grad_clip")
    if clip is None:
        return None
    clip = float(clip)
    if not np.isfinite(clip) or clip <= 0:
        raise ValueError("grad_clip must be positive and finite")
    return clip


def loss_spec(recipe):
    name = recipe["parameters"].get("loss", "mse")
    if name not in ("mse", "huber"):
        raise ValueError(f"Unsupported loss: {name}")
    delta = float(recipe["parameters"].get("huber_delta", 0.5))
    if not np.isfinite(delta) or delta <= 0:
        raise ValueError("huber_delta must be positive and finite")
    return name, delta


def dropout_rate(recipe):
    rate = float(recipe["parameters"].get("dropout", 0.0))
    if not np.isfinite(rate) or not 0.0 <= rate < 0.9:
        raise ValueError("dropout must be in [0.0, 0.9)")
    return rate


def validate_neural_options(recipe):
    learning_rate(recipe)
    weight_decay(recipe)
    lr_schedule(recipe)
    grad_clip(recipe)
    loss_spec(recipe)
    dropout_rate(recipe)


def integer_parameter(recipe, name, minimum, maximum):
    value = recipe["parameters"][name]
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{recipe['family']} {name} must be an integer from {minimum} to {maximum}")
    return value


class MLP(TorchRegressor):
    @staticmethod
    def validate(recipe, n_features=len(FEATURES)):
        width = integer_parameter(recipe, "width", 1, 4_000_000)
        parameters = (recipe["history"] * n_features + 2) * width + 1
        if parameters > 4_000_000 or recipe["batch_size"] * width > 16_000_000:
            raise ValueError("Pilot MLP allows at most 4M parameters and 16M hidden activations per batch")
        validate_neural_options(recipe)

    @staticmethod
    def build(recipe, n_features=len(FEATURES)):
        width = recipe["parameters"]["width"]
        drop = dropout_rate(recipe)
        layers = [
            torch.nn.Flatten(), torch.nn.Linear(recipe["history"] * n_features, width),
            torch.nn.ReLU(),
        ]
        if drop > 0:
            layers.append(torch.nn.Dropout(drop))
        layers.append(torch.nn.Linear(width, 1))
        return torch.nn.Sequential(*layers)


def sequence_shape(recipe, minimum_width=1):
    validate_neural_options(recipe)
    width = integer_parameter(recipe, "width", minimum_width, 128)
    layers = integer_parameter(recipe, "layers", 1, 6)
    if recipe["history"] > 256:
        raise ValueError("Pilot sequence history is limited to 256 triggers")
    if recipe["batch_size"] * recipe["history"] * width * layers > 4_000_000:
        raise ValueError("Sequence recipe exceeds the pilot activation budget")
    return width, layers


class Mixer(TorchRegressor):
    @staticmethod
    def validate(recipe, n_features=len(FEATURES)):
        sequence_shape(recipe, minimum_width=8)
        if recipe["history"] < 8:
            raise ValueError("MLPLOB requires at least eight history steps to retain variation after compression")

    @staticmethod
    def build(recipe, n_features=len(FEATURES)):
        p = recipe["parameters"]
        return MLPLOB(p["width"], p["layers"], recipe["history"], n_features,
                      "KRAKEN", output_dim=1, feature_std_floor=1e-4, dropout=dropout_rate(recipe))


class TCN(TorchRegressor):
    @staticmethod
    def validate(recipe, n_features=len(FEATURES)):
        width, layers = sequence_shape(recipe)
        kernel = integer_parameter(recipe, "kernel_size", 2, 7)
        padded_steps = recipe["history"] * layers + (kernel - 1) * (2**layers - 1)
        if 2 * recipe["batch_size"] * width * padded_steps > 4_000_000:
            raise ValueError("TCN exceeds the pilot padded activation budget")

    @staticmethod
    def build(recipe, n_features=len(FEATURES)):
        p = recipe["parameters"]
        return TemporalConvNet(p["width"], p["layers"], p["kernel_size"],
                               input_dim=n_features, dropout=dropout_rate(recipe))


class GRU(TorchRegressor):
    @staticmethod
    def validate(recipe, n_features=len(FEATURES)):
        sequence_shape(recipe)

    @staticmethod
    def build(recipe, n_features=len(FEATURES)):
        p = recipe["parameters"]
        return WindowGRU(p["width"], p["layers"], input_dim=n_features, dropout=dropout_rate(recipe))


class TLOB(TorchRegressor):
    @staticmethod
    def validate(recipe, n_features=len(FEATURES)):
        width, layers = sequence_shape(recipe, minimum_width=8)
        history = recipe["history"]
        heads = integer_parameter(recipe, "heads", 1, 8)
        if history < 8 or history % heads or width % heads:
            raise ValueError("TLOB needs history >= 8 and heads dividing both history and width")
        if recipe["batch_size"] * heads * layers * (history**2 + width**2) > 16_000_000:
            raise ValueError("TLOB exceeds the pilot attention budget")

    @staticmethod
    def build(recipe, n_features=len(FEATURES)):
        p = recipe["parameters"]
        return DualAxisTLOB(recipe["history"], p["width"], p["layers"], p["heads"],
                            input_dim=n_features, dropout=dropout_rate(recipe))


class CatBoostDeadline:
    def __init__(self, deadline):
        self.deadline = deadline
        self.iterations = 0

    def after_iteration(self, info):
        self.iterations = info.iteration
        return monotonic() < self.deadline


class CatBoost:
    @staticmethod
    def validate(recipe, n_features=len(FEATURES)):
        if recipe["device"] != "cpu" or recipe["epochs"] > 4096:
            raise ValueError("Pilot CatBoost needs CPU and at most 4096 boosting rounds")
        if recipe["seed"] > 2**31 - 1:
            raise ValueError("CatBoost seed must fit a signed 32-bit integer")
        integer_parameter(recipe, "depth", 1, 10)
        learning_rate(recipe)

    def __init__(self, recipe, state=None, n_features=len(FEATURES)):
        try:
            from catboost import CatBoostError, CatBoostRegressor
        except ModuleNotFoundError as error:
            if error.name != "catboost":
                raise
            raise ValueError("CatBoost recipes require the trees extra") from error
        self.recipe = recipe
        self.n_features = n_features
        self.error = CatBoostError
        self.model = CatBoostRegressor(
            iterations=recipe["epochs"], depth=recipe["parameters"]["depth"],
            learning_rate=learning_rate(recipe), loss_function="RMSE", eval_metric="RMSE",
            random_seed=recipe["seed"], thread_count=1, allow_writing_files=False,
            allow_const_label=True, verbose=False,
        )
        if state is not None:
            with TemporaryDirectory() as temp:
                path = Path(temp) / "model.cbm"
                path.write_bytes(state["cbm"].tobytes())
                try:
                    self.model.load_model(str(path), format="cbm")
                except self.error as error:
                    raise ValueError(str(error)) from error

    def matrix(self, windows, deadline):
        if monotonic() >= deadline:
            return None
        values = np.empty((len(windows.targets), windows.history * self.n_features), dtype=np.float32)
        for sl in batches(len(values), self.recipe["batch_size"]):
            if monotonic() >= deadline:
                return None
            x, _ = windows.batch(sl)
            values[sl] = x.reshape(len(x), -1)
        return values

    def fit(self, train, validation, validation_mse, deadline):
        deadline_callback = CatBoostDeadline(deadline)
        stopped = Fit(None, "budget-stopped", {})
        elements = (len(train.targets) + len(validation.targets)) * train.history * self.n_features
        if elements > 32_000_000:
            raise ValueError("CatBoost train and validation matrices exceed 32M values. Lower selection_cap or train_cap.")
        x = self.matrix(train, deadline)
        if x is None:
            return stopped
        val = self.matrix(validation, deadline)
        if val is None or monotonic() >= deadline:
            return stopped
        try:
            self.model.fit(
                x, train.targets["target_bps"],
                eval_set=(val, validation.targets["target_bps"]), use_best_model=True,
                callbacks=[deadline_callback], early_stopping_rounds=self.recipe.get("patience"),
            )
            curves = self.model.get_evals_result()
            stopped.details.update(
                iterations=deadline_callback.iterations,
                curve=[
                    {"iteration": i, "training_mse": train_rmse**2, "validation_mse": val_rmse**2}
                    for i, (train_rmse, val_rmse) in enumerate(
                        zip(curves["learn"]["RMSE"], curves["validation"]["RMSE"], strict=True), start=1
                    )
                ],
            )
            if monotonic() >= deadline:
                return stopped
            with TemporaryDirectory() as temp:
                path = Path(temp) / "model.cbm"
                self.model.save_model(str(path), format="cbm")
                state = {"cbm": np.frombuffer(path.read_bytes(), dtype=np.uint8)}
            if monotonic() >= deadline:
                return stopped
            return Fit(state, "completed", {
                **stopped.details,
                "selected_iteration": self.model.get_best_iteration() + 1,
                "tree_count": self.model.tree_count_,
                "stop_reason": "patience" if deadline_callback.iterations < self.recipe["epochs"] else "epoch-cap",
            })
        except self.error as error:
            raise ValueError(str(error)) from error

    def predict(self, x):
        try:
            return self.model.predict(x.reshape(len(x), -1), thread_count=1)
        except self.error as error:
            raise ValueError(str(error)) from error


MODELS = {"ridge": Ridge, "mlp": MLP, "mlplob": Mixer, "tcn": TCN,
          "gru": GRU, "tlob": TLOB, "catboost": CatBoost}
