"""Conditional scalar DDPM equations, explicit fitting and portable fitted state.

Training receives already standardized contexts and scalar asinh targets; the
caller supplies training-only transform parameters and raw initial histories.
Search grids, role admission, ranking and research files belong to the caller.
"""

from copy import deepcopy
from dataclasses import dataclass
import hashlib
from numbers import Real
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor

from hedging.domain import TradingCalendar

__all__ = [
    "ConditionalDDPM",
    "DDPMTrainingData",
    "prepare_training_data",
    "load_model",
    "save_model",
]

MODEL_FORMAT = "conditional-scalar-ddpm-mlp/v1"
_CONFIG_KEYS = {
    "context",
    "hidden_width",
    "learning_rate",
    "schedule",
    "steps",
    "max_updates",
    "checkpoint_every",
    "batch_size",
    "seed",
}


@dataclass(frozen=True)
class DDPMTrainingData:
    """Explicit fitting arrays, training transforms and their admitted stock dates."""

    train_x: np.ndarray
    train_y: np.ndarray
    tune_x: np.ndarray
    tune_y: np.ndarray
    center: float
    scale: float
    market_scale: float
    initial_history: np.ndarray
    train_keys: pd.MultiIndex
    tune_keys: pd.MultiIndex
    initial_keys: pd.MultiIndex


def prepare_training_data(
    residuals: pd.DataFrame,
    market: pd.Series,
    *,
    calendar: TradingCalendar,
    train_start,
    train_end,
    tune_start,
    tune_end,
    context: int,
    initial_seed: int,
    admission_context: int | None = None,
    initial_history_size: int = 4096,
    initial_history_policy: str = "up_to",
) -> DDPMTrainingData:
    """Prepare complete dated windows and fit transforms using training data only.

    Residual columns identify stocks; both inputs use session-date indexes.
    Reindex to the explicit market calendar before constructing windows, so a
    missing stock session invalidates its surrounding windows rather than
    shortening time. Target dates define training/tuning roles; preceding
    context may use earlier observations. Dates after tune_end are ignored.

    admission_context is the required complete residual history, including any
    common population restriction across candidate context lengths. It must be
    at least context and 20. For the pilot use context=admission_context=20 and
    initial_history_policy="up_to". For the search, use admission_context=60 for
    both context lengths and policy="exact", with its separately supplied seed.
    The sampled initialization bank contains raw training histories only.

    Asinh center/scale use admitted training targets. Market scale is the
    population SD of every training-market session, independent of stock-window
    admission; this training market must be complete. Every admitted target also
    needs current market and 20 preceding sessions. Market conditions are current
    return, lag one, past-five mean and past-twenty RMS for either context length.
    """
    admission = context if admission_context is None else admission_context
    for name, value, minimum in (
        ("context", context, 1),
        ("admission_context", admission, 20),
        ("initial_seed", initial_seed, 0),
        ("initial_history_size", initial_history_size, 1),
    ):
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or value < minimum
        ):
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if admission < context:
        raise ValueError("admission_context must cover the requested context")
    if initial_history_policy not in ("up_to", "exact"):
        raise ValueError("initial_history_policy must be up_to or exact")
    sessions = calendar.sessions
    if not isinstance(sessions, pd.DatetimeIndex):
        raise ValueError("Diffusion preparation requires a dated market calendar")
    bounds = [
        calendar.label(value)
        for value in (train_start, train_end, tune_start, tune_end)
    ]
    train_start, train_end, tune_start, tune_end = bounds
    if not train_start <= train_end < tune_start <= tune_end:
        raise ValueError("Require ordered disjoint training and tuning date bounds")
    if not isinstance(residuals, pd.DataFrame) or not isinstance(market, pd.Series):
        raise ValueError("Supply a dated residual DataFrame and market Series")
    if (
        residuals.columns.empty
        or not residuals.columns.is_unique
        or residuals.columns.hasnans
    ):
        raise ValueError("Residual columns must identify distinct stocks")
    for label, index in (("residual", residuals.index), ("market", market.index)):
        if (
            not isinstance(index, pd.DatetimeIndex)
            or not index.is_unique
            or index.hasnans
            or index.tz is not None
            or not index.equals(index.normalize())
            or not index.isin(sessions).all()
        ):
            raise ValueError(
                f"{label} observations require unique dates on the supplied calendar"
            )
    sessions = sessions[sessions <= tune_end]
    if len(sessions) <= admission:
        raise ValueError("Calendar is too short for the admitted residual history")
    z = residuals.reindex(sessions).to_numpy(dtype=float)
    x = market.reindex(sessions).to_numpy(dtype=float)
    market_train = (sessions >= train_start) & (sessions <= train_end)
    if not market_train.any() or not np.isfinite(x[market_train]).all():
        raise ValueError("Require complete finite market returns on training sessions")
    market_scale = float(x[market_train].std())
    windows = np.lib.stride_tricks.sliding_window_view(z, admission + 1, axis=0)
    complete_market = np.r_[
        np.zeros(20, dtype=bool),
        np.isfinite(np.lib.stride_tricks.sliding_window_view(x, 21)).all(axis=1),
    ]
    rows, stocks = np.nonzero(
        np.isfinite(windows).all(axis=-1) & complete_market[admission:, None]
    )
    target_rows = rows + admission
    raw = windows[rows, stocks]
    dates = sessions[target_rows]
    train = (dates >= train_start) & (dates <= train_end)
    tune = (dates >= tune_start) & (dates <= tune_end)
    if not train.any() or not tune.any():
        raise ValueError(
            "Require complete residual/market windows in both training and tuning"
        )
    transformed = np.arcsinh(raw)
    center = float(transformed[train, -1].mean())
    scale = float(transformed[train, -1].std())
    if (
        not np.isfinite([center, scale, market_scale]).all()
        or min(scale, market_scale) <= 0
    ):
        raise ValueError(
            "Training residual and market transforms need positive finite scales"
        )
    market_rows = (
        np.array(
            [
                [
                    x[t],
                    x[t - 1],
                    x[t - 5 : t].mean(),
                    np.sqrt(np.mean(x[t - 20 : t] ** 2)),
                ]
                for t in target_rows
            ]
        )
        / market_scale
    )
    features = np.c_[(transformed[:, -context - 1 : -1] - center) / scale, market_rows]
    target = (transformed[:, -1] - center) / scale
    if not np.isfinite(features[train | tune]).all():
        raise FloatingPointError("Nonfinite standardized diffusion context")
    candidates = np.flatnonzero(train)
    if initial_history_policy == "exact" and len(candidates) < initial_history_size:
        raise ValueError(
            "Training population is smaller than the exact initialization bank"
        )
    selected = np.random.default_rng(initial_seed).choice(
        candidates, size=min(initial_history_size, len(candidates)), replace=False
    )
    keys = pd.MultiIndex.from_arrays(
        [dates, residuals.columns.take(stocks)], names=["session", "series_id"]
    )
    return DDPMTrainingData(
        train_x=features[train],
        train_y=target[train],
        tune_x=features[tune],
        tune_y=target[tune],
        center=center,
        scale=scale,
        market_scale=market_scale,
        initial_history=raw[selected, -context - 1 : -1].copy(),
        train_keys=keys[train],
        tune_keys=keys[tune],
        initial_keys=keys[selected],
    )


def _config(config):
    if set(config) != _CONFIG_KEYS:
        raise ValueError(f"Expected configuration keys {sorted(_CONFIG_KEYS)}")
    result = dict(config)
    for name in _CONFIG_KEYS - {"learning_rate", "schedule"}:
        value = result[name]
        minimum = 0 if name == "seed" else 1
        if (
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or value < minimum
        ):
            raise ValueError(f"{name} must be an integer >= {minimum}")
        result[name] = int(value)
    rate = result["learning_rate"]
    if (
        isinstance(rate, (bool, np.bool_))
        or not isinstance(rate, Real)
        or not np.isfinite(rate)
        or rate <= 0
    ):
        raise ValueError("learning_rate must be positive and finite")
    result["learning_rate"] = float(rate)
    if result["schedule"] not in ("linear", "cosine"):
        raise ValueError("schedule must be linear or cosine")
    if result["checkpoint_every"] > result["max_updates"]:
        raise ValueError("At least one checkpoint must fit in the update budget")
    if result["seed"] > 2**32 - 1:
        raise ValueError("seed must fit an unsigned 32-bit seed")
    return result


def _schedule(name, steps):
    if name == "linear":
        beta = np.linspace(0.0001, 0.15, steps, dtype=float)
    else:
        time_grid = np.arange(steps + 1, dtype=float) / steps
        smooth = np.cos((time_grid + 0.008) / 1.008 * np.pi / 2) ** 2
        beta = np.minimum(1 - smooth[1:] / smooth[:-1], 0.999)
    alpha = 1 - beta
    alpha_bar = np.cumprod(alpha)
    previous = np.r_[1.0, alpha_bar[:-1]]
    posterior_variance = beta * (1 - previous) / (1 - alpha_bar)
    return beta, alpha, alpha_bar, posterior_variance


class ConditionalDDPM:
    """Autoregressive raw-residual simulator with a conditional epsilon model."""

    def __init__(
        self,
        config,
        center,
        scale,
        market_scale,
        initial_history,
        *,
        training_convention="search",
    ):
        if training_convention not in ("search", "pilot"):
            raise ValueError("training_convention must be search or pilot")
        self.training_convention = training_convention
        self.config = _config(config)
        self.center = float(center)
        self.scale = float(scale)
        self.market_scale = float(market_scale)
        self.initial_history = np.array(initial_history, dtype=float, copy=True)
        if (
            not np.isfinite([self.center, self.scale, self.market_scale]).all()
            or min(self.scale, self.market_scale) <= 0
            or self.initial_history.ndim != 2
            or self.initial_history.shape[1] != self.config["context"]
            or len(self.initial_history) == 0
            or not np.isfinite(self.initial_history).all()
        ):
            raise ValueError(
                "Require finite transform scales and complete raw initialization histories"
            )
        self.beta, self.alpha, self.alpha_bar, self.posterior_variance = _schedule(
            self.config["schedule"], self.config["steps"]
        )
        t = np.arange(self.config["steps"], dtype=float) / self.config["steps"]
        self.time_features = np.c_[
            np.sqrt(self.alpha_bar),
            np.sqrt(1 - self.alpha_bar),
            np.sin(np.pi * t),
            np.cos(np.pi * t),
            np.sin(2 * np.pi * t),
            np.cos(2 * np.pi * t),
        ]
        network_seed = (
            self.config["seed"]
            if training_convention == "pilot"
            else int(
                np.random.SeedSequence([self.config["seed"], 0]).generate_state(1)[0]
            )
        )
        self.network = MLPRegressor(
            hidden_layer_sizes=(self.config["hidden_width"],) * 2,
            activation="relu",
            solver="adam",
            alpha=1e-4,
            batch_size=self.config["batch_size"],
            learning_rate_init=self.config["learning_rate"],
            random_state=network_seed,
            shuffle=False,
            max_iter=1,
        )
        self.best_update = None
        self.best_validation_epsilon_mse = None
        self.validation_bank = None
        self.training_history = ()

    def inputs(self, noisy, steps, context):
        return np.c_[noisy, self.time_features[steps], context]

    def forward(self, clean, steps, noise):
        return (
            np.sqrt(self.alpha_bar[steps]) * clean
            + np.sqrt(1 - self.alpha_bar[steps]) * noise
        )

    def predict_noise(self, noisy, steps, context):
        correction = self.network.predict(self.inputs(noisy, steps, context))
        return np.sqrt(1 - self.alpha_bar[steps]) * noisy + correction

    def reverse_step(self, noisy, step, predicted_noise, noise):
        mean = (
            noisy
            - self.beta[step] * predicted_noise / np.sqrt(1 - self.alpha_bar[step])
        ) / np.sqrt(self.alpha[step])
        return mean + np.sqrt(self.posterior_variance[step]) * noise

    def sample_conditional(self, context, noises):
        context = np.asarray(context, dtype=float)
        noises = np.asarray(noises, dtype=float)
        if (
            context.ndim != 2
            or context.shape[1] != self.config["context"] + 4
            or noises.shape != (len(context), self.config["steps"] + 1)
            or not np.isfinite(context).all()
            or not np.isfinite(noises).all()
        ):
            raise ValueError(
                "Conditional sampling needs aligned finite contexts and Gaussian draws"
            )
        noisy = noises[:, 0].copy()
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for step in range(self.config["steps"] - 1, -1, -1):
                steps = np.full(len(noisy), step, dtype=int)
                estimate = self.predict_noise(noisy, steps, context)
                noisy = self.reverse_step(noisy, step, estimate, noises[:, 1 + step])
            result = np.sinh(noisy * self.scale + self.center)
        if not np.isfinite(result).all():
            raise FloatingPointError(
                "Nonfinite DDPM output; no clipping or replacement is permitted"
            )
        return result

    def draw(self, market, preceding_market, seeds):
        """Draw [family, session] backgrounds using only each family's past.

        The four market conditions are current SPY, lag one, past-five mean and
        past-twenty RMS. The residual context can be 20 or 60; the market RMS
        remains a twenty-session statistic in both configurations.
        """
        x = np.asarray(market, dtype=float)
        preceding = np.asarray(preceding_market, dtype=float)
        seeds = list(seeds)
        if x.ndim == 1:
            x = np.broadcast_to(x, (len(seeds), len(x)))
        if preceding.ndim == 1:
            preceding = np.broadcast_to(preceding, (len(seeds), len(preceding)))
        if (
            x.ndim != 2
            or len(x) == 0
            or preceding.ndim != 2
            or preceding.shape[0] != len(x)
            or preceding.shape[1] < max(20, self.config["context"])
            or len(seeds) != len(x)
            or not np.isfinite(x).all()
            or not np.isfinite(preceding).all()
        ):
            raise ValueError(
                "Provide finite market[N,T], preceding_market[N,C>=context] and N seeds"
            )
        if any(
            isinstance(s, (bool, np.bool_))
            or not isinstance(s, (int, np.integer))
            or s < 0
            for s in seeds
        ):
            raise ValueError("Each family needs a nonnegative integer seed")
        rngs = [np.random.default_rng(int(seed)) for seed in seeds]
        history = np.stack(
            [
                self.initial_history[rng.integers(len(self.initial_history))]
                for rng in rngs
            ]
        )
        market_history = preceding[:, -20:].copy()
        output = np.empty_like(x)
        for t in range(x.shape[1]):
            conditions = (
                np.c_[
                    x[:, t],
                    market_history[:, -1],
                    market_history[:, -5:].mean(axis=1),
                    np.sqrt(np.mean(market_history**2, axis=1)),
                ]
                / self.market_scale
            )
            context = np.c_[
                (np.arcsinh(history) - self.center) / self.scale, conditions
            ]
            noises = np.stack(
                [rng.normal(size=self.config["steps"] + 1) for rng in rngs]
            )
            value = self.sample_conditional(context, noises)
            output[:, t] = value
            history = np.c_[history[:, 1:], value]
            market_history = np.c_[market_history[:, 1:], x[:, t]]
        return output

    def state_dict(self):
        """Pickle only builtins, arrays and sklearn state, never this module class."""
        return dict(
            format=MODEL_FORMAT,
            training_convention=self.training_convention,
            beta=self.beta.copy(),
            config=dict(self.config),
            center=self.center,
            scale=self.scale,
            market_scale=self.market_scale,
            initial_history=self.initial_history.copy(),
            network=deepcopy(self.network),
            best_update=self.best_update,
            best_validation_epsilon_mse=self.best_validation_epsilon_mse,
            validation_bank=self.validation_bank,
            training_history=self.training_history,
        )

    @classmethod
    def from_state_dict(cls, state, *, pilot_config=None):
        """Restore search state_dict or the pilot's recorded vars(model) mapping.

        Legacy pilot state records its network, initial histories and beta
        schedule. It omitted the update budget, so the original 1500/100
        update/checkpoint settings are used unless pilot_config is supplied.
        Learned arrays are copied; loading never reads a research population.
        """
        if not isinstance(state, dict):
            raise ValueError("Expected a DDPM state mapping")
        if state.get("format") == MODEL_FORMAT:
            config = state["config"]
            convention = state.get("training_convention", "search")
            initial = state["initial_history"]
        elif "format" not in state and {"initial", "network", "beta"}.issubset(state):
            network = state["network"]
            config = pilot_config
            if config is None:
                config = dict(
                    context=np.asarray(state["initial"]).shape[1],
                    hidden_width=network.hidden_layer_sizes[0],
                    learning_rate=network.learning_rate_init,
                    schedule="linear",
                    steps=len(state["beta"]),
                    max_updates=1500,
                    checkpoint_every=100,
                    batch_size=network.batch_size,
                    seed=network.random_state,
                )
            convention, initial = "pilot", state["initial"]
        else:
            raise ValueError("Unexpected DDPM checkpoint format")
        model = cls(
            config,
            state["center"],
            state["scale"],
            state["market_scale"],
            initial,
            training_convention=convention,
        )
        if "beta" in state:
            beta = np.asarray(state["beta"], dtype=float)
            if (
                beta.shape != (model.config["steps"],)
                or not np.isfinite(beta).all()
                or not ((beta > 0) & (beta < 1)).all()
            ):
                raise ValueError("Checkpoint beta must contain finite probabilities")
            model.beta = beta.copy()
            model.alpha = 1 - beta
            model.alpha_bar = np.cumprod(model.alpha)
            previous = np.r_[1.0, model.alpha_bar[:-1]]
            model.posterior_variance = beta * (1 - previous) / (1 - model.alpha_bar)
            t = np.arange(len(beta), dtype=float) / len(beta)
            model.time_features = np.c_[
                np.sqrt(model.alpha_bar),
                np.sqrt(1 - model.alpha_bar),
                np.sin(np.pi * t),
                np.cos(np.pi * t),
                np.sin(2 * np.pi * t),
                np.cos(2 * np.pi * t),
            ]
        model.network = deepcopy(state["network"])
        model.best_update = state.get("best_update")
        model.best_validation_epsilon_mse = state.get("best_validation_epsilon_mse")
        model.validation_bank = deepcopy(state.get("validation_bank"))
        model.training_history = deepcopy(state.get("training_history", ()))
        return model

    def fit(
        self,
        train_x,
        train_y,
        *,
        tune_x,
        tune_y,
        checkpoint=None,
        validation_seed=2026120701,
        max_validation_rows=20000,
    ):
        """Train from explicit arrays and retain the best fixed-noise checkpoint.

        Contexts have context+4 columns and targets are standardized asinh
        residuals. The caller owns date/family admission. The pilot uses seed+1
        for validation draws followed by training draws and checks only exact
        checkpoint multiples. Search uses independent validation/training RNGs
        and also checks the final update. Equal scores retain the earlier fit.
        A callback receives (record, isolated_best_model, improved).
        """
        arrays = []
        for label, x, y in (("training", train_x, train_y), ("tuning", tune_x, tune_y)):
            x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
            if (
                x.ndim != 2
                or x.shape[1] != self.config["context"] + 4
                or not len(x)
                or y.shape != (len(x),)
                or not np.isfinite(x).all()
                or not np.isfinite(y).all()
            ):
                raise ValueError(
                    f"{label} requires finite aligned contexts and scalar targets"
                )
            arrays.append((x, y))
        (train_x, train_y), (tune_x, tune_y) = arrays
        for name, value, minimum in (
            ("validation_seed", validation_seed, 0),
            ("max_validation_rows", max_validation_rows, 1),
        ):
            if (
                isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer))
                or value < minimum
            ):
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if checkpoint is not None and not callable(checkpoint):
            raise ValueError("checkpoint must be callable")
        pilot = self.training_convention == "pilot"
        bank_seed = self.config["seed"] + 1 if pilot else validation_seed
        bank_rng = np.random.default_rng(bank_seed)
        indices = bank_rng.choice(
            len(tune_y), size=min(max_validation_rows, len(tune_y)), replace=False
        )
        times = bank_rng.integers(self.config["steps"], size=len(indices))
        noise = bank_rng.normal(size=len(indices))
        digest = hashlib.sha256()
        for values, dtype in ((indices, "<i8"), (times, "<i8"), (noise, "<f8")):
            digest.update(values.astype(dtype).tobytes())
        self.validation_bank = dict(
            seed=bank_seed, rows=len(indices), sha256=digest.hexdigest()
        )
        validation_context = tune_x[indices]
        val_noisy = self.forward(tune_y[indices], times, noise)
        gaussian = np.sqrt(1 - self.alpha_bar[times]) * val_noisy
        gaussian_loss = float(np.mean((gaussian - noise) ** 2))
        rng = (
            bank_rng
            if pilot
            else np.random.default_rng(np.random.SeedSequence([self.config["seed"], 1]))
        )
        best_network, best_loss, records = None, np.inf, []
        for update in range(1, self.config["max_updates"] + 1):
            if pilot:
                rows = rng.choice(
                    len(train_y), size=self.config["batch_size"], replace=True
                )
            else:
                rows = rng.integers(len(train_y), size=self.config["batch_size"])
            steps = rng.integers(self.config["steps"], size=len(rows))
            train_noise = rng.normal(size=len(rows))
            noisy = self.forward(train_y[rows], steps, train_noise)
            correction = train_noise - np.sqrt(1 - self.alpha_bar[steps]) * noisy
            context = train_x[rows]
            self.network.partial_fit(self.inputs(noisy, steps, context), correction)
            if update % self.config["checkpoint_every"] != 0 and (
                pilot or update != self.config["max_updates"]
            ):
                continue
            error = self.predict_noise(val_noisy, times, validation_context) - noise
            score = float(np.mean(error**2))
            training_error = self.predict_noise(noisy, steps, context) - train_noise
            training_score = float(np.mean(training_error**2))
            if not np.isfinite([score, training_score]).all():
                raise FloatingPointError("Nonfinite training/tuning score")
            improved = score < best_loss
            if improved:
                best_network, best_loss = deepcopy(self.network), score
                self.best_update = update
                self.best_validation_epsilon_mse = score
            record = dict(
                update=update,
                training_batch_epsilon_mse=training_score,
                validation_epsilon_mse=score,
                gaussian_skip_mse=gaussian_loss,
                best_update=self.best_update,
                best_validation_epsilon_mse=self.best_validation_epsilon_mse,
            )
            records.append(record)
            self.training_history = tuple(records)
            if checkpoint is not None:
                snapshot = deepcopy(self)
                snapshot.network = deepcopy(best_network)
                checkpoint(dict(record), snapshot, improved)
        self.network = best_network
        return self


def load_model(path, *, pilot_config=None):
    """Load an explicitly supplied trusted pickle, including recorded pilot state."""
    path = Path(path)
    if path.is_dir():
        path = path / "model.pkl"
    with path.open("rb") as stream:
        state = pickle.load(stream)
    return ConditionalDDPM.from_state_dict(state, pilot_config=pilot_config)


def save_model(model, path):
    """Persist portable fitted state to a new, explicitly supplied file."""
    with Path(path).open("xb") as stream:
        pickle.dump(model.state_dict(), stream, protocol=pickle.HIGHEST_PROTOCOL)
