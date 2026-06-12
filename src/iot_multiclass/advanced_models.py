from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def _require_dependency(module_name: str):
    try:
        module = __import__(module_name)
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"{module_name!r} is required for this Blackwell model. Install it in the active environment first."
        ) from exc
    return module


def _resolve_device(requested_device: str):
    torch = _require_dependency("torch")
    if requested_device == "auto":
        requested_device = "cuda" if torch.cuda.is_available() else "cpu"
    if requested_device.startswith("cuda") and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(requested_device)


@lru_cache(maxsize=1)
def xgboost_gpu_supported() -> bool:
    try:
        import xgboost
    except ModuleNotFoundError:
        return False
    try:
        X = np.random.rand(24, 4).astype(np.float32)
        y = np.array([0, 1, 2] * 8, dtype=np.int64)
        model = xgboost.XGBClassifier(
            n_estimators=4,
            max_depth=3,
            learning_rate=0.1,
            objective="multi:softprob",
            eval_metric="mlogloss",
            tree_method="hist",
            device="cuda",
            random_state=0,
        )
        model.fit(X, y)
        return True
    except Exception:
        return False


@lru_cache(maxsize=1)
def lightgbm_gpu_supported() -> bool:
    try:
        import lightgbm
    except ModuleNotFoundError:
        return False
    try:
        X = np.random.rand(24, 4).astype(np.float32)
        y = np.array([0, 1, 2] * 8, dtype=np.int64)
        model = lightgbm.LGBMClassifier(
            n_estimators=4,
            learning_rate=0.1,
            objective="multiclass",
            device_type="gpu",
            random_state=0,
            verbosity=-1,
        )
        model.fit(X, y)
        return True
    except Exception:
        return False


def resolve_xgboost_runtime_params(*, requested_device: str | None, requested_tree_method: str | None) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if requested_device == "auto":
        if xgboost_gpu_supported():
            params["device"] = "cuda"
    elif requested_device is not None:
        params["device"] = requested_device

    if requested_tree_method is not None:
        params["tree_method"] = requested_tree_method
    elif params.get("device") == "cuda":
        params["tree_method"] = "hist"
    return params


def resolve_lightgbm_runtime_params(*, requested_device_type: str | None) -> dict[str, Any]:
    params: dict[str, Any] = {}
    if requested_device_type == "auto":
        if lightgbm_gpu_supported():
            params["device_type"] = "gpu"
    elif requested_device_type is not None:
        params["device_type"] = requested_device_type
    return params


def _build_focal_loss(gamma: float):
    torch = _require_dependency("torch")
    nn = torch.nn
    functional = torch.nn.functional

    class _FocalLoss(nn.Module):
        def __init__(self, gamma_value: float):
            super().__init__()
            self.gamma = gamma_value

        def forward(self, logits, targets):
            ce_loss = functional.cross_entropy(logits, targets, reduction="none")
            pt = torch.exp(-ce_loss)
            return ((1 - pt) ** self.gamma * ce_loss).mean()

    return _FocalLoss(gamma)


def _to_python_scalars(value: Any):
    if isinstance(value, dict):
        return {str(key): _to_python_scalars(inner_value) for key, inner_value in value.items()}
    if isinstance(value, list):
        return [_to_python_scalars(item) for item in value]
    if isinstance(value, tuple):
        return [_to_python_scalars(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


class _TorchMLPModule:
    def __init__(self, input_dim: int, output_dim: int, hidden_layer_sizes: tuple[int, ...], dropout: float):
        torch = _require_dependency("torch")
        nn = torch.nn

        layers: list[Any] = []
        in_features = input_dim
        for hidden_units in hidden_layer_sizes:
            layers.extend(
                [
                    nn.Linear(in_features, hidden_units),
                    nn.BatchNorm1d(hidden_units),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            in_features = hidden_units
        layers.append(nn.Linear(in_features, output_dim))
        self.module = nn.Sequential(*layers)


class PyTorchMLPClassifier(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        *,
        hidden_layer_sizes: tuple[int, ...] = (256, 128, 64),
        dropout: float = 0.2,
        learning_rate: float = 0.001,
        batch_size: int = 128,
        max_epochs: int = 20,
        validation_fraction: float = 0.15,
        patience: int = 5,
        weight_decay: float = 0.0005,
        loss_name: str = "cross_entropy",
        focal_gamma: float = 2.0,
        device: str = "auto",
        use_scaler: bool = True,
        random_state: int = 42,
    ):
        self.hidden_layer_sizes = hidden_layer_sizes
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.validation_fraction = validation_fraction
        self.patience = patience
        self.weight_decay = weight_decay
        self.loss_name = loss_name
        self.focal_gamma = focal_gamma
        self.device = device
        self.use_scaler = use_scaler
        self.random_state = random_state

    def _build_network(self, input_dim: int, output_dim: int):
        wrapper = _TorchMLPModule(input_dim, output_dim, self.hidden_layer_sizes, self.dropout)
        return wrapper.module

    def fit(self, X, y):
        torch = _require_dependency("torch")
        self.device_ = _resolve_device(self.device)
        torch.manual_seed(self.random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_state)

        X_frame = pd.DataFrame(X).astype(np.float32)
        y_array = np.asarray(y, dtype=np.int64)
        self.classes_ = np.unique(y_array)

        self.scaler_ = StandardScaler() if self.use_scaler else None
        X_values = X_frame.to_numpy(dtype=np.float32)
        if self.scaler_ is not None:
            X_values = self.scaler_.fit_transform(X_values).astype(np.float32)

        X_train_values = X_values
        y_train_values = y_array
        X_valid_values = None
        y_valid_values = None
        if 0.0 < self.validation_fraction < 0.5 and len(np.unique(y_array)) > 1:
            try:
                X_train_values, X_valid_values, y_train_values, y_valid_values = train_test_split(
                    X_values,
                    y_array,
                    test_size=self.validation_fraction,
                    random_state=self.random_state,
                    stratify=y_array,
                )
            except ValueError:
                X_valid_values = None
                y_valid_values = None

        train_dataset = torch.utils.data.TensorDataset(
            torch.tensor(X_train_values, dtype=torch.float32),
            torch.tensor(y_train_values, dtype=torch.long),
        )
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=min(self.batch_size, max(1, len(train_dataset))),
            shuffle=True,
        )

        self.model_ = self._build_network(X_values.shape[1], len(self.classes_)).to(self.device_)
        optimizer = torch.optim.Adam(
            self.model_.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )
        if self.loss_name == "focal":
            criterion = _build_focal_loss(self.focal_gamma)
        else:
            criterion = torch.nn.CrossEntropyLoss()

        best_state = {key: value.detach().clone() for key, value in self.model_.state_dict().items()}
        best_validation_loss = float("inf")
        self.loss_curve_ = []
        patience_counter = 0

        for _ in range(self.max_epochs):
            self.model_.train()
            epoch_loss = 0.0
            sample_count = 0
            for batch_features, batch_targets in train_loader:
                batch_features = batch_features.to(self.device_)
                batch_targets = batch_targets.to(self.device_)
                optimizer.zero_grad(set_to_none=True)
                logits = self.model_(batch_features)
                loss = criterion(logits, batch_targets)
                loss.backward()
                optimizer.step()
                batch_size = int(batch_targets.shape[0])
                epoch_loss += float(loss.item()) * batch_size
                sample_count += batch_size

            average_train_loss = epoch_loss / max(1, sample_count)
            self.loss_curve_.append(average_train_loss)

            if X_valid_values is None or y_valid_values is None:
                best_state = {key: value.detach().clone() for key, value in self.model_.state_dict().items()}
                continue

            self.model_.eval()
            with torch.no_grad():
                valid_features = torch.tensor(X_valid_values, dtype=torch.float32, device=self.device_)
                valid_targets = torch.tensor(y_valid_values, dtype=torch.long, device=self.device_)
                valid_logits = self.model_(valid_features)
                validation_loss = float(criterion(valid_logits, valid_targets).item())

            if validation_loss + 1e-6 < best_validation_loss:
                best_validation_loss = validation_loss
                best_state = {key: value.detach().clone() for key, value in self.model_.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    break

        self.model_.load_state_dict(best_state)
        self.model_.eval()
        return self

    def _prepare_features(self, X) -> np.ndarray:
        X_frame = pd.DataFrame(X).astype(np.float32)
        X_values = X_frame.to_numpy(dtype=np.float32)
        if getattr(self, "scaler_", None) is not None:
            X_values = self.scaler_.transform(X_values).astype(np.float32)
        return X_values

    def predict_proba(self, X):
        torch = _require_dependency("torch")
        X_values = self._prepare_features(X)
        with torch.no_grad():
            features = torch.tensor(X_values, dtype=torch.float32, device=self.device_)
            probabilities = torch.softmax(self.model_(features), dim=1).cpu().numpy()
        return probabilities

    def predict(self, X):
        probabilities = self.predict_proba(X)
        class_indices = probabilities.argmax(axis=1)
        return self.classes_[class_indices]


class FTTransformerClassifier(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        *,
        max_epochs: int = 5,
        batch_size: int = 128,
        learning_rate: float = 0.001,
        validation_fraction: float = 0.15,
        device: str = "auto",
        input_embed_dim: int = 32,
        num_attn_blocks: int = 4,
        num_heads: int = 8,
        random_state: int = 42,
    ):
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.validation_fraction = validation_fraction
        self.device = device
        self.input_embed_dim = input_embed_dim
        self.num_attn_blocks = num_attn_blocks
        self.num_heads = num_heads
        self.random_state = random_state

    def fit(self, X, y):
        _require_dependency("torch")
        try:
            from pytorch_tabular import TabularModel
            from pytorch_tabular.config import DataConfig, OptimizerConfig, TrainerConfig
            from pytorch_tabular.models.ft_transformer import FTTransformerConfig
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "'pytorch_tabular' is required for ft_transformer. Install it in the active environment first."
            ) from exc

        X_frame = pd.DataFrame(X).copy()
        X_frame = X_frame.astype(np.float32)
        y_array = np.asarray(y, dtype=np.int64)
        self.classes_ = np.unique(y_array)
        target_name = "__target__"
        train_frame = X_frame.copy()
        train_frame[target_name] = y_array

        validation_frame = None
        if 0.0 < self.validation_fraction < 0.5 and len(np.unique(y_array)) > 1:
            try:
                train_frame, validation_frame = train_test_split(
                    train_frame,
                    test_size=self.validation_fraction,
                    random_state=self.random_state,
                    stratify=y_array,
                )
            except ValueError:
                validation_frame = train_frame.copy()
        if validation_frame is None:
            validation_frame = train_frame.copy()

        accelerator = "gpu" if str(_resolve_device(self.device)).startswith("cuda") else "cpu"
        self.feature_names_in_ = list(X_frame.columns)
        data_config = DataConfig(
            target=[target_name],
            continuous_cols=self.feature_names_in_,
            categorical_cols=[],
            validation_split=0.0,
            normalize_continuous_features=True,
            num_workers=0,
        )
        trainer_config = TrainerConfig(
            batch_size=self.batch_size,
            max_epochs=self.max_epochs,
            accelerator=accelerator,
            devices=1,
            progress_bar="none",
            checkpoints=None,
            early_stopping=None,
            load_best=False,
            seed=self.random_state,
            trainer_kwargs={"enable_model_summary": False, "log_every_n_steps": 1},
        )
        optimizer_config = OptimizerConfig()
        model_config = FTTransformerConfig(
            task="classification",
            learning_rate=self.learning_rate,
            metrics=[],
            seed=self.random_state,
            input_embed_dim=self.input_embed_dim,
            num_attn_blocks=self.num_attn_blocks,
            num_heads=self.num_heads,
        )
        self.model_ = TabularModel(
            data_config=data_config,
            model_config=model_config,
            optimizer_config=optimizer_config,
            trainer_config=trainer_config,
            verbose=False,
            suppress_lightning_logger=True,
        )
        self.model_.fit(train=train_frame, validation=validation_frame)
        return self

    def predict_proba(self, X):
        X_frame = pd.DataFrame(X).copy()
        X_frame = X_frame.astype(np.float32)
        prediction_frame = self.model_.predict(X_frame, progress_bar="none")
        probability_columns = [column for column in prediction_frame.columns if column.endswith("_probability")]
        if not probability_columns:
            raise RuntimeError("FT-Transformer prediction output did not include probability columns.")
        return prediction_frame[probability_columns].to_numpy()

    def predict(self, X):
        X_frame = pd.DataFrame(X).copy()
        X_frame = X_frame.astype(np.float32)
        prediction_frame = self.model_.predict(X_frame, progress_bar="none")
        prediction_columns = [column for column in prediction_frame.columns if column.endswith("_prediction")]
        if not prediction_columns:
            raise RuntimeError("FT-Transformer prediction output did not include prediction columns.")
        return prediction_frame[prediction_columns[0]].to_numpy(dtype=np.int64)


class OptunaXGBoostClassifier(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        *,
        n_trials: int = 15,
        validation_fraction: float = 0.2,
        timeout: int | None = None,
        random_state: int = 42,
        n_jobs: int = -1,
        base_n_estimators: int = 250,
        tree_method: str | None = None,
        device: str | None = None,
    ):
        self.n_trials = n_trials
        self.validation_fraction = validation_fraction
        self.timeout = timeout
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.base_n_estimators = base_n_estimators
        self.tree_method = tree_method
        self.device = device

    def _build_estimator(self, trial_params: dict[str, Any]):
        try:
            from xgboost import XGBClassifier
        except ModuleNotFoundError as exc:
            raise RuntimeError("'xgboost' is required for optuna_xgboost.") from exc

        estimator_kwargs = {
            "objective": "multi:softprob",
            "eval_metric": "mlogloss",
            "n_estimators": int(trial_params.get("n_estimators", self.base_n_estimators)),
            "max_depth": int(trial_params.get("max_depth", 8)),
            "learning_rate": float(trial_params.get("learning_rate", 0.08)),
            "subsample": float(trial_params.get("subsample", 0.9)),
            "colsample_bytree": float(trial_params.get("colsample_bytree", 0.9)),
            "min_child_weight": float(trial_params.get("min_child_weight", 1.0)),
            "reg_alpha": float(trial_params.get("reg_alpha", 0.0)),
            "reg_lambda": float(trial_params.get("reg_lambda", 1.0)),
            "random_state": self.random_state,
            "n_jobs": self.n_jobs,
        }
        estimator_kwargs.update(
            resolve_xgboost_runtime_params(
                requested_device=self.device,
                requested_tree_method=self.tree_method,
            )
        )
        return XGBClassifier(**estimator_kwargs)

    def fit(self, X, y):
        try:
            import optuna
        except ModuleNotFoundError as exc:
            raise RuntimeError("'optuna' is required for optuna_xgboost.") from exc

        X_frame = pd.DataFrame(X).copy()
        y_array = np.asarray(y, dtype=np.int64)
        self.classes_ = np.unique(y_array)

        X_train, X_valid, y_train, y_valid = train_test_split(
            X_frame,
            y_array,
            test_size=self.validation_fraction,
            random_state=self.random_state,
            stratify=y_array,
        )

        def objective(trial):
            trial_params = {
                "n_estimators": trial.suggest_int("n_estimators", 150, 350),
                "max_depth": trial.suggest_int("max_depth", 4, 10),
                "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
                "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
                "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 8.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 1.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 5.0, log=True),
            }
            estimator = self._build_estimator(trial_params)
            estimator.fit(X_train, y_train)
            predictions = estimator.predict(X_valid)
            return float(f1_score(y_valid, predictions, average="macro", zero_division=0))

        sampler = optuna.samplers.TPESampler(seed=self.random_state)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(objective, n_trials=self.n_trials, timeout=self.timeout, show_progress_bar=False, catch=(Exception,))

        completed_trials = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
        if not completed_trials:
            raise RuntimeError("optuna_xgboost did not complete any successful trials.")

        self.best_params_ = dict(study.best_params)
        self.best_score_ = float(study.best_value)
        self.metadata_ = {
            "model": "optuna_xgboost",
            "best_params": _to_python_scalars(self.best_params_),
            "best_macro_f1": self.best_score_,
            "n_trials": int(len(study.trials)),
            "n_completed_trials": int(len(completed_trials)),
        }
        self.model_ = self._build_estimator(self.best_params_)
        self.model_.fit(X_frame, y_array)
        if hasattr(self.model_, "feature_importances_"):
            self.feature_importances_ = self.model_.feature_importances_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X)


class OptunaLightGBMClassifier(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        *,
        n_trials: int = 15,
        validation_fraction: float = 0.2,
        timeout: int | None = None,
        random_state: int = 42,
        n_jobs: int = -1,
        base_n_estimators: int = 250,
        class_weight: str | dict[str, float] | None = "balanced",
        device_type: str | None = None,
    ):
        self.n_trials = n_trials
        self.validation_fraction = validation_fraction
        self.timeout = timeout
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.base_n_estimators = base_n_estimators
        self.class_weight = class_weight
        self.device_type = device_type

    def _build_estimator(self, trial_params: dict[str, Any]):
        try:
            from lightgbm import LGBMClassifier
        except ModuleNotFoundError as exc:
            raise RuntimeError("'lightgbm' is required for optuna_lightgbm.") from exc

        estimator_kwargs = {
            "objective": "multiclass",
            "n_estimators": int(trial_params.get("n_estimators", self.base_n_estimators)),
            "learning_rate": float(trial_params.get("learning_rate", 0.08)),
            "max_depth": int(trial_params.get("max_depth", -1)),
            "num_leaves": int(trial_params.get("num_leaves", 31)),
            "min_child_samples": int(trial_params.get("min_child_samples", 20)),
            "subsample": float(trial_params.get("subsample", 0.9)),
            "colsample_bytree": float(trial_params.get("colsample_bytree", 0.9)),
            "reg_alpha": float(trial_params.get("reg_alpha", 0.0)),
            "reg_lambda": float(trial_params.get("reg_lambda", 0.0)),
            "class_weight": self.class_weight,
            "random_state": self.random_state,
            "n_jobs": self.n_jobs,
            "verbosity": -1,
        }
        estimator_kwargs.update(resolve_lightgbm_runtime_params(requested_device_type=self.device_type))
        return LGBMClassifier(**estimator_kwargs)

    def fit(self, X, y):
        try:
            import optuna
        except ModuleNotFoundError as exc:
            raise RuntimeError("'optuna' is required for optuna_lightgbm.") from exc

        X_frame = pd.DataFrame(X).copy()
        y_array = np.asarray(y, dtype=np.int64)
        self.classes_ = np.unique(y_array)

        X_train, X_valid, y_train, y_valid = train_test_split(
            X_frame,
            y_array,
            test_size=self.validation_fraction,
            random_state=self.random_state,
            stratify=y_array,
        )

        def objective(trial):
            trial_params = {
                "n_estimators": trial.suggest_int("n_estimators", 150, 400),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
                "max_depth": trial.suggest_int("max_depth", 4, 12),
                "num_leaves": trial.suggest_int("num_leaves", 16, 96),
                "min_child_samples": trial.suggest_int("min_child_samples", 10, 80),
                "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
                "reg_alpha": trial.suggest_float("reg_alpha", 1e-4, 1.0, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 5.0, log=True),
            }
            estimator = self._build_estimator(trial_params)
            estimator.fit(X_train, y_train)
            predictions = estimator.predict(X_valid)
            return float(f1_score(y_valid, predictions, average="macro", zero_division=0))

        sampler = optuna.samplers.TPESampler(seed=self.random_state)
        study = optuna.create_study(direction="maximize", sampler=sampler)
        study.optimize(objective, n_trials=self.n_trials, timeout=self.timeout, show_progress_bar=False, catch=(Exception,))

        completed_trials = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
        if not completed_trials:
            raise RuntimeError("optuna_lightgbm did not complete any successful trials.")

        self.best_params_ = dict(study.best_params)
        self.best_score_ = float(study.best_value)
        self.metadata_ = {
            "model": "optuna_lightgbm",
            "best_params": _to_python_scalars(self.best_params_),
            "best_macro_f1": self.best_score_,
            "n_trials": int(len(study.trials)),
            "n_completed_trials": int(len(completed_trials)),
        }
        self.model_ = self._build_estimator(self.best_params_)
        self.model_.fit(X_frame, y_array)
        if hasattr(self.model_, "feature_importances_"):
            self.feature_importances_ = self.model_.feature_importances_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X)
