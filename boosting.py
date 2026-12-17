from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import roc_auc_score

from typing import Optional
from tqdm.auto import tqdm

from sklearn.base import ClassifierMixin

import matplotlib.pyplot as plt
from collections.abc import Iterable



class Boosting(ClassifierMixin):
    def __init__(
        self,
        base_model_class=DecisionTreeRegressor,
        base_model_params: Optional[dict] = None,
        n_estimators: int = 20,
        learning_rate: float = 0.05,
        random_state: int | None = None,
        verbose: bool = False,
        early_stopping_rounds: int | None = 0,
        eval_metric: str | None = "train_loss",
        goss: bool = False,
        goss_k: float = 0.2,
        subsample: float = 1.0,
        rsm: float = 1.0,
        cat_features: Iterable | None = None,
        quantization_type: str | None = None,
        nbins: int = 255
    ):
        super().__init__()
        self.base_model_class = base_model_class
        self.base_model_params = {} if base_model_params is None else base_model_params
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.verbose = verbose
        self.early_stopping_rounds = early_stopping_rounds
        self.eval_metric = eval_metric
        self.goss = goss
        self.goss_k = goss_k
        self.subsample = subsample
        self.rsm = rsm
        self.cat_features = cat_features
        self.quantization_type = quantization_type
        self.nbins = nbins
        self.bin_edges = {}
        self.models = []
        self.gammas = []
        self.history = defaultdict(list)
        self.classes_ = np.array([-1, 1])
        self.sigmoid = lambda x: 1 / (1 + np.exp(-x))
        self.loss_fn = lambda y, z: -np.log(self.sigmoid(y * z)).mean()
        self.loss_derivative = lambda y, z: y - self.sigmoid(z)
        self.feature_importances_ = None


    def partial_fit(self, X: np.ndarray, y: np.ndarray):
    
        if not hasattr(self, "y_pred"):
            self.y_pred = np.zeros(X.shape[0])

        residuals = y - self.sigmoid(self.y_pred)

        model = self.base_model_class(**self.base_model_params)
        model.fit(X, residuals)

        new_pred = model.predict(X)
        gamma = self.find_optimal_gamma(y, self.y_pred, new_pred)

        self.y_pred += self.learning_rate * gamma * new_pred

        self.models.append(model)
        self.gammas.append(gamma)

        self.history["train_loss"].append(self.loss_fn(y, self.y_pred))


    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        eval_set: tuple[np.ndarray, np.ndarray] | None = None,
        use_best_model: bool = False
    ):
        self.y_pred = np.zeros(X_train.shape[0])
        best_score = -np.inf
        best_iter = 0
        rounds_no_improve = 0

        estimator_range = range(self.n_estimators)
        if self.verbose:
            from tqdm.auto import tqdm
            estimator_range = tqdm(estimator_range)

        for i in estimator_range:
            self.partial_fit(X_train, y_train)

            if eval_set is not None and self.eval_metric is not None:
                X_val, y_val = eval_set
                if self.eval_metric == "roc_auc":
                    score = roc_auc_score(y_val == 1, self.predict_proba(X_val)[:, 1])
                else:
                    score = -self.history[self.eval_metric][-1]

                if score > best_score:
                    best_score = score
                    best_iter = i
                    rounds_no_improve = 0

                else:
                    rounds_no_improve += 1

                if self.early_stopping_rounds and rounds_no_improve >= self.early_stopping_rounds:
                    if self.verbose:
                        print(f"Early stopping at iteration {i + 1}")

                    break

        if use_best_model and self.early_stopping_rounds:
            cutoff = best_iter + 1
            self.models = self.models[:cutoff]
            self.gammas = self.gammas[:cutoff]

            for key in self.history:
                self.history[key] = self.history[key][:cutoff]


    def find_optimal_gamma(self, y: np.ndarray, old_predictions: np.ndarray, new_predictions: np.ndarray) -> float:
        gammas = np.linspace(start=0, stop=1, num=100)
        losses = [
            self.loss_fn(y, old_predictions + gamma * new_predictions)
            for gamma in gammas
        ]

        return gammas[np.argmin(losses)]

    def score(self, X: np.ndarray, y: np.ndarray):
        return roc_auc_score(y == 1, self.predict_proba(X)[:, 1])
    
    def plot_history(self, keys: str | Iterable[str]):
        if isinstance(keys, str):
            keys = [keys]

        for key in keys:
            if key in self.history:
                plt.plot(self.history[key], label=key)

        plt.xlabel("Iteration")
        plt.ylabel("Metric")
        plt.legend()
        plt.grid(True)
        plt.show()

    def _cat_fit(self, X, y):
        if self.cat_features is None:
            return
        self.cat_maps = {}

        for col in self.cat_features:
            cats = np.unique(X[:, col])
            self.cat_maps[col] = {c: y[X[:, col] == c].mean() for c in cats}

    def _cat_transform(self, X):
        if self.cat_features is None:
            return X
        
        X_enc = X.copy()
        for col in self.cat_features:
            mapping = self.cat_maps[col]
            X_enc[:, col] = np.vectorize(lambda v: mapping.get(v, 0.0))(X[:, col])

        return X_enc

    def compute_feature_importances(self, n_features):
        importances = np.zeros(n_features)

        for model, gamma in zip(self.models, self.gammas):
            importances += gamma * model.feature_importances_

        importances /= importances.sum()
        self.feature_importances_ = importances

        return self.feature_importances_

    def predict_proba(self, X):
        pred = np.zeros(X.shape[0])

        for model, gamma in zip(self.models, self.gammas):
            pred += self.learning_rate * gamma * model.predict(X)

        prob_pos = 1 / (1 + np.exp(-pred))
        prob_neg = 1 - prob_pos

        return np.vstack([prob_neg, prob_pos]).T


class Quantizer:
    def __init__(self, quantization_type="uniform", nbins=32, cat_features=None):
        self.quantization_type = quantization_type
        self.nbins = nbins
        self.cat_features = cat_features
        self.borders_ = []

    def fit_transform(self, X, y=None):
        return self.fit(X, y).transform(X)
    
    def fit(self, X, y=None):
        if self.quantization_type == "piecewise" and y is None:
            raise ValueError("y must be provided for piecewise quantization")

        X = X.copy()
        self.borders_ = []
        for col in range(X.shape[1]):
            if self.cat_features and col in self.cat_features:
                self.borders_.append(None)
                continue

            col_values = X[:, col].astype(float)
            borders = None

            if self.quantization_type == "uniform":
                borders = np.linspace(col_values.min(), col_values.max(), self.nbins + 1)[1:-1]

            elif self.quantization_type == "quantile":
                borders = np.quantile(col_values, np.linspace(0, 1, self.nbins + 1))[1:-1]

            elif self.quantization_type == "piecewise":
                if y is None:
                    raise ValueError("y must be provided for piecewise quantization")

                borders = np.quantile(col_values, np.linspace(0, 1, self.nbins + 1))[1:-1]
            
            self.borders_.append(borders)

        return self

    def transform(self, X):
        X = X.copy()
        for col, borders in enumerate(self.borders_):
            if borders is None:
                continue
            X[:, col] = np.digitize(X[:, col].astype(float), borders)

        return X


class BoostingWithDART(Boosting):
    def __init__(self, dart=False, dropout_rate=0.05, **kwargs):
        super().__init__(**kwargs)
        self.dart = dart
        self.dropout_rate = dropout_rate

    def partial_fit(self, X: np.ndarray, y: np.ndarray):
        if not hasattr(self, "y_pred"):
            self.y_pred = np.zeros(X.shape[0])

        if self.dart and len(self.models) > 0:
            mask = np.random.rand(len(self.models)) > self.dropout_rate
            if mask.sum() == 0:
                mask[np.random.randint(len(mask))] = True
            y_pred_used = sum(self.learning_rate * gamma * model.predict(X)
                              for model, gamma, m in zip(self.models, self.gammas, mask) if m)
            k = len(self.models) - mask.sum()

        else:
            y_pred_used = self.y_pred
            k = 0

        residuals = y - self.sigmoid(y_pred_used)

        model = self.base_model_class(**self.base_model_params)
        model.fit(X, residuals)
        new_pred = model.predict(X)

        gamma = self.find_optimal_gamma(y, y_pred_used, new_pred)

        if self.dart and k > 0:
            self.y_pred = self.y_pred * (k / (k + 1)) + self.learning_rate * gamma * new_pred / (k + 1)
        else:
            self.y_pred += self.learning_rate * gamma * new_pred

        self.models.append(model)
        self.gammas.append(gamma)

        self.history["train_loss"].append(self.loss_fn(y, self.y_pred))


class BoostingWithBootstrap(Boosting):
    def __init__(self, subsample=1.0, bagging_temperature=1.0, bootstrap_type='Bernoulli', **kwargs):
        super().__init__(**kwargs)
        self.subsample = subsample
        self.bagging_temperature = bagging_temperature
        self.bootstrap_type = bootstrap_type

    def partial_fit(self, X, y):
        n_samples = X.shape[0]

        if self.bootstrap_type == 'Bernoulli' and self.subsample < 1.0:
            mask = np.random.rand(n_samples) < self.subsample
            X_sampled = X[mask]
            y_sampled = y[mask]
            idx_sampled = np.where(mask)[0]

        elif self.bootstrap_type == 'Bayesian' and self.subsample < 1.0:
            weights = (-np.log(np.random.rand(n_samples))) ** self.bagging_temperature
            sample_size = int(n_samples * self.subsample)
            indices = np.random.choice(n_samples, size=sample_size, replace=True, p=weights/weights.sum())
            
            X_sampled = X[indices]
            y_sampled = y[indices]

            idx_sampled = indices

        else:
            X_sampled = X
            y_sampled = y

            idx_sampled = np.arange(n_samples)

        if not hasattr(self, "y_pred"):
            self.y_pred = np.zeros(n_samples)

        residuals_sampled = y_sampled - self.sigmoid(self.y_pred[idx_sampled])

        model = self.base_model_class(**self.base_model_params)
        model.fit(X_sampled, residuals_sampled)

        new_pred = model.predict(X)
        gamma = self.find_optimal_gamma(y, self.y_pred, new_pred)

        self.y_pred += self.learning_rate * gamma * new_pred

        self.models.append(model)
        self.gammas.append(gamma)
        self.history["train_loss"].append(self.loss_fn(y, self.y_pred))


class BoostingGOSS(Boosting):
    def __init__(self, n_estimators=100, learning_rate=0.1,
                 goss=False, goss_k=0.2, subsample=0.3, **kwargs):
        super().__init__(n_estimators=n_estimators, learning_rate=learning_rate, **kwargs)
       
        self.goss = goss
        self.goss_k = goss_k
        self.subsample = subsample

    def partial_fit(self, X, y):
        n_samples = X.shape[0]
        if not hasattr(self, "y_pred"):
            self.y_pred = np.zeros(n_samples)

        residuals = y - self.sigmoid(self.y_pred)

        if self.goss:
            n_top = int(self.goss_k * n_samples)
            top_idx = np.argsort(np.abs(residuals))[-n_top:]
            rest_idx = np.setdiff1d(np.arange(n_samples), top_idx)
            n_rest = int(self.subsample * len(rest_idx))
            sampled_rest = np.random.choice(rest_idx, size=n_rest, replace=False)
            idx_sampled = np.concatenate([top_idx, sampled_rest])
            weight_factor = (len(rest_idx) / n_rest) if n_rest > 0 else 1.0

        else:
            idx_sampled = np.arange(n_samples)
            weight_factor = 1.0

        X_sampled = X[idx_sampled]
        residuals_sampled = residuals[idx_sampled] * weight_factor

        model = self.base_model_class(**self.base_model_params)
        model.fit(X_sampled, residuals_sampled)

        new_pred_full = np.zeros(n_samples)
        new_pred_full[:,] = model.predict(X)

        gamma = self.find_optimal_gamma(y, self.y_pred, new_pred_full)
        self.y_pred += self.learning_rate * gamma * new_pred_full

        self.models.append((model, np.ones(X.shape[1], dtype=bool)))
        self.gammas.append(gamma)
        self.history["train_loss"].append(self.loss_fn(y, self.y_pred))


def predict_proba_unified(boosting, X):
    y_pred = np.zeros(X.shape[0])
    for item, gamma in zip(boosting.models, boosting.gammas):
        if isinstance(item, tuple):
            model, feature_mask = item
            y_pred += boosting.learning_rate * gamma * model.predict(X[:, feature_mask])
        else:
            y_pred += boosting.learning_rate * gamma * item.predict(X)
    probs = 1 / (1 + np.exp(-y_pred))
    
    return np.vstack([1 - probs, probs]).T