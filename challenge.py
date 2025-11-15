"""
End-to-end solution for Dataset 1 and Dataset 2.

Requirements (install via pip if needed):
    pip install numpy pandas scikit-learn matplotlib
"""

from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, learning_curve
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier


# -------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------

DATASET_1_PATH = "dataset_1.csv"
DATASET_2_PATH = "dataset_2.csv"

PLOTS_ROOT = Path("plots")
PLOTS_ROOT.mkdir(exist_ok=True)


# -------------------------------------------------------------------
# Data Generator / Preprocessing
# -------------------------------------------------------------------

class DataGenerator:
    """
    Handles:
      - loading CSV
      - basic EDA info printing
      - splitting into train/test
      - building preprocessing pipeline (imputer + scaler)
    """

    def __init__(self, data_path: str, target_col: str):
        self.data_path = Path(data_path)
        self.target_col = target_col
        self.df: Optional[pd.DataFrame] = None

    def load(self) -> pd.DataFrame:
        print(f"\n[DataGenerator] Loading data from {self.data_path} ...")
        self.df = pd.read_csv(self.data_path)
        print(f"[DataGenerator] Data shape: {self.df.shape}")
        return self.df

    def basic_info(self) -> None:
        if self.df is None:
            raise ValueError("Data not loaded yet. Call load() first.")
        print("\n[DataGenerator] Basic info:")
        print(self.df.head())
        print("\nDescribe:")
        print(self.df.describe(include="all"))
        print("\nMissing values per column:")
        print(self.df.isna().sum())
        print("\nTarget value counts:")
        print(self.df[self.target_col].value_counts())

    def get_features_and_target(self) -> Tuple[pd.DataFrame, pd.Series]:
        if self.df is None:
            raise ValueError("Data not loaded yet. Call load() first.")
        X = self.df.drop(columns=[self.target_col])
        y = self.df[self.target_col]
        return X, y

    def split(
        self,
        test_size: float = 0.2,
        random_state: int = 42,
        stratify: bool = True,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        X, y = self.get_features_and_target()
        stratify_y = y if stratify else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=stratify_y
        )
        print(
            f"\n[DataGenerator] Train shape: {X_train.shape}, Test shape: {X_test.shape}"
        )
        return X_train, X_test, y_train, y_test

    def build_preprocessor(
        self,
        selected_features: Optional[List[str]] = None,
    ) -> Tuple[ColumnTransformer, List[str]]:
        """
        Returns a ColumnTransformer that:
          - imputes missing values with median
          - standardises numeric features

        selected_features: if None, use all non-target columns.
        """
        if self.df is None:
            raise ValueError("Data not loaded yet. Call load() first.")

        if selected_features is None:
            numeric_features = self.df.drop(columns=[self.target_col]).columns.tolist()
        else:
            numeric_features = selected_features

        numeric_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        preprocessor = ColumnTransformer(
            transformers=[
                ("num", numeric_transformer, numeric_features),
            ]
        )

        print(f"[DataGenerator] Using features: {numeric_features}")
        return preprocessor, numeric_features


# -------------------------------------------------------------------
# Classifier Wrapper
# -------------------------------------------------------------------

class ClassifierWrapper:
    """
    Wraps a sklearn Pipeline (preprocessor + classifier).
    Provides fit/predict and feature importance helpers.
    """

    def __init__(self, name: str, pipeline: Pipeline, feature_names: List[str]):
        self.name = name
        self.pipeline = pipeline
        self.feature_names = feature_names

    def fit(self, X_train: pd.DataFrame, y_train: pd.Series) -> "ClassifierWrapper":
        print(f"\n[Classifier] Fitting model: {self.name}")
        self.pipeline.fit(X_train, y_train)
        return self

    def predict(self, X_test: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict(X_test)

    def get_feature_importances(self) -> Optional[Dict[str, float]]:
        """
        Works for:
          - linear models with coef_
          - tree-based models with feature_importances_
        When using Pipeline, we access the 'classifier' step.
        """
        clf = self.pipeline.named_steps.get("classifier", None)
        if clf is None:
            print(f"[Classifier] No 'classifier' step found in pipeline for {self.name}")
            return None

        # Linear models (e.g. LogisticRegression)
        if hasattr(clf, "coef_"):
            coef = np.ravel(clf.coef_)
            # Use absolute value of coefficients for importance
            importances = np.abs(coef)
            print(f"[Classifier] Using absolute coefficients for feature importance.")
        # Tree-based models (e.g. RandomForest)
        elif hasattr(clf, "feature_importances_"):
            importances = clf.feature_importances_
            print(f"[Classifier] Using feature_importances_ from tree-based model.")
        else:
            print(
                f"[Classifier] Model {self.name} does not expose feature importances."
            )
            return None

        importance_dict = dict(zip(self.feature_names, importances))
        # Sort descending by importance
        importance_dict = dict(
            sorted(importance_dict.items(), key=lambda kv: kv[1], reverse=True)
        )
        return importance_dict


# -------------------------------------------------------------------
# Evaluator
# -------------------------------------------------------------------

class Evaluator:
    """
    Handles metrics and plotting.
    """

    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def compute_and_print_metrics(
        self, y_true: pd.Series, y_pred: np.ndarray, model_name: str
    ) -> Dict[str, float]:
        acc = accuracy_score(y_true, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="weighted", zero_division=0
        )

        print(f"\n[Evaluator] Metrics for {model_name}:")
        print(f"  Accuracy : {acc:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall   : {recall:.4f}")
        print(f"  F1-score : {f1:.4f}")
        print("\nClassification report:")
        print(classification_report(y_true, y_pred, zero_division=0))

        return {
            "accuracy": acc,
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }

    def plot_confusion_matrix(
        self,
        y_true: pd.Series,
        y_pred: np.ndarray,
        model_name: str,
        filename: str,
    ) -> None:
        labels = sorted(pd.unique(y_true))
        cm = confusion_matrix(y_true, y_pred, labels=labels)

        fig, ax = plt.subplots(figsize=(5, 5))
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
        disp.plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"Confusion matrix: {model_name}")
        plt.tight_layout()

        save_path = self.output_dir / filename
        plt.savefig(save_path)
        plt.close()
        print(f"[Evaluator] Saved confusion matrix to {save_path}")

    def plot_feature_importances(
        self,
        feature_importances: Dict[str, float],
        title: str,
        filename: str,
        top_n: Optional[int] = None,
    ) -> None:
        if feature_importances is None or len(feature_importances) == 0:
            print("[Evaluator] No feature importances to plot.")
            return

        items = list(feature_importances.items())
        if top_n is not None:
            items = items[:top_n]

        features, values = zip(*items)

        plt.figure(figsize=(8, 5))
        y_pos = np.arange(len(features))
        plt.barh(y_pos, values)
        plt.yticks(y_pos, features)
        plt.gca().invert_yaxis()
        plt.xlabel("Importance")
        plt.title(title)
        plt.tight_layout()

        save_path = self.output_dir / filename
        plt.savefig(save_path)
        plt.close()
        print(f"[Evaluator] Saved feature importance plot to {save_path}")

    def plot_feature_subset_performance(
        self,
        subset_sizes: List[int],
        accuracies: List[float],
        title: str,
        filename: str,
    ) -> None:
        plt.figure(figsize=(6, 4))
        plt.plot(subset_sizes, accuracies, marker="o")
        plt.xlabel("Number of features")
        plt.ylabel("Accuracy")
        plt.title(title)
        plt.grid(True)
        plt.tight_layout()

        save_path = self.output_dir / filename
        plt.savefig(save_path)
        plt.close()
        print(f"[Evaluator] Saved feature-subset performance plot to {save_path}")

    def plot_learning_curve_from_data(
        self,
        train_sizes: np.ndarray,
        train_scores: np.ndarray,
        test_scores: np.ndarray,
        title: str,
        filename: str,
    ) -> None:
        train_mean = np.mean(train_scores, axis=1)
        train_std = np.std(train_scores, axis=1)
        test_mean = np.mean(test_scores, axis=1)
        test_std = np.std(test_scores, axis=1)

        plt.figure(figsize=(7, 5))
        plt.plot(train_sizes, train_mean, "o-", label="Training score")
        plt.plot(train_sizes, test_mean, "o-", label="Cross-validation score")

        plt.fill_between(
            train_sizes,
            train_mean - train_std,
            train_mean + train_std,
            alpha=0.15,
        )
        plt.fill_between(
            train_sizes,
            test_mean - test_std,
            test_mean + test_std,
            alpha=0.15,
        )

        plt.xlabel("Number of training samples")
        plt.ylabel("Accuracy")
        plt.title(title)
        plt.legend(loc="best")
        plt.grid(True)
        plt.tight_layout()

        save_path = self.output_dir / filename
        plt.savefig(save_path)
        plt.close()
        print(f"[Evaluator] Saved learning curve plot to {save_path}")


# -------------------------------------------------------------------
# Dataset 1 experiments
# -------------------------------------------------------------------

def run_dataset1_experiments():
    print("\n" + "=" * 70)
    print("Running experiments for DATASET 1")
    print("=" * 70)

    dg = DataGenerator(DATASET_1_PATH, target_col="label")
    df = dg.load()
    dg.basic_info()

    # Build preprocessor using ALL features initially
    preprocessor, feature_names = dg.build_preprocessor()

    # Train/test split
    X_train, X_test, y_train, y_test = dg.split(test_size=0.2, stratify=True)

    # Evaluator for Dataset 1
    evaluator = Evaluator(output_dir=PLOTS_ROOT / "dataset1")

    # ----------------------------------------------------------------
    # 1. Train a couple of models (Logistic Regression, Random Forest)
    # ----------------------------------------------------------------
    models: Dict[str, ClassifierWrapper] = {}

    # Logistic Regression (good baseline)
    log_reg = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )
    models["LogisticRegression"] = ClassifierWrapper(
        "LogisticRegression", log_reg, feature_names
    )

    # Random Forest (non-linear, can capture interactions)
    rf_clf = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(
                n_estimators=200, random_state=42
            )),
        ]
    )
    models["RandomForest"] = ClassifierWrapper(
        "RandomForest", rf_clf, feature_names
    )

    # ----------------------------------------------------------------
    # 2. Fit models, evaluate & get feature importances
    # ----------------------------------------------------------------
    best_model_name = None
    best_accuracy = -np.inf
    best_wrapper: Optional[ClassifierWrapper] = None

    for name, wrapper in models.items():
        wrapper.fit(X_train, y_train)
        y_pred = wrapper.predict(X_test)
        metrics = evaluator.compute_and_print_metrics(y_test, y_pred, name)
        evaluator.plot_confusion_matrix(
            y_test, y_pred, model_name=name, filename=f"confusion_{name}.png"
        )

        if metrics["accuracy"] > best_accuracy:
            best_accuracy = metrics["accuracy"]
            best_model_name = name
            best_wrapper = wrapper

    print(f"\n[Dataset 1] Best model on test set: {best_model_name} "
          f"(accuracy = {best_accuracy:.4f})")

    # ----------------------------------------------------------------
    # 3. Feature importance & feature-subset experiments
    # ----------------------------------------------------------------
    if best_wrapper is not None:
        importances = best_wrapper.get_feature_importances()
        evaluator.plot_feature_importances(
            importances,
            title=f"Feature importances ({best_model_name})",
            filename="feature_importances.png",
            top_n=None,  # show all
        )

        if importances is not None:
            # Rank features by importance
            ranked_features = list(importances.keys())
            subset_sizes = [len(ranked_features),
                            max(1, len(ranked_features) - 2),
                            max(1, len(ranked_features) - 4),
                            max(1, len(ranked_features) - 6)]
            subset_sizes = sorted(set(subset_sizes), reverse=True)

            subset_accuracies = []

            print("\n[Dataset 1] Feature subset experiments:")
            for k in subset_sizes:
                selected_feats = ranked_features[:k]
                print(f"\n  Using top {k} features: {selected_feats}")

                # Build a new preprocessor & model with only these features
                preproc_k, feats_k = dg.build_preprocessor(
                    selected_features=selected_feats
                )
                # For simplicity, reuse Logistic Regression as the model for subset tests
                subset_model = Pipeline(
                    steps=[
                        ("preprocessor", preproc_k),
                        ("classifier", LogisticRegression(max_iter=1000)),
                    ]
                )
                subset_wrapper = ClassifierWrapper(
                    f"LogReg_top_{k}", subset_model, feats_k
                )
                subset_wrapper.fit(X_train, y_train)
                y_pred_k = subset_wrapper.predict(X_test)
                metrics_k = evaluator.compute_and_print_metrics(
                    y_test, y_pred_k, f"LogReg_top_{k}"
                )
                subset_accuracies.append(metrics_k["accuracy"])

            evaluator.plot_feature_subset_performance(
                subset_sizes=subset_sizes,
                accuracies=subset_accuracies,
                title="Accuracy vs Number of Features (LogReg)",
                filename="feature_subset_accuracy.png",
            )


# -------------------------------------------------------------------
# Dataset 2 experiments
# -------------------------------------------------------------------

def run_dataset2_experiments():
    print("\n" + "=" * 70)
    print("Running experiments for DATASET 2")
    print("=" * 70)

    dg = DataGenerator(DATASET_2_PATH, target_col="label")
    df = dg.load()
    dg.basic_info()

    preprocessor, feature_names = dg.build_preprocessor()
    X_train, X_test, y_train, y_test = dg.split(test_size=0.25, stratify=True)

    evaluator = Evaluator(output_dir=PLOTS_ROOT / "dataset2")

    # ----------------------------------------------------------------
    # 1. Define a set of candidate models
    # ----------------------------------------------------------------
    models_pipelines: Dict[str, Pipeline] = {}

    models_pipelines["LogisticRegression"] = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    )

    models_pipelines["SVC_rbf"] = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", SVC(kernel="rbf", gamma="scale")),
        ]
    )

    models_pipelines["KNN_5"] = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", KNeighborsClassifier(n_neighbors=5)),
        ]
    )

    models_pipelines["RandomForest"] = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", RandomForestClassifier(
                n_estimators=200, random_state=42
            )),
        ]
    )

    # ----------------------------------------------------------------
    # 2. Fit, cross-validate and evaluate each model
    # ----------------------------------------------------------------
    best_model_name = None
    best_test_accuracy = -np.inf
    best_pipeline: Optional[Pipeline] = None

    for name, pipe in models_pipelines.items():
        print(f"\n[Dataset 2] === Model: {name} ===")
        # Cross-validation on training set
        cv_scores = cross_val_score(
            pipe, X_train, y_train, cv=5, scoring="accuracy", n_jobs=-1
        )
        print(f"  CV accuracy: mean={cv_scores.mean():.4f}, "
              f"std={cv_scores.std():.4f}")

        # Fit on full training set and evaluate on test set
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        metrics = evaluator.compute_and_print_metrics(y_test, y_pred, name)
        evaluator.plot_confusion_matrix(
            y_test, y_pred, model_name=name, filename=f"confusion_{name}.png"
        )

        if metrics["accuracy"] > best_test_accuracy:
            best_test_accuracy = metrics["accuracy"]
            best_model_name = name
            best_pipeline = pipe

    print(
        f"\n[Dataset 2] Best model on test set: {best_model_name} "
        f"(accuracy = {best_test_accuracy:.4f})"
    )

    # ----------------------------------------------------------------
    # 3. Learning curve for the best model & minimum datapoints for 70%
    # ----------------------------------------------------------------
    if best_pipeline is not None:
        X, y = dg.get_features_and_target()

        print("\n[Dataset 2] Computing learning curve for best model...")
        train_sizes, train_scores, test_scores = learning_curve(
            best_pipeline,
            X,
            y,
            cv=5,
            train_sizes=np.linspace(0.1, 1.0, 8),
            scoring="accuracy",
            n_jobs=-1,
        )

        evaluator.plot_learning_curve_from_data(
            train_sizes,
            train_scores,
            test_scores,
            title=f"Learning Curve ({best_model_name})",
            filename="learning_curve.png",
        )

        test_means = np.mean(test_scores, axis=1)

        # Find the smallest number of samples needed to reach >= 70% accuracy
        threshold = 0.70
        min_samples_for_threshold = None

        for n_samples, score in zip(train_sizes, test_means):
            print(f"  Train size: {n_samples:4d}, "
                  f"CV accuracy: {score:.4f}")
            if score >= threshold and min_samples_for_threshold is None:
                min_samples_for_threshold = int(n_samples)

        if min_samples_for_threshold is not None:
            print(
                f"\n[Dataset 2] Estimated minimum number of training samples "
                f"to reach >= {threshold*100:.0f}% accuracy: "
                f"{min_samples_for_threshold}"
            )
        else:
            print(
                f"\n[Dataset 2] Model never reached {threshold*100:.0f}% accuracy "
                f"in the explored training sizes."
            )


# -------------------------------------------------------------------
# Main entry point
# -------------------------------------------------------------------

if __name__ == "__main__":
    run_dataset1_experiments()
    run_dataset2_experiments()
    print("\nAll experiments finished. Check the 'plots/' folder for figures.")
