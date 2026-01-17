import os
import json
import joblib

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from detector.utils.logging_setup import setup_logger

# Initialize module-level logger
logger = setup_logger(__name__)


def build_tfidf_features(train_text, test_text, tfidf_config):
    """
    Build TF-IDF feature representations for training and test datasets.

    This function initializes a TF-IDF vectorizer using parameters
    provided in the configuration, fits it on the training text,
    and transforms both training and test text into sparse feature matrices.

    Args:
        train_text: Iterable containing training text samples.
        test_text: Iterable containing test text samples.
        tfidf_config: Dictionary with TF-IDF configuration parameters
            (e.g., max_features, ngram_range).

    Returns:
        X_train: TF-IDF feature matrix for training data.
        X_test: TF-IDF feature matrix for test data.
        vectorizer: Fitted TfidfVectorizer instance.
    """
    logger.info("Building TF-IDF features")

    vectorizer = TfidfVectorizer(
        max_features=tfidf_config["max_features"],
        ngram_range=tuple(tfidf_config["ngram_range"]),
    )

    X_train = vectorizer.fit_transform(train_text)
    X_test = vectorizer.transform(test_text)

    logger.info(
        "TF-IDF built | train_shape=%s | test_shape=%s",
        X_train.shape,
        X_test.shape,
    )

    return X_train, X_test, vectorizer


def train_logreg(X_train, y_train, X_test, y_test, model_config):
    """
    Train a Logistic Regression classifier and evaluate its performance.

    The function trains a Logistic Regression model using the provided
    training features and labels, then evaluates it on the test set
    and computes standard classification metrics.

    Args:
        X_train: Feature matrix for training data.
        y_train: Labels for training data.
        X_test: Feature matrix for test data.
        y_test: Labels for test data.
        model_config: Dictionary with model hyperparameters
            (e.g., max_iter, solver).

    Returns:
        model: Trained LogisticRegression model.
        y_pred: Predicted labels for the test dataset.
        metrics: Dictionary containing evaluation metrics
            (accuracy and macro-F1 score).
    """
    logger.info("Training Logistic Regression")

    model = LogisticRegression(
        max_iter=model_config["max_iter"],
        solver=model_config.get("solver", "lbfgs"),
        n_jobs=-1,
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "macro_f1": f1_score(y_test, y_pred, average="macro"),
    }

    logger.info("Evaluation finished successfully")

    return model, y_pred, metrics


def save_artifact(obj, path):
    """
    Save a trained model or vectorizer to disk.

    This function ensures that the target directory exists
    before serializing the object using joblib.

    Args:
        obj: Python object to be saved (e.g., model or vectorizer).
        path: File path where the object will be stored.

    Returns:
        None
    """
    dir_path = os.path.dirname(path)
    if dir_path:
        os.makedirs(dir_path, exist_ok=True)

    joblib.dump(obj, path)
    logger.info("Artifact saved: %s", path)


def save_predictions(y_true, y_pred, path):
    """
    Save ground-truth labels and predictions to a CSV file.

    The resulting file can be used for further analysis,
    error inspection, or reporting.

    Args:
        y_true: True labels of the test dataset.
        y_pred: Predicted labels produced by the model.
        path: File path where the CSV file will be saved.

    Returns:
        None
    """
    dir_path = os.path.dirname(path)
    if dir_path:
        os.makedirs(dir_path, exist_ok=True)

    df = pd.DataFrame({"y_true": y_true, "y_pred": y_pred})
    df.to_csv(path, index=False)

    logger.info("Predictions saved: %s", path)
