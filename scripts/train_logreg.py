import argparse
import yaml
import os
import random

import numpy as np
import pandas as pd

from detector.model.logreg import (
    build_tfidf_features,
    train_logreg,
    save_artifact,
    save_predictions,
    save_metrics
)
from detector.utils.logging_setup import setup_logger


def parse_args():
    """
    Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed command-line arguments
        containing the path to the configuration file.
    """
    parser = argparse.ArgumentParser(
        description="TF-IDF + Logistic Regression baseline"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/logreg.yaml",
        help="Path to YAML config file",
    )
    return parser.parse_args()


def set_seed(seed):
    """
    Set random seed for reproducibility.
    """
    random.seed(seed)
    np.random.seed(seed)


def main():
    """
    Run TF-IDF + Logistic Regression baseline pipeline.

    Steps:
    - load configuration
    - set random seed
    - load train/test data
    - build TF-IDF features
    - train Logistic Regression model
    - save predictions, artifacts, and metrics

    Returns:
        None
    """
    logger = setup_logger("run_logreg")

    try:
        args = parse_args()
        with open(args.config, "r") as f:
            config = yaml.safe_load(f)

        seed = config["data"]['seed']
        set_seed(seed)

        logger.info("LogReg pipeline started")

        output_dir = config["output"]["dir"]
        os.makedirs(output_dir, exist_ok=True)

        train_df = pd.read_json(config["data"]["train_path"], lines=True)
        test_df = pd.read_json(config["data"]["test_path"], lines=True)

        X_train, X_test, vectorizer = build_tfidf_features(
            train_df["clean_text"],
            test_df["clean_text"],
            tfidf_config=config["tfidf"],
        )

        model, preds, metrics = train_logreg(
            X_train,
            train_df["label"],
            X_test,
            test_df["label"],
            model_config=config["model"],
        )

        save_predictions(
            test_df["label"],
            preds,
            os.path.join(output_dir, config["output"]["preds_name"]),
        )

        save_artifact(
            vectorizer,
            os.path.join(output_dir, config["output"]["vectorizer_name"]),
        )

        save_artifact(
            model,
            os.path.join(output_dir, config["output"]["model_name"]),
        )

        logger.info("LogReg pipeline finished successfully")

    except Exception:
        logger.exception("LogReg pipeline failed")
        raise


if __name__ == "__main__":
    main()
