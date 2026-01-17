import argparse
import yaml
import pandas as pd
import numpy as np

from detector.model.lstm import (
    prepare_text_sequences,
    build_lstm_model,
    train_lstm_model,
    save_lstm_outputs,
)
from detector.utils.logging_setup import setup_logger


def parse_args():
    """
    Parse command-line arguments for LSTM training.

    Returns:
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description="Train BiLSTM text classification model"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/lstm.yaml",
        help="Path to YAML configuration file",
    )
    return parser.parse_args()


def main():
    """
    Run LSTM training pipeline.

    Steps:
    - load configuration
    - load train/test datasets
    - prepare text sequences
    - build and train LSTM model
    - save predictions and model
    """
    logger = setup_logger("train_lstm")

    try:
        args = parse_args()
        with open(args.config, "r") as f:
            config = yaml.safe_load(f)

        logger.info("Loading datasets")

        train_df = pd.read_json(config["data"]["train_path"], lines=True)
        test_df = pd.read_json(config["data"]["test_path"], lines=True)

        X_train, X_test, y_train, y_test, tokenizer, num_classes = (
            prepare_text_sequences(
                train_df["clean_text"],
                test_df["clean_text"],
                train_df["label"],
                test_df["label"],
                max_words=config["tokenizer"]["max_words"],
                max_len=config["tokenizer"]["max_len"],
            )
        )

        model = build_lstm_model(
            max_words=config["tokenizer"]["max_words"],
            max_len=config["tokenizer"]["max_len"],
            embedding_dim=config["model"]["embedding_dim"],
            num_classes=num_classes,
        )

        train_lstm_model(
            model,
            X_train,
            y_train,
            X_test,
            y_test,
            epochs=config["training"]["epochs"],
            batch_size=config["training"]["batch_size"],
        )

        y_pred_probs = model.predict(X_test)
        y_pred_classes = np.argmax(y_pred_probs, axis=1)

        save_lstm_outputs(
            model=model,
            y_true=y_test.argmax(axis=1),
            y_pred=y_pred_classes,
            metadata=test_df["model"],
            output_dir=config["output"]["dir"],
        )

        logger.info("LSTM pipeline finished successfully")

    except Exception:
        logger.exception("LSTM pipeline failed")
        raise


if __name__ == "__main__":
    main()
