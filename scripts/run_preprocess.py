# scripts/run_preprocess.py

import argparse
import yaml
import pandas as pd

from detector.data.preprocess import (
    preprocess_data,
    save_splits,
)
from detector.utils.logging_setup import setup_logger


def parse_args():
    """
    Parse command-line arguments for the preprocessing script.

    This function defines and parses CLI arguments required to run
    the preprocessing pipeline.

    Returns:
        Parsed command-line arguments object.
    """
    parser = argparse.ArgumentParser(
        description="Run text preprocessing pipeline"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/data.yaml",
        help="Path to preprocessing config file",
    )
    return parser.parse_args()


def main():
    """
    Entry point for the preprocessing pipeline.

    This function performs the following steps:
    1. Parse command-line arguments
    2. Load preprocessing configuration from YAML
    3. Load raw dataset from disk
    4. Run text preprocessing and dataset splitting
    5. Save processed train and test splits

    Any errors during execution are logged and re-raised.
    """
    logger = setup_logger("run_preprocess")

    try:
        args = parse_args()

        logger.info("Loading config: %s", args.config)
        with open(args.config, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

        logger.info("Loading raw dataset")
        df = pd.read_json(
            config["path"],
            lines=True,
        )

        logger.info("Running preprocessing pipeline")
        train_df, test_df = preprocess_data(
            df=df,
            text_col=config["text_col"],
            label_col=config["label_col"],
            test_size=config["test_size"],
            random_state=config["random_state"],
        )

        logger.info("Saving processed datasets")
        save_splits(
            train_df=train_df,
            test_df=test_df,
            output_dir=config["output_dir"],
        )

        logger.info("Preprocessing pipeline finished successfully")

    except Exception:
        logger.exception("Preprocessing pipeline failed")
        raise


if __name__ == "__main__":
    main()
