import pandas as pd
import yaml
from detector.model.deberta import train_and_evaluate


def main():
    with open("configs/deberta.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # Load train and test dataframes
    train_df = pd.read_json("data/interim/train_set.jsonl", lines=True)
    test_df = pd.read_json("data/interim/test_set.jsonl", lines=True)

    # train_df and test_df must be prepared beforehand
    train_and_evaluate(train_df[:10], test_df[:10], config)


if __name__ == "__main__":
    main()
