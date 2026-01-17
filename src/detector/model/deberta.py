import os

import pandas as pd
import tensorflow as tf
import keras_nlp
from tensorflow.keras.optimizers import Adam

from detector.utils.logging_setup import setup_logger

# ---------------------------------------------------------------------
# Initialize module-level logger
# ---------------------------------------------------------------------
logger = setup_logger(__name__)


# ---------------------------------------------------------------------
# Dataset utilities
# ---------------------------------------------------------------------
def create_dataset(texts, labels, num_classes, batch_size):
    """
    Create a TensorFlow dataset for text classification.
    """
    try:
        logger.info("Creating dataset (batch_size=%s, num_classes=%s)", batch_size, num_classes)

        labels = tf.keras.utils.to_categorical(labels, num_classes=num_classes)

        dataset = tf.data.Dataset.from_tensor_slices((texts, labels))
        dataset = (
            dataset
            .shuffle(buffer_size=len(texts))
            .batch(batch_size)
            .prefetch(tf.data.AUTOTUNE)
        )

        logger.info("Dataset created successfully")
        return dataset

    except Exception as e:
        logger.exception("Failed to create dataset")
        raise


# ---------------------------------------------------------------------
# Model utilities
# ---------------------------------------------------------------------
def build_deberta_classifier(config):
    """
    Build and compile DeBERTa-v3 classifier.
    """
    try:
        logger.info("Building DeBERTa classifier with preset=%s", config["model"]["preset"])

        preprocessor = keras_nlp.models.DebertaV3Preprocessor.from_preset(
            config["model"]["preset"],
            sequence_length=config["model"]["sequence_length"],
        )

        model = keras_nlp.models.DebertaV3Classifier.from_preset(
            config["model"]["preset"],
            num_classes=config["model"]["num_classes"],
            activation="softmax",
            preprocessor=preprocessor,
        )

        if config["model"]["freeze_backbone"]:
            logger.info("Freezing backbone layers")
            for layer in model.backbone.layers:
                layer.trainable = False

            n_layers = config["model"]["train_last_n_layers"]
            logger.info("Unfreezing last %s backbone layers", n_layers)
            for layer in model.backbone.layers[-n_layers:]:
                layer.trainable = True

        model.compile(
            optimizer=Adam(
                learning_rate=float(config["training"]["learning_rate"])
            ),
            loss=tf.keras.losses.CategoricalCrossentropy(
                from_logits=False
            ),
            metrics=["accuracy"],
        )

        logger.info("Model compiled successfully")
        return model

    except Exception as e:
        logger.exception("Failed to build DeBERTa classifier")
        raise


# ---------------------------------------------------------------------
# Training & evaluation
# ---------------------------------------------------------------------
def train_and_evaluate(train_df, test_df, config):
    """
    Train model and save predictions.
    """
    try:
        logger.info("Starting training pipeline")
        tf.get_logger().setLevel("ERROR")

        model = build_deberta_classifier(config)
        model.summary()

        train_dataset = create_dataset(
            train_df["clean_text"],
            train_df["label"],
            num_classes=config["model"]["num_classes"],
            batch_size=config["training"]["batch_size"],
        )

        test_dataset = create_dataset(
            test_df["clean_text"],
            test_df["label"],
            num_classes=config["model"]["num_classes"],
            batch_size=config["training"]["batch_size"],
        )

        logger.info(
            "Training started (epochs=%s, batch_size=%s)",
            config["training"]["epochs"],
            config["training"]["batch_size"],
        )

        model.fit(
            train_dataset,
            validation_data=test_dataset,
            epochs=config["training"]["epochs"],
        )

        logger.info("Training completed")

        save_predictions(
            test_df,
            model,
            config["output"]["preds_path"],
        )

        model.save(config["output"]["model_path"])
        logger.info("Model saved to %s", config["output"]["model_path"])

        return model

    except Exception as e:
        logger.exception("Training pipeline failed")
        raise


def save_predictions(test_df, model, output_path):
    """
    Generate predictions and save to CSV.
    """
    try:
        logger.info("Generating predictions")

        dir_path = os.path.dirname(output_path)
        if dir_path:
            os.makedirs(dir_path, exist_ok=True)

        probs = model.predict(test_df["clean_text"])
        preds = probs.argmax(axis=1)

        predictions_df = pd.DataFrame({
            "true_label": test_df["label"],
            "predicted_label": preds,
            "model": test_df["model"],
        })

        predictions_df.to_csv(output_path, index=False)
        logger.info("Predictions saved to %s", output_path)

    except Exception:
        logger.exception("Failed to save predictions")
        raise

