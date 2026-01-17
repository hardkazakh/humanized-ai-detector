# src/detector/model/lstm.py

import os
import pandas as pd

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Embedding,
    LSTM,
    Dense,
    Bidirectional,
    InputLayer,
)
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam

from detector.utils.logging_setup import setup_logger

logger = setup_logger(__name__)


def prepare_text_sequences(
    train_texts,
    test_texts,
    train_labels,
    test_labels,
    max_words,
    max_len,
):
    """
    Tokenize, vectorize, pad text sequences and encode labels.

    Args:
        train_texts: Cleaned training texts.
        test_texts: Cleaned test texts.
        train_labels: Training labels.
        test_labels: Test labels.
        max_words: Maximum vocabulary size.
        max_len: Maximum sequence length.

    Returns:
        X_train: Padded training sequences.
        X_test: Padded test sequences.
        y_train: One-hot encoded training labels.
        y_test: One-hot encoded test labels.
        tokenizer: Fitted Keras Tokenizer.
        num_classes: Number of unique classes.
    """
    logger.info("Initializing tokenizer")

    tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
    tokenizer.fit_on_texts(train_texts)

    X_train_seq = tokenizer.texts_to_sequences(train_texts)
    X_test_seq = tokenizer.texts_to_sequences(test_texts)

    X_train = pad_sequences(
        X_train_seq, maxlen=max_len, padding="post", truncating="post"
    )
    X_test = pad_sequences(
        X_test_seq, maxlen=max_len, padding="post", truncating="post"
    )

    num_classes = len(set(train_labels))

    y_train = to_categorical(train_labels, num_classes=num_classes)
    y_test = to_categorical(test_labels, num_classes=num_classes)

    logger.info(
        "Text prepared | train_shape=%s | test_shape=%s",
        X_train.shape,
        X_test.shape,
    )

    return X_train, X_test, y_train, y_test, tokenizer, num_classes


def build_lstm_model(
    max_words,
    max_len,
    embedding_dim,
    num_classes,
):
    """
    Build a Bidirectional LSTM classification model.

    Args:
        max_words: Vocabulary size.
        max_len: Input sequence length.
        embedding_dim: Dimension of word embeddings.
        num_classes: Number of output classes.

    Returns:
        Compiled Keras model.
    """
    logger.info("Building LSTM model")

    model = Sequential(
        [
            InputLayer(input_shape=(max_len,)),
            Embedding(
                input_dim=max_words,
                output_dim=embedding_dim,
                input_length=max_len,
            ),
            Bidirectional(LSTM(64, return_sequences=True)),
            Bidirectional(LSTM(32)),
            Dense(num_classes, activation="softmax"),
        ]
    )

    optimizer = Adam(learning_rate=0.00005)

    model.compile(
        loss="categorical_crossentropy",
        optimizer=optimizer,
        metrics=["accuracy"],
    )

    logger.info("Model compiled successfully")

    return model


def train_lstm_model(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    epochs,
    batch_size,
):
    """
    Train the LSTM model.

    Args:
        model: Compiled Keras model.
        X_train: Training sequences.
        y_train: Training labels.
        X_val: Validation sequences.
        y_val: Validation labels.
        epochs: Number of training epochs.
        batch_size: Batch size.

    Returns:
        Training history object.
    """
    logger.info("Starting LSTM training")

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
    )

    logger.info("Training finished")

    return history


def save_lstm_outputs(
    model,
    y_true,
    y_pred,
    metadata,
    output_dir,
):
    """
    Save model predictions and trained model.

    Args:
        model: Trained Keras model.
        y_true: True class labels.
        y_pred: Predicted class labels.
        metadata: Additional metadata (e.g., model type).
        output_dir: Directory to save outputs.

    Returns:
        None
    """
    os.makedirs(output_dir, exist_ok=True)

    df = pd.DataFrame(
        {
            "true_label": y_true,
            "predicted_label": y_pred,
            "model": metadata,
        }
    )

    preds_path = os.path.join(output_dir, "lstm_preds.csv")
    df.to_csv(preds_path, index=False)

    model_path = os.path.join(output_dir, "lstm_model.keras")
    model.save(model_path)

    logger.info("Predictions saved: %s", preds_path)
    logger.info("Model saved: %s", model_path)
