# Humanized AI Detector

A state-of-the-art machine learning project for detecting whether text is humanly-written or AI-generated. This project implements multiple classification models including DeBERTa, LSTM, and Logistic Regression to accurately distinguish between human and AI-generated content.

## 🎯 Project Overview

The Humanized AI Detector leverages advanced NLP techniques to classify text samples into multiple categories (human-written, AI-generated, or hybrid). The project provides a complete end-to-end pipeline including:

- **Data Preprocessing**: Text cleaning, normalization, and feature engineering
- **Multiple Models**: DeBERTa (transformer-based), LSTM (recurrent), and Logistic Regression (baseline)
- **Comprehensive Evaluation**: Metrics, predictions, and model comparisons
- **Production-Ready**: Modular architecture with logging and configuration management

## 📊 Model Performance

| Model | Accuracy | Macro F1 |
|-------|----------|----------|
| Logistic Regression (Baseline) | 93.48% | 0.9347 |
| DeBERTa v3 | - | - |
| LSTM | - | - |

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- Conda or pip for package management

### Installation

#### Option 1: Using Conda (Recommended)

```bash
conda env create -f environment.yml
conda activate humanized-ai
```

#### Option 2: Using pip

```bash
pip install -r requirements.txt
```

## 📁 Project Structure

```
humanized-ai-detector/
├── configs/                    # Configuration files for each model
│   ├── data.yaml              # Data preprocessing config
│   ├── deberta.yaml           # DeBERTa model configuration
│   ├── logreg.yaml            # Logistic Regression config
│   └── lstm.yaml              # LSTM model configuration
│
├── data/                       # Data directory
│   ├── raw/                   # Original dataset
│   │   └── dataset.jsonl      # Raw dataset in JSONL format
│   └── interim/               # Preprocessed data
│       ├── train_set.jsonl    # Training split
│       └── test_set.jsonl     # Test split
│
├── notebooks/                  # Jupyter notebooks
│   └── full_code.ipynb        # Complete implementation and analysis
│
├── results/                    # Model outputs and predictions
│   ├── deberta/               # DeBERTa results
│   │   ├── deberta_model.keras
│   │   └── deberta_preds.csv
│   ├── logreg/                # Logistic Regression results
│   │   ├── logreg_model.joblib
│   │   ├── metrics.json
│   │   ├── preds.csv
│   │   └── tfidf_vectorizer.joblib
│   └── lstm/                  # LSTM results
│       ├── lstm_model.keras
│       └── lstm_preds.csv
│
├── src/detector/              # Core package
│   ├── data/
│   │   └── preprocess.py      # Data preprocessing utilities
│   ├── eval/
│   │   └── evaluate.py        # Evaluation metrics
│   ├── inference/             # Inference modules
│   ├── model/
│   │   ├── deberta.py         # DeBERTa implementation
│   │   ├── logreg.py          # Logistic Regression implementation
│   │   └── lstm.py            # LSTM implementation
│   └── utils/
│       └── logging_setup.py   # Logging configuration
│
├── scripts/                    # Training and preprocessing scripts
│   ├── run_preprocess.py      # Run preprocessing pipeline
│   ├── train_deberta.py       # Train DeBERTa model
│   ├── train_logreg.py        # Train Logistic Regression
│   └── train_lstm.py          # Train LSTM model
│
├── pyproject.toml             # Project metadata
├── requirements.txt           # Python dependencies
├── environment.yml            # Conda environment file
└── README.md                  # This file
```

## 💻 Usage

### 1. Data Preprocessing

Start by preprocessing your raw dataset:

```bash
python scripts/run_preprocess.py --config configs/data.yaml
```

This script:
- Loads the raw JSONL dataset
- Cleans and normalizes text (removes URLs, HTML tags, normalizes whitespace)
- Computes text length features
- Splits data into train/test sets (80/20 split by default)
- Saves processed datasets to `data/interim/`

**Configuration** (`configs/data.yaml`):
```yaml
path: data/raw/dataset.jsonl          # Input dataset path
train_path: data/interim/train_set.jsonl
test_path: data/interim/test_set.jsonl
output_dir: data/interim
text_col: text                        # Column name for text
label_col: label                      # Column name for labels
test_size: 0.2                        # Test set proportion
random_state: 42                      # Reproducibility seed
```

### 2. Model Training

#### DeBERTa (Transformer-based)

```bash
python scripts/train_deberta.py
```

Features:
- Uses DeBERTa v3 base pre-trained model
- Supports backbone freezing with selective unfreezing
- Sequence length: 512 tokens
- Batch size: 16
- Learning rate: 5e-5

**Configuration** (`configs/deberta.yaml`):
```yaml
model:
  preset: deberta_v3_base_en
  num_classes: 3
  sequence_length: 512
  freeze_backbone: true               # Freeze all backbone layers
  train_last_n_layers: 2              # Unfreeze last N layers

training:
  batch_size: 16
  epochs: 1
  learning_rate: 5e-5
```

#### Logistic Regression (Baseline)

```bash
python scripts/train_logreg.py
```

Features:
- TF-IDF vectorization for text representation
- Fast training and inference
- Excellent baseline performance (93.48% accuracy)

#### LSTM (Recurrent Neural Network)

```bash
python scripts/train_lstm.py
```

Features:
- Bidirectional LSTM architecture
- Embedded word representations
- Captures sequential text patterns

### 3. Inference

Use trained models for predictions on new text:

```python
from src.detector.model.deberta import predict
from src.detector.model.logreg import predict_logistic_regression
from src.detector.model.lstm import predict_lstm

# Example: Make predictions with pre-trained models
text = "Your text here"

# DeBERTa
pred_deberta = predict(text, model_path="results/deberta/deberta_model.keras")

# Logistic Regression
pred_logreg = predict_logistic_regression(text, model_path="results/logreg/logreg_model.joblib")

# LSTM
pred_lstm = predict_lstm(text, model_path="results/lstm/lstm_model.keras")
```

## 🔧 Dependencies

### Core Libraries
- **tensorflow==2.19.0** - Deep learning framework
- **keras-nlp==0.21.1** - Pre-trained NLP models (DeBERTa, LSTM)
- **scikit-learn==1.6.1** - Logistic Regression and TF-IDF

### Data & Visualization
- **pandas==2.2.2** - Data manipulation
- **matplotlib==3.10.0** - Static visualizations
- **seaborn==0.13.2** - Statistical data visualization
- **wordcloud==1.9.4** - Word cloud generation

## 📈 Data Format

### Input Dataset (JSONL)

```json
{"text": "This is a sample text...", "label": 0}
{"text": "Another example text...", "label": 1}
```

### Output Predictions (CSV)

```csv
text,prediction,confidence,label
"Sample text...",0,0.95,human
"Another text...",1,0.87,ai_generated
```

## 🧪 Evaluation Metrics

The project computes the following evaluation metrics:

- **Accuracy**: Overall classification accuracy
- **Macro F1**: Macro-averaged F1 score (unweighted mean across classes)
- **Per-class Metrics**: Precision, Recall, F1 for each class
- **Confusion Matrix**: Visualization of prediction errors

## 📝 Text Preprocessing Pipeline

The preprocessing module (`src/detector/data/preprocess.py`) includes:

1. **Text Cleaning** (`clean_text`)
   - Unicode normalization (NFKC)
   - URL removal
   - HTML tag removal
   - Whitespace normalization

2. **Feature Engineering** (`count_words`)
   - Alphabetic word counting
   - Text length features

3. **Dataset Splitting** (`preprocess_data`)
   - Stratified train/test split
   - Reproducible splits with random seed

## 🔐 Logging

All components include comprehensive logging through `src/detector/utils/logging_setup.py`:

- INFO level: Pipeline progress and milestones
- ERROR/EXCEPTION level: Detailed error information
- Logs are displayed in console and can be configured to write to file

Example:
```python
from detector.utils.logging_setup import setup_logger

logger = setup_logger("my_module")
logger.info("Starting process")
logger.error("Something went wrong")
```

## 📚 Notebooks

- **full_code.ipynb**: Complete exploratory data analysis, preprocessing, model training, and evaluation in a single interactive notebook

## 🎓 Key Concepts

### DeBERTa
- **Decoding-enhanced BERT with Disentangled Attention**
- Pre-trained on large-scale corpus
- State-of-the-art performance on text classification tasks
- Efficient fine-tuning with selective layer unfreezing

### Logistic Regression
- Classical baseline model
- TF-IDF feature representation
- Fast training and inference
- Excellent interpretability

### LSTM
- Long Short-Term Memory networks
- Captures long-range dependencies in text
- Bidirectional for context from both directions
- Good balance between performance and speed

## 🤝 Contributing

Contributions are welcome! Please follow these guidelines:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📧 Contact & Support

For questions, issues, or suggestions:
- Create an issue in the repository
- Submit a pull request with improvements
- Contact the project maintainers

## 🙏 Acknowledgments

- **TensorFlow/Keras** community for excellent deep learning tools
- **Keras NLP** for pre-trained transformer models
- **Scikit-learn** for machine learning utilities
- **SDU (Suleyman Demirel University)** for scientific project support

## 📊 Citation

If you use this project in your research, please cite:

```bibtex
@INPROCEEDINGS{11318272,
  author={Sharimbayev, Batyr and Kazin, Aiken and Kadyrov, Shirali},
  booktitle={2025 International Conference on Computational Intelligence and Knowledge Economy (ICCIKE)}, 
  title={Multi-Class Detection of Humanized AI Text Using Machine Learning and Transformer Models}, 
  year={2025},
  pages={127-131},
  keywords={Logistic regression; Computational modeling; Prevention and mitigation; Large language models; Text categorization; Pipelines; Text detection; Transformers; Natural language processing; Artificial intelligence; AI-generated text detection; humanized AI text; text classification; machine learning; deep learning; LSTM; DeBERTa; natural language processing},
  doi={10.1109/ICCIKE67021.2025.11318272}
}
```

**Paper**: [Multi-Class Detection of Humanized AI Text Using Machine Learning and Transformer Models](https://doi.org/10.1109/ICCIKE67021.2025.11318272)  
**Conference**: 2025 International Conference on Computational Intelligence and Knowledge Economy (ICCIKE)

## 🔄 Version History

- **v0.1.0** (Current) - Initial release with DeBERTa, LSTM, and Logistic Regression models

---

**Last Updated**: January 2026

Happy classifying! 🚀
