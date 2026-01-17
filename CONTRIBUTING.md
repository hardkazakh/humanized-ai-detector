# Contributing to Humanized AI Detector

Thank you for your interest in contributing! This document provides guidelines and instructions for contributing to the project.

## Code of Conduct

Please be respectful and constructive in all interactions with other contributors and maintainers.

## How to Contribute

### Reporting Issues

- **Check existing issues** before creating a new one to avoid duplicates
- **Provide clear descriptions** of the problem or suggestion
- **Include steps to reproduce** bugs if applicable
- **Share your environment** (Python version, OS, GPU/CPU info)
- **Attach logs or error messages** if relevant

### Submitting Changes

1. **Fork the repository** on GitHub

2. **Clone your fork locally**
   ```bash
   git clone https://github.com/YOUR_USERNAME/humanized-ai-detector.git
   cd humanized-ai-detector
   ```

3. **Create a new branch** for your feature or fix
   ```bash
   git checkout -b feature/your-feature-name
   # or
   git checkout -b fix/your-bug-fix
   ```

4. **Set up development environment**
   ```bash
   conda env create -f environment.yml
   conda activate humanized-ai
   # or
   pip install -r requirements.txt
   ```

5. **Make your changes**
   - Write clean, readable code
   - Follow existing code style and conventions
   - Add docstrings to functions and classes
   - Include type hints where appropriate

6. **Test your changes**
   ```bash
   # Run preprocessing
   python scripts/run_preprocess.py --config configs/data.yaml
   
   # Train models
   python scripts/train_deberta.py
   python scripts/train_logreg.py
   python scripts/train_lstm.py
   ```

7. **Commit your changes**
   ```bash
   git add .
   git commit -m "Clear, descriptive commit message"
   ```

8. **Push to your fork**
   ```bash
   git push origin feature/your-feature-name
   ```

9. **Open a Pull Request** on GitHub
   - Provide a clear title and description
   - Reference any related issues
   - Include before/after results if applicable

## Coding Standards

- **Python**: Follow [PEP 8](https://pep8.org/) style guidelines
- **Docstrings**: Use Google-style docstrings
- **Type Hints**: Use type annotations for better code clarity
- **Logging**: Use the project's logging setup for all messages
- **Comments**: Write meaningful comments for complex logic

### Example Function:

```python
def classify_text(text: str, model_path: str) -> dict:
    """
    Classify text using a trained model.
    
    Args:
        text: Input text to classify.
        model_path: Path to the trained model file.
    
    Returns:
        Dictionary containing:
            - 'label': Predicted class (0, 1, or 2)
            - 'confidence': Confidence score (0-1)
            - 'class_name': Human-readable class name
    
    Raises:
        FileNotFoundError: If model file doesn't exist.
        ValueError: If text is empty.
    """
    pass
```

## Pull Request Guidelines

- **Keep PRs focused** - One feature or fix per PR
- **Test thoroughly** - Include test results or screenshots
- **Update documentation** - Modify README or docs as needed
- **Keep commits clean** - Use meaningful commit messages
- **Be responsive** - Address review comments promptly

## Project Structure

Before making changes, familiarize yourself with:

```
src/detector/
├── data/          # Data preprocessing
├── model/         # Model implementations
├── eval/          # Evaluation utilities
├── inference/     # Inference modules
└── utils/         # Helper functions

scripts/           # Executable training scripts
configs/           # YAML configuration files
notebooks/         # Jupyter notebooks
```

## Areas for Contribution

- **New Models**: Implement additional classification models
- **Data Augmentation**: Add text augmentation techniques
- **Inference API**: Build REST/GraphQL API for predictions
- **Documentation**: Improve docs, tutorials, examples
- **Performance**: Optimize code for speed and memory
- **Testing**: Add unit and integration tests
- **Bug Fixes**: Fix issues in existing code

## Development Tips

- Use `scripts/run_preprocess.py` to preprocess data
- Use YAML configs for experiment configuration
- Use the logging setup from `utils/logging_setup.py`
- Store trained models in `results/` directory
- Document any new configuration options

## Release Process

Maintainers will handle versioning using semantic versioning:
- **MAJOR**: Breaking API changes
- **MINOR**: New features (backwards compatible)
- **PATCH**: Bug fixes

## Questions or Need Help?

- Open an issue with the "question" label
- Check existing issues and discussions
- Review the README.md for setup instructions

## License

By contributing, you agree that your contributions will be licensed under the same MIT License as the project.

---

Thank you for contributing to making Humanized AI Detector better! 🎉
