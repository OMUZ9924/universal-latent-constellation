# Contributing to Universal Latent Constellation

Thank you for your interest in contributing!

## Development Setup

```bash
git clone https://github.com/OMUZ9924/universal-latent-constellation.git
cd universal-latent-constellation
pip install -r requirements.txt
```

## Running Tests

```bash
python -m pytest tests/ -v
```

## Code Style

- Follow PEP 8
- Use type hints for function signatures
- Add docstrings for public functions

## Pull Request Process

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/my-feature`)
3. Commit your changes
4. Push to your fork and open a Pull Request

## Areas for Contribution

- Real Sentinel-1/2 data integration
- ONNX model export for edge deployment
- Additional GNN architectures (GAT, GIN)
- Quantization benchmarks
- Constellation simulation improvements
