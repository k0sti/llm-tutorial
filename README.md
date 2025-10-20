# LLM Tutorial - Simple Transformer Language Model in Rust

A from-scratch implementation of a transformer-based language model in Rust, built for educational purposes.

## Project Status

**Phase 1 Complete** ✓ (Architecture Implementation)
- Neural network layers (Linear, LayerNorm, GELU, Dropout)
- Multi-head self-attention mechanism
- Transformer blocks with residual connections
- Complete TransformerLM architecture
- Character-level tokenizer
- Data loading utilities

**Phase 2 Complete** ✓ (Training & Inference)
- Training loop with gradient computation
- Adam optimizer with momentum
- Text generation with temperature, top-k, and top-p sampling
- Model checkpoint save/load functionality

## Architecture

The model implements a standard decoder-only transformer architecture:

```
Input Tokens
    ↓
Token Embeddings + Positional Embeddings
    ↓
[Transformer Block] × N layers
    ├─ Multi-Head Self-Attention (with causal mask)
    ├─ Layer Normalization
    ├─ Feedforward Network (Linear → GELU → Linear)
    └─ Residual Connections
    ↓
Final Layer Normalization
    ↓
Linear Projection to Vocabulary
    ↓
Output Logits
```

### Key Components

- **Multi-Head Attention**: Scaled dot-product attention with multiple heads
- **Feedforward Network**: Two-layer MLP with GELU activation
- **Layer Normalization**: Normalizes activations across features
- **Causal Masking**: Ensures autoregressive property for text generation
- **Character-Level Tokenization**: Simple tokenizer for MVP

## Usage

### Demo the Model
```bash
cargo run -- demo
```

### Train the Model
Train on your own text data:
```bash
cargo run -- train sample.txt
```

This will:
- Load and tokenize your text data
- Train a small transformer model
- Save the model to `checkpoints/model`
- Display training progress and sample generations

### Generate Text
Generate text from a trained model:
```bash
cargo run -- generate "The quick"
```

The generation supports:
- Temperature control (default: 0.8)
- Top-k sampling (default: 40)
- Top-p (nucleus) sampling

## Dependencies

- `ndarray` - N-dimensional arrays for tensor operations
- `ndarray-rand` - Random array initialization
- `rand` - Random number generation
- `serde` / `serde_json` - Serialization (for model checkpoints)

## Model Parameters

Default configuration (configurable):
- Vocabulary size: Based on training data
- Model dimension: 64
- Number of layers: 2
- Number of attention heads: 4
- Feedforward dimension: 256
- Max sequence length: 128
- Dropout rate: 0.1

## File Structure

```
src/
├── main.rs         - CLI entry point and train/generate functions
├── lib.rs          - Module declarations
├── layers.rs       - Neural network building blocks (Linear, LayerNorm, etc.)
├── attention.rs    - Multi-head attention mechanism
├── model.rs        - Transformer architecture
├── tokenizer.rs    - Character-level tokenizer
├── data.rs         - Data loading utilities
├── optimizer.rs    - Adam optimizer implementation
├── training.rs     - Training loop and loss computation
├── generation.rs   - Text generation with sampling strategies
└── checkpoint.rs   - Model save/load functionality
```

## Building from Source

```bash
cargo build --release
```

## Testing

This project includes **comprehensive test coverage** with **164+ tests** covering all modules.

### Test Philosophy

**All tests are separated from implementation code** in the dedicated `tests/` directory. This design choice:
- Reduces git conflicts when test and implementation are developed by different people
- Provides clearer responsibility separation
- Makes tests easier to find and maintain
- Allows independent evolution of tests and implementation

See [TESTING.md](TESTING.md) for detailed testing guidelines and philosophy.

### Running Tests

```bash
# Run all tests
cargo test

# Run specific test module
cargo test test_tokenizer

# Run with output
cargo test -- --nocapture

# Run specific test
cargo test test_tokenizer::test_encode_decode_round_trip
```

### Test Coverage

- **test_tokenizer.rs** - Character tokenizer (18 tests)
- **test_layers.rs** - Neural network layers (21 tests)
- **test_attention.rs** - Multi-head attention (19 tests)
- **test_data.rs** - Data loading (18 tests)
- **test_model.rs** - Transformer model (23 tests)
- **test_optimizer.rs** - Adam optimizer (18 tests)
- **test_training.rs** - Training loop (14 tests)
- **test_generation.rs** - Text generation (18 tests)
- **test_checkpoint.rs** - Model persistence (15 tests)

## Training Details

The training process:
1. **Data Loading**: Text is tokenized at character level
2. **Loss Computation**: Cross-entropy loss for next token prediction
3. **Optimization**: Adam optimizer with gradient clipping
4. **Monitoring**: Loss tracking and sample generation each epoch
5. **Checkpointing**: Automatic model save after training

## Generation Strategies

The model supports multiple sampling strategies:
- **Temperature**: Controls randomness (lower = more deterministic)
- **Top-k**: Sample from k most likely tokens
- **Top-p (nucleus)**: Sample from smallest set with cumulative probability p

## Future Enhancements

Potential improvements:
- Full backpropagation through all layers
- Learning rate scheduling
- Validation set evaluation
- Beam search for generation
- Byte-pair encoding tokenizer
- Larger models and datasets
- Training metrics visualization
- Configuration file support

## License

This is an educational project for learning purposes.
