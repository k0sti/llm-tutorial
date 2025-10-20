# LLM Tutorial - Simple Transformer Language Model in Rust

A from-scratch implementation of a transformer-based language model in Rust, built for educational purposes.

## ⚠️ Current Status

**This is an educational implementation demonstrating transformer architecture and training loops.**

**What Works:**
- ✅ Complete transformer architecture (attention, FFN, layer norm, residual connections)
- ✅ Character-level tokenizer
- ✅ Training infrastructure with Adam optimizer
- ✅ Text generation with sampling strategies
- ✅ Model save/load functionality
- ✅ Interactive demo with adaptive training
- ✅ 139 comprehensive tests passing

**Known Issue:**
- ⚠️ **Model does not learn effectively** - loss plateaus around 4.5-4.6 instead of converging to 2-3
- Generated text is mostly random noise, not coherent language
- Experiments with various hyperparameters show minimal improvement
- Likely issue: gradient flow, optimizer implementation, or training loop bug

**Use this project to:**
- Learn transformer architecture implementation
- Understand attention mechanisms
- Study training loop structure
- See adaptive training strategies
- Explore parameter tuning approaches

**Do NOT expect:**
- Production-quality text generation
- Coherent language modeling
- State-of-the-art results

This is a **work in progress** - the architecture is correct, but training convergence needs investigation and fixes.

## 🎯 Quick Start

**New to this project? Start with the interactive demo:**

```bash
cargo run --release -p demo
```

The demo provides a colorful, step-by-step walkthrough of training and running an LLM, with explanations of each component and proof that the model learns!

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

## Project Structure

This is a Cargo workspace with two crates:

- **`crates/llm`** - Core LLM library with all the implementation
- **`crates/demo`** - Interactive terminal demo that teaches how LLMs work

## Usage

### 🎨 Interactive Demo (Recommended for Learning)

The interactive demo walks you through the entire LLM pipeline:

```bash
cargo run --release -p demo
```

Features:
- Colorful terminal UI with step-by-step explanations
- Covers data loading, tokenization, architecture, training, and generation
- Proves the model learned from training data with statistical analysis
- Great for understanding how transformers work

See [crates/demo/README.md](crates/demo/README.md) for details.

### 🛠️ CLI Tools (For Advanced Usage)

The LLM crate also provides command-line tools:

#### Train a Model
```bash
cargo run --release -p llm -- train sample.txt
```

This will:
- Load and tokenize your text data
- Train a small transformer model
- Save the model to `checkpoints/model`
- Display training progress and sample generations

#### Generate Text
```bash
cargo run --release -p llm -- generate "The quick"
```

#### Architecture Demo
```bash
cargo run --release -p llm -- demo
```

## Dependencies

**Core library (`crates/llm`):**
- `ndarray` - N-dimensional arrays for tensor operations
- `ndarray-rand` - Random array initialization
- `rand` - Random number generation
- `serde` / `serde_json` - Serialization (for model checkpoints)

**Interactive demo (`crates/demo`):**
- `colored` - Colorful terminal output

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
llm-tutorial/
├── crates/
│   ├── llm/                    - Core LLM library
│   │   ├── src/
│   │   │   ├── main.rs         - CLI entry point
│   │   │   ├── lib.rs          - Module declarations
│   │   │   ├── layers.rs       - Neural network layers
│   │   │   ├── attention.rs    - Multi-head attention
│   │   │   ├── model.rs        - Transformer architecture
│   │   │   ├── tokenizer.rs    - Character tokenizer
│   │   │   ├── data.rs         - Data loading
│   │   │   ├── optimizer.rs    - Adam optimizer
│   │   │   ├── training.rs     - Training loop
│   │   │   ├── generation.rs   - Text generation
│   │   │   └── checkpoint.rs   - Model persistence
│   │   └── tests/              - Comprehensive test suite
│   │
│   └── demo/                   - Interactive demo
│       ├── src/
│       │   └── main.rs         - Interactive terminal app
│       └── README.md           - Demo documentation
│
├── sample.txt                  - Sample training data
├── shakespeare.txt             - Shakespeare training data
└── Cargo.toml                  - Workspace configuration
```

## Building from Source

```bash
cargo build --release
```

## Testing

The LLM crate includes **comprehensive test coverage** with **136+ tests** covering all modules.

### Test Philosophy

**All tests are separated from implementation code** in the dedicated `tests/` directory (`crates/llm/tests/`). This design choice:
- Reduces git conflicts when test and implementation are developed by different people
- Provides clearer responsibility separation
- Makes tests easier to find and maintain
- Allows independent evolution of tests and implementation

See [TESTING.md](TESTING.md) for detailed testing guidelines and philosophy.

### Running Tests

```bash
# Run all tests in the workspace
cargo test

# Run tests for specific crate
cargo test -p llm

# Run specific test module
cargo test -p llm test_tokenizer

# Run with output
cargo test -- --nocapture

# Run specific test
cargo test test_tokenizer::test_encode_decode_round_trip
```

### Test Coverage

Tests are located in `crates/llm/tests/`:
- **test_tokenizer.rs** - Character tokenizer
- **test_layers.rs** - Neural network layers
- **test_attention.rs** - Multi-head attention
- **test_data.rs** - Data loading
- **test_model.rs** - Transformer model
- **test_optimizer.rs** - Adam optimizer
- **test_training.rs** - Training loop
- **test_generation.rs** - Text generation
- **test_checkpoint.rs** - Model persistence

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

**Critical (to fix learning):**
- Investigate and fix training convergence issue
- Debug gradient flow through layers
- Verify backpropagation implementation
- Test with toy problems to isolate issues
- Add gradient norm logging and monitoring

**Nice to have:**
- Learning rate scheduling
- Validation set evaluation
- Beam search for generation
- Byte-pair encoding tokenizer
- Training metrics visualization
- Configuration file support

## License

This is an educational project for learning purposes.
