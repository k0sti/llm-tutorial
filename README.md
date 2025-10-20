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

**Phase 2** (To Be Implemented)
- Training loop with backpropagation
- Adam optimizer
- Text generation with sampling strategies
- Model checkpoint save/load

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

### Train the Model (Phase 2)
```bash
cargo run -- train <data_file>
```

### Generate Text (Phase 2)
```bash
cargo run -- generate <prompt>
```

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
├── main.rs         - CLI entry point
├── lib.rs          - Module declarations
├── layers.rs       - Neural network building blocks
├── attention.rs    - Multi-head attention mechanism
├── model.rs        - Transformer architecture
├── tokenizer.rs    - Character-level tokenizer
└── data.rs         - Data loading utilities
```

## Building from Source

```bash
cargo build --release
```

## Running Tests

```bash
cargo test
```

## Future Enhancements (Phase 2)

1. **Training Implementation**
   - Cross-entropy loss calculation
   - Gradient computation (manual backpropagation)
   - Adam optimizer with learning rate scheduling
   - Training loop with validation

2. **Inference Engine**
   - Temperature-based sampling
   - Top-k and top-p (nucleus) sampling
   - Beam search for better generation quality

3. **Utilities**
   - Model checkpoint save/load
   - Training metrics and logging
   - Text preprocessing utilities
   - Configuration file support

## License

This is an educational project for learning purposes.
