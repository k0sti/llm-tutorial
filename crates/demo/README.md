# Interactive LLM Demo

An interactive terminal application that walks you through training and running a Transformer language model from scratch.

## Features

- 🎨 **Colorful Terminal UI** - Beautiful colored output for better readability
- 📚 **Step-by-Step Tutorial** - Learn each component of the LLM pipeline
- 🔍 **Educational Explanations** - Understand what's happening at each step
- ✅ **Proof of Learning** - See concrete evidence that the model learned from training data

## What You'll Learn

1. **Understanding Training Data** - What is training data and why it matters
2. **Tokenization** - How text is converted to numbers
3. **Model Architecture** - The Transformer components explained
4. **Training Process** - How models learn through backpropagation
5. **Text Generation** - How the model generates new text
6. **Proof of Learning** - Statistical evidence the model learned patterns

## Running the Demo

From the repository root:

```bash
cargo run --release -p demo
```

Or from the demo crate directory:

```bash
cd crates/demo
cargo run --release
```

## Requirements

- The demo expects `shakespeare.txt` or `sample.txt` in the repository root
- Training takes ~1-2 minutes on most systems
- Terminal with color support for best experience

## What Happens

The demo will:

1. Load training data (Shakespeare text)
2. Show tokenization examples
3. Explain the model architecture
4. Train a small Transformer model (10 epochs)
5. Generate text with different prompts
6. Prove the model learned by analyzing:
   - Vocabulary overlap with training data
   - Pattern matching in generated text
   - Character sequence reproduction

## Training Parameters

The demo uses smaller parameters for faster training:

- **d_model**: 64 (embedding dimension)
- **n_layers**: 2 (transformer blocks)
- **n_heads**: 4 (attention heads)
- **seq_len**: 16 (training sequence length)
- **epochs**: 10 (training iterations)

These parameters are chosen to demonstrate learning quickly while still producing coherent results.

## Output

The model checkpoint is saved to `checkpoints/demo_model` and can be used for further generation.
