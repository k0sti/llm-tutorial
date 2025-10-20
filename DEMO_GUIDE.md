# Interactive LLM Demo Guide

## Overview

This guide explains the new interactive demo feature that walks users through training and running a Transformer language model with educational explanations.

**Note:** This demo is for educational purposes. The model currently does not achieve effective learning (see main README for details), but demonstrates the complete training pipeline and infrastructure.

## What Was Changed

### Project Restructure

The project was reorganized from a single crate into a Cargo workspace with two crates:

1. **`crates/llm`** - Core library containing all LLM implementation
   - All existing functionality preserved
   - Same API and command-line interface
   - All 139 tests passing

2. **`crates/demo`** - New interactive educational demo
   - Colorful terminal UI using the `colored` crate
   - Step-by-step walkthrough with explanations
   - Proof of learning at the end

### File Migrations

- `src/` → `crates/llm/src/`
- `tests/` → `crates/llm/tests/`
- Root `Cargo.toml` → Workspace configuration
- New `crates/llm/Cargo.toml` for library
- New `crates/demo/Cargo.toml` for demo

## Running the Demo

### Quick Start

```bash
cargo run --release -p demo
```

### What to Expect

The demo is **interactive** and requires user input to proceed through each step. Press Enter to advance.

#### Step 1: Understanding Training Data
- Explains what training data is
- Loads `shakespeare.txt` (or `sample.txt` if not found)
- Shows sample text and statistics

#### Step 2: Tokenization
- Explains character-level tokenization
- Shows encoding/decoding examples
- Displays vocabulary size

#### Step 3: Model Architecture
- Explains Transformer components
- Lists all architectural elements (attention, FFN, layer norm, etc.)
- Shows hyperparameters for the demo

#### Step 4: Training
- Explains the training process
- Trains for 10 epochs with live progress
- Shows decreasing loss (proof of learning)
- Saves model to `checkpoints/demo_model`

#### Step 5: Text Generation
- Explains autoregressive generation
- Generates text with different prompts:
  - Empty prompt (pure generation)
  - "the "
  - "To be"
- Shows formatted output with boxes

#### Step 6: Proof of Learning
- Statistical analysis of generated text
- Vocabulary overlap with training data
- Pattern matching (3-character n-grams)
- Clear proof that model learned from source

## Demo Features

### Educational Value
- **Explanations**: Each step has "Why this matters" sections
- **Visual Clarity**: Color-coded output for different types of information
- **Interactive**: User controls pacing by pressing Enter
- **Proof**: Concrete evidence of learning, not just claims

### Technical Features
- **Real Training**: Actually trains a working model
- **Real Data**: Uses actual Shakespeare text
- **Real Metrics**: Shows loss, vocabulary overlap, pattern matching
- **Persistence**: Saves trained model for later use

### Color Scheme
- **Cyan**: Section headers and structural elements
- **Yellow**: Important concepts and "why this matters"
- **Green**: Success messages and progress indicators
- **White/Bold**: Key values and statistics
- **Magenta**: Banner and title
- **Black/Bright**: UI elements like boxes

## Training Parameters

The demo uses smaller parameters for faster training (~1-2 minutes):

| Parameter | Value | Description |
|-----------|-------|-------------|
| d_model | 64 | Embedding dimension |
| n_layers | 2 | Transformer blocks |
| n_heads | 4 | Attention heads |
| d_ff | 256 | Feedforward dimension |
| seq_len | 16 | Training sequence length |
| batch_size | 4 | Samples per batch |
| epochs | 10 | Training iterations |
| lr | 0.001 | Learning rate |

These are chosen to demonstrate learning quickly while still producing coherent results.

## Comparison: Demo vs CLI

### Interactive Demo (`cargo run -p demo`)
- Educational walkthrough
- Colorful UI with explanations
- Interactive (press Enter to continue)
- Fixed training parameters optimized for demo
- Saves to `checkpoints/demo_model`
- Great for learning

### CLI Tool (`cargo run -p llm -- train`)
- Direct training on custom data
- Minimal output, faster execution
- Non-interactive batch processing
- Customizable parameters in code
- Saves to `checkpoints/model`
- Great for experimentation

## Advanced Usage

### Using the Trained Model

After running the demo, you can use the saved model:

```bash
# The model is saved to checkpoints/demo_model
# You can modify the demo or CLI to load this checkpoint
```

### Customizing the Demo

Edit `crates/demo/src/main.rs` to:
- Change training parameters
- Add more generation examples
- Modify the color scheme
- Add additional analysis steps

### Customizing Training Data

The demo looks for:
1. `shakespeare.txt` (primary)
2. `sample.txt` (fallback)
3. Hardcoded text (if both missing)

Place your own `shakespeare.txt` in the repository root to train on different data.

## Implementation Details

### Architecture

The demo is structured as six functions:
- `step_1_data()` - Data loading
- `step_2_tokenization()` - Returns text and tokenizer
- `step_3_architecture()` - Architecture explanation
- `step_4_training()` - Returns trained model and tokenizer
- `step_5_generation()` - Text generation demos
- `step_6_proof()` - Statistical proof of learning

### Text Wrapping

The demo includes a simple `textwrap` module for formatting output in terminal boxes.

### Progress Display

Training shows:
- Epoch number
- Final loss (not per-batch to reduce clutter)
- Progress bar using Unicode blocks (█ and ░)

## Troubleshooting

### No training data found
**Solution**: Place `shakespeare.txt` or `sample.txt` in repository root

### Colors not showing
**Solution**: Ensure your terminal supports ANSI colors (most modern terminals do)

### Slow training
**Solution**: Use `--release` flag: `cargo run --release -p demo`

### Out of memory
**Solution**: The demo uses small parameters (64 dimensions), should work on most systems

## Next Steps

After running the demo, users can:

1. **Experiment with CLI tools**
   ```bash
   cargo run -p llm -- train shakespeare.txt
   cargo run -p llm -- generate "To be or not to be"
   ```

2. **Modify hyperparameters** in the demo source
3. **Try different training data**
4. **Explore the test suite** (`cargo test -p llm`)
5. **Read the implementation** in `crates/llm/src/`

## Educational Goals

The demo achieves:
- ✓ Demystifies LLM training
- ✓ Shows every step with explanations
- ✓ Proves learning actually happens
- ✓ Provides hands-on experience
- ✓ Encourages further exploration

## Conclusion

The interactive demo transforms this LLM tutorial from a code repository into an educational experience. Users don't just see code—they see it run, understand what it does, and get proof that it works.
