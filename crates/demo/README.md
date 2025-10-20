# Interactive LLM Demo

An interactive terminal application that walks you through training and running a Transformer language model from scratch with **adaptive training** and **configurable parameters**.

## ⚠️ Educational Purpose

**Note:** This demo shows how transformer training works, but the model currently does not learn effectively (see main README). The generated text will be mostly random. Use this to **learn the process**, not to generate quality text.

**What you'll learn:**
- How transformers are structured
- How training loops work
- What adaptive training means
- How to tune hyperparameters
- Why convergence is important

**What won't work well:**
- Coherent text generation
- Pattern learning from data
- Language modeling quality

## Features

- 🎨 **Colorful Terminal UI** - Beautiful colored output for better readability
- 📚 **Step-by-Step Tutorial** - Learn each component of the LLM pipeline
- ⏱️ **Timestamps** - Track time spent on each step (excluding user pauses)
- 🔄 **Adaptive Training** - Automatically increases epochs until learning happens or limits reached
- ⚙️ **CLI Parameters** - Fully configurable via command-line arguments
- 🔍 **Proof of Learning** - Statistical evidence with quality evaluation
- 📊 **Progress Tracking** - Live training progress with loss and progress bars

## Quick Start

**Default interactive mode:**
```bash
cargo run --release -p demo
```

**Non-interactive mode (no pauses):**
```bash
cargo run --release -p demo -- --non-interactive
```

## Command-Line Parameters

### Model Architecture
- `--d-model <N>` - Embedding dimension (default: 128)
- `--n-layers <N>` - Number of transformer layers (default: 3)
- `--n-heads <N>` - Number of attention heads (default: 4)
- `--d-ff <N>` - Feedforward dimension (default: 512)
- `--max-seq-len <N>` - Maximum sequence length (default: 64)
- `--dropout <F>` - Dropout rate (default: 0.1)

### Training Configuration
- `--seq-len <N>` - Training sequence length (default: 32)
- `--batch-size <N>` - Batch size (default: 8)
- `--learning-rate <F>` - Learning rate (default: 0.001)
- `--initial-epochs <N>` - Initial epochs per round (default: 20)
- `--max-epochs <N>` - Maximum total epochs (default: 200)
- `--target-loss <F>` - Target loss for "success" (default: 2.5)
- `--max-time-seconds <N>` - Time budget in seconds (default: 300)

### Data
- `--data-file <PATH>` - Training data file (default: shakespeare.txt)
- `--repeat-data <N>` - Repeat data N times to increase corpus (default: 1)

### Other
- `--non-interactive` - Run without pauses (for benchmarking)

## Example Usage

### Basic Training with Larger Model
```bash
cargo run --release -p demo -- \
  --d-model 256 \
  --n-layers 4 \
  --initial-epochs 50 \
  --non-interactive
```

### Fast Training with More Data
```bash
cargo run --release -p demo -- \
  --repeat-data 10 \
  --initial-epochs 30 \
  --max-time-seconds 180 \
  --non-interactive
```

### Minimal Model for Quick Test
```bash
cargo run --release -p demo -- \
  --d-model 64 \
  --n-layers 2 \
  --d-ff 256 \
  --initial-epochs 10 \
  --max-epochs 50 \
  --non-interactive
```

### High-Quality Training (Slow)
```bash
cargo run --release -p demo -- \
  --d-model 256 \
  --n-layers 4 \
  --n-heads 8 \
  --initial-epochs 50 \
  --max-epochs 500 \
  --repeat-data 20 \
  --max-time-seconds 600 \
  --target-loss 2.0
```

## What the Demo Does

### Step 1: Understanding Training Data
- Loads text file (shakespeare.txt or sample.txt)
- Can repeat data to increase corpus size
- Shows sample text and character count

### Step 2: Tokenization
- Creates character-level tokenizer
- Shows encoding/decoding examples
- Displays vocabulary size

### Step 3: Model Architecture
- Explains Transformer components
- Shows all hyperparameters
- Estimates total parameter count

### Step 4: Adaptive Training
- **Rounds**: Trains in exponentially increasing rounds
- **Progress**: Live loss and progress bar updates
- **Adaptive**: Continues until:
  - Target loss reached (success!)
  - Max epochs reached
  - Time budget exceeded
  - No improvement for 2 rounds
- **Metrics**: Shows epochs, training time, steps/sec

### Step 5: Text Generation
- Generates with multiple prompts
- Shows formatted output in boxes
- Uses temperature and top-k sampling

### Step 6: Proof of Learning
- **Vocabulary overlap** - % of training chars used
- **Pattern matching** - N-grams found in source
- **Quality rating**:
  - 🎉 **WELL** - >80% overlap, >20 patterns
  - 👍 **SOME** - >50% overlap, >5 patterns
  - ⚠️ **MINIMAL** - Below thresholds

## Adaptive Training Explained

The demo uses an intelligent training loop:

1. **Start**: Train for `--initial-epochs` (default: 20)
2. **Evaluate**: Check if target loss reached
3. **Adapt**: If not, double epochs for next round
4. **Repeat**: Until success or limits hit

This ensures:
- Fast demos finish quickly (~30-60s)
- Difficult tasks get more compute automatically
- Time/epoch budgets prevent runaway training

## Why Model Shows "MINIMAL Learning"

**Current Status:** All configurations show minimal learning regardless of hyperparameters.

Experiments with 100KB Shakespeare dataset found:
- Loss plateaus at ~4.5-4.6 (should be ~2-3 for good learning)
- Best config: `--d-model 64 --n-layers 2 --learning-rate 0.0001`
- Even best config only finds 2 matching patterns

**Root cause appears to be:**
- Training/optimization implementation issue
- Not hyperparameter tuning problem
- Architecture is correct, but convergence broken

**For learning purposes, you can still:**
- Experiment with different parameters
- See how adaptive training works
- Understand the training process
- Learn what metrics indicate learning

**To actually fix learning:**
- Investigate gradient flow
- Debug optimizer implementation
- Test with synthetic data
- Add detailed training diagnostics

See `experiment_results.md` for detailed analysis of 5 parameter configurations.

## Performance

Typical training speeds (M1/M2 Mac or modern CPU):
- **Small model** (128d, 3 layers): ~70-100 steps/sec
- **Medium model** (256d, 4 layers): ~30-50 steps/sec
- **Large model** (512d, 6 layers): ~10-20 steps/sec

## Output

The trained model is saved to `checkpoints/demo_model` and includes:
- Model weights
- Tokenizer vocabulary
- Training metadata

## Timestamps

All critical operations show `[TIME.Ts]` timestamps:
- Excludes time waiting for user input
- Shows actual compute/processing time
- Useful for benchmarking different configurations

## Color Scheme

- **Cyan**: Section headers, structure
- **Yellow**: Important concepts, "why this matters"
- **Green**: Success messages, progress
- **White/Bold**: Key values, statistics
- **Magenta**: Banner, title
- **Red**: Warnings, minimal learning
- **Black/Bright**: UI elements (boxes, bars)

## Troubleshooting

### No training data
**Solution**: Place `shakespeare.txt` or `sample.txt` in repo root

### Loss not decreasing
**Solution**: Increase `--repeat-data`, `--max-epochs`, or try smaller `--d-model`

### Out of memory
**Solution**: Reduce `--d-model`, `--n-layers`, or `--batch-size`

### Too slow
**Solution**: Use `--non-interactive` and reduce `--max-epochs`

### "MINIMAL learning" result
**Status**: This is expected with current implementation. See "Why Model Shows MINIMAL Learning" section above for details.

## Next Steps

After running the demo:
1. Experiment with different parameter combinations
2. Try your own training data
3. Compare different model sizes
4. Explore the LLM crate for more control
5. Read the implementation in `src/main.rs`

## Implementation

The demo is ~840 lines of Rust implementing:
- Clap CLI argument parsing
- Timing infrastructure with pause exclusion
- Adaptive training loop with exponential backoff
- Progress bars and live updates
- Quality evaluation metrics
- Colored terminal output

See `src/main.rs` for the full implementation.
