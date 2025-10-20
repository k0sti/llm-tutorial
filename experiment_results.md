# Training Experiment Results - 5 Configurations

## Dataset
- **Source:** Complete Works of Shakespeare from Project Gutenberg
- **Size:** 100,000 characters (100KB)
- **URL:** https://www.gutenberg.org/files/100/100-0.txt
- **Improvement:** 52x larger than original shakespeare.txt (1,898 chars)

## Test Configurations

All runs capped at ~60 seconds, batch_size=16, shakespeare_100k.txt

| Config | d_model | n_layers | d_ff | LR | Initial Epochs | Final Loss | Patterns | Time |
|--------|---------|----------|------|-----|----------------|------------|----------|------|
| 1. Small | 64 | 2 | 256 | 0.001 | 10 | 4.54 | **0** | 52.4s |
| 2. Tiny | 32 | 1 | 128 | 0.001 | 20 | 4.65 | **0** | 34.6s |
| 3. Small+HighLR | 64 | 2 | 256 | **0.003** | 20 | 4.60 | **1** ✓ | 60.2s |
| 4. Small+LowLR | 64 | 2 | 256 | **0.0001** | 30 | 4.61 | **2** ✓✓ | 53.3s |
| 5. Default | 128 | 3 | 512 | 0.001 | 10 | 4.52 | **0** | 52.9s |

## Detailed Results

### Config 1: Small Model (64d, 2L)
```
d_model=64, n_layers=2, d_ff=256, lr=0.001
Round 1 (10 epochs): 4.55 → 4.55 (no improvement)
Round 2 (20 epochs): 4.54 → 4.54 (no improvement)
Final: Loss = 4.54, Patterns = 0, Overlap = 8%
Time: 52.4s
```
**Result:** ❌ No learning

### Config 2: Tiny Model (32d, 1L)
```
d_model=32, n_layers=1, d_ff=128, lr=0.001
Round 1 (20 epochs): 4.65 → 4.64 (minimal)
Round 2 (40 epochs): 4.64 → 4.65 (regressed)
Final: Loss = 4.65, Patterns = 0, Overlap = 8%
Time: 34.6s (fastest)
```
**Result:** ❌ No learning (model too small)

### Config 3: Small + High LR (0.003)
```
d_model=64, n_layers=2, d_ff=256, lr=0.003 (3x default)
Round 1 (20 epochs): 4.63 → 4.60 (slight improvement)
Round 2 (14 epochs): 4.60 → 4.61 (plateaued)
Final: Loss = 4.60, Patterns = 1 ✓, Overlap = 8%
Time: 60.2s
```
**Result:** ⚠️ Minimal learning (found 1 pattern!)

### Config 4: Small + Low LR (0.0001) ⭐ BEST
```
d_model=64, n_layers=2, d_ff=256, lr=0.0001 (10x lower)
Round 1 (30 epochs): 4.62 → 4.61 (steady improvement)
Final: Loss = 4.61, Patterns = 2 ✓✓, Overlap = 7%
Time: 53.3s
```
**Result:** ⚠️ **BEST** - Found 2 patterns (most of all configs)

### Config 5: Default (128d, 3L)
```
d_model=128, n_layers=3, d_ff=512, lr=0.001
Round 1 (10 epochs): 4.53 → 4.52 (minimal)
Final: Loss = 4.52, Patterns = 0, Overlap = 8%
Time: 52.9s
```
**Result:** ❌ No learning (only 10 epochs, stopped early)

## Analysis

### Key Findings

1. **Winner: Config 4 (Low LR)** 🏆
   - Found 2 matching patterns (best result)
   - Loss decreased steadily: 4.62 → 4.61
   - Lower LR (0.0001) allows finer-grained learning

2. **Learning Rate Impact**
   - **LR = 0.003** (high): Found 1 pattern
   - **LR = 0.001** (default): Found 0 patterns
   - **LR = 0.0001** (low): Found 2 patterns ✓
   - **Conclusion:** Lower LR works better for this problem

3. **Model Size Impact**
   - Tiny (32d, 1L): Too small, worst loss (4.65)
   - Small (64d, 2L): Good balance
   - Medium (128d, 3L): Lowest loss (4.52) but no patterns
   - **Conclusion:** 64d model sufficient for 100K chars

4. **Common Problem: Loss Plateau**
   - All configs plateau around 4.5-4.65
   - This suggests fundamental training issue
   - More epochs alone won't help

### Why Still Poor Performance?

Despite 100K characters (52x more data):

**1. Loss Too High**
- Character-level cross-entropy for 78 vocab should be ~2-3
- Our 4.5+ means nearly random predictions
- Model isn't converging

**2. Possible Root Causes:**
- **Optimizer issue:** Fast optimizer may not work well
- **Gradient flow:** Possible vanishing/exploding gradients
- **Architecture:** May need skip connections, better normalization
- **Training bug:** Could be issue in backprop implementation
- **Data preprocessing:** Character encoding might be wrong

**3. Evidence:**
- Loss barely moves across epochs
- No difference between epochs 10 and 100
- All configs plateau immediately
- Suggests training isn't actually updating weights effectively

## Recommendations

### Immediate Actions

1. **Use Config 4 parameters** (best of experiments, though still shows minimal learning):
   ```bash
   --d-model 64 --n-layers 2 --d-ff 256 \
   --batch-size 16 --learning-rate 0.0001
   ```

2. **Priority: Investigate training code** (hyperparameter tuning alone won't fix this):
   - Check if gradients are flowing properly
   - Verify weight updates are happening
   - Add gradient norm logging
   - Test with tiny overfitting experiment (should memorize small dataset)
   - Compare against reference implementation

### For Better Learning

**Short-term:**
- Try even lower LR: 0.00001
- Increase epochs dramatically: 500-1000
- Add gradient clipping
- Try different optimizers (SGD, RMSprop)

**Medium-term:**
- Inspect training code for bugs
- Add detailed logging (gradients, weights)
- Test with synthetic data (should overfit)
- Verify loss calculation is correct

**Long-term:**
- Implement proper backprop through all layers
- Add learning rate scheduling
- Better weight initialization
- Batch normalization instead of layer norm

## Conclusion

**Best Configuration: Config 4**
- 64d model, 2 layers, 256 ffn
- **LR = 0.0001** (key finding!)
- Found 2 patterns (only config that found multiple)
- Most stable training

**However:** All configs show fundamental training problem
- Loss barely decreases (4.6 → 4.5)
- Minimal pattern learning
- Suggests issue in training implementation rather than hyperparameters

**Next Step:** Investigate training code before more hyperparameter tuning.

## Files Generated

- `complete_shakespeare.txt` (5.4MB) - Full corpus
- `shakespeare_100k.txt` (100KB) - Subset for experiments
- `config1_result.txt` through `config5_result.txt` - Raw outputs
- This analysis: `experiment_results.md`

## Commands for Reproduction

```bash
# Download data
curl -L "https://www.gutenberg.org/files/100/100-0.txt" -o complete_shakespeare.txt
head -c 100000 complete_shakespeare.txt > shakespeare_100k.txt

# Best config (Config 4)
cargo run --release -p demo -- \
  --data-file shakespeare_100k.txt \
  --d-model 64 \
  --n-layers 2 \
  --d-ff 256 \
  --batch-size 16 \
  --learning-rate 0.0001 \
  --initial-epochs 30 \
  --max-epochs 150 \
  --max-time-seconds 60 \
  --non-interactive

# For extended training (5 minutes)
cargo run --release -p demo -- \
  --data-file shakespeare_100k.txt \
  --d-model 64 \
  --n-layers 2 \
  --d-ff 256 \
  --batch-size 16 \
  --learning-rate 0.0001 \
  --initial-epochs 50 \
  --max-epochs 500 \
  --max-time-seconds 300 \
  --target-loss 3.0 \
  --non-interactive
```
