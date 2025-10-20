use ndarray::{Array1, Array2};
use ndarray_rand::RandomExt;
use ndarray_rand::rand_distr::Uniform;
use crate::layers::{Linear, LayerNorm, gelu, Dropout};
use crate::attention::{MultiHeadAttention, create_causal_mask};

/// Feedforward network (MLP)
#[derive(Clone)]
pub struct FeedForward {
    pub fc1: Linear,
    pub fc2: Linear,
    pub dropout: Dropout,
}

impl FeedForward {
    pub fn new(d_model: usize, d_ff: usize, dropout: f32) -> Self {
        Self {
            fc1: Linear::new(d_model, d_ff),
            fc2: Linear::new(d_ff, d_model),
            dropout: Dropout::new(dropout),
        }
    }

    pub fn forward(&self, x: &Array2<f32>, training: bool) -> Array2<f32> {
        let hidden = gelu(&self.fc1.forward(x));
        let hidden = self.dropout.forward(&hidden, training);
        self.fc2.forward(&hidden)
    }
}

/// Transformer block (attention + feedforward with residual connections)
#[derive(Clone)]
pub struct TransformerBlock {
    pub attention: MultiHeadAttention,
    pub ff: FeedForward,
    pub ln1: LayerNorm,
    pub ln2: LayerNorm,
    pub dropout: Dropout,
}

impl TransformerBlock {
    pub fn new(d_model: usize, n_heads: usize, d_ff: usize, dropout: f32) -> Self {
        Self {
            attention: MultiHeadAttention::new(d_model, n_heads),
            ff: FeedForward::new(d_model, d_ff, dropout),
            ln1: LayerNorm::new(d_model),
            ln2: LayerNorm::new(d_model),
            dropout: Dropout::new(dropout),
        }
    }

    pub fn forward(&self, x: &Array2<f32>, mask: Option<&Array2<bool>>, training: bool) -> Array2<f32> {
        // Self-attention with residual connection
        let attn_out = self.attention.forward(x, mask);
        let attn_out = self.dropout.forward(&attn_out, training);
        let x = x + &attn_out;
        let x = self.ln1.forward(&x);

        // Feedforward with residual connection
        let ff_out = self.ff.forward(&x, training);
        let ff_out = self.dropout.forward(&ff_out, training);
        let x = &x + &ff_out;
        self.ln2.forward(&x)
    }
}

/// Main transformer language model
#[derive(Clone)]
pub struct TransformerLM {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub max_seq_len: usize,
    pub dropout: f32,

    pub token_embedding: Array2<f32>,
    pub position_embedding: Array2<f32>,
    pub blocks: Vec<TransformerBlock>,
    pub ln_f: LayerNorm,
    pub lm_head: Linear,
}

impl TransformerLM {
    pub fn new(
        vocab_size: usize,
        d_model: usize,
        n_layers: usize,
        n_heads: usize,
        d_ff: usize,
        max_seq_len: usize,
        dropout: f32,
    ) -> Self {
        let scale = (1.0 / d_model as f32).sqrt();
        let token_embedding = Array2::random((vocab_size, d_model), Uniform::new(-scale, scale));
        let position_embedding = Array2::random((max_seq_len, d_model), Uniform::new(-scale, scale));

        let mut blocks = Vec::new();
        for _ in 0..n_layers {
            blocks.push(TransformerBlock::new(d_model, n_heads, d_ff, dropout));
        }

        Self {
            vocab_size,
            d_model,
            n_layers,
            n_heads,
            d_ff,
            max_seq_len,
            dropout,
            token_embedding,
            position_embedding,
            blocks,
            ln_f: LayerNorm::new(d_model),
            lm_head: Linear::new(d_model, vocab_size),
        }
    }

    /// Forward pass through the model
    pub fn forward(&self, input_ids: &[usize], training: bool) -> Array2<f32> {
        let seq_len = input_ids.len();
        assert!(seq_len <= self.max_seq_len, "Sequence length exceeds maximum");

        // Embed tokens and add positional embeddings
        let mut x = Array2::zeros((seq_len, self.d_model));
        for (i, &token_id) in input_ids.iter().enumerate() {
            for j in 0..self.d_model {
                x[[i, j]] = self.token_embedding[[token_id, j]] + self.position_embedding[[i, j]];
            }
        }

        // Create causal mask for autoregressive generation
        let mask = create_causal_mask(seq_len);

        // Pass through transformer blocks
        for block in &self.blocks {
            x = block.forward(&x, Some(&mask), training);
        }

        // Final layer norm
        x = self.ln_f.forward(&x);

        // Project to vocabulary
        self.lm_head.forward(&x)
    }

    /// Get logits for the next token given a sequence
    pub fn get_next_token_logits(&self, input_ids: &[usize]) -> Array1<f32> {
        let logits = self.forward(input_ids, false);
        let seq_len = input_ids.len();
        logits.row(seq_len - 1).to_owned()
    }
}

/// Sample from a categorical distribution given logits
pub fn sample_from_logits(logits: &Array1<f32>, temperature: f32) -> usize {
    use rand::Rng;

    // Apply temperature
    let scaled_logits = logits.mapv(|x| x / temperature);

    // Convert to probabilities (softmax)
    let max = scaled_logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exp_logits: Array1<f32> = scaled_logits.mapv(|x| (x - max).exp());
    let sum: f32 = exp_logits.sum();
    let probs = exp_logits.mapv(|x| x / sum);

    // Sample
    let mut rng = rand::thread_rng();
    let random_val: f32 = rng.r#gen();
    let mut cumsum = 0.0;

    for (i, &p) in probs.iter().enumerate() {
        cumsum += p;
        if random_val < cumsum {
            return i;
        }
    }

    probs.len() - 1
}
