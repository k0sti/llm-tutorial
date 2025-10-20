use ndarray::{Array2, Array3, s};
use crate::layers::Linear;

/// Multi-head self-attention mechanism
#[derive(Clone)]
pub struct MultiHeadAttention {
    pub n_heads: usize,
    pub d_model: usize,
    pub head_dim: usize,
    pub q_linear: Linear,
    pub k_linear: Linear,
    pub v_linear: Linear,
    pub out_linear: Linear,
}

impl MultiHeadAttention {
    pub fn new(d_model: usize, n_heads: usize) -> Self {
        assert!(d_model % n_heads == 0, "d_model must be divisible by n_heads");
        let head_dim = d_model / n_heads;

        Self {
            n_heads,
            d_model,
            head_dim,
            q_linear: Linear::new(d_model, d_model),
            k_linear: Linear::new(d_model, d_model),
            v_linear: Linear::new(d_model, d_model),
            out_linear: Linear::new(d_model, d_model),
        }
    }

    pub fn forward(&self, x: &Array2<f32>, mask: Option<&Array2<bool>>) -> Array2<f32> {
        let (seq_len, _) = x.dim();

        // Linear projections
        let q = self.q_linear.forward(x);
        let k = self.k_linear.forward(x);
        let v = self.v_linear.forward(x);

        // Reshape to (seq_len, n_heads, head_dim)
        let q = self.reshape_for_heads(&q, seq_len);
        let k = self.reshape_for_heads(&k, seq_len);
        let v = self.reshape_for_heads(&v, seq_len);

        // Scaled dot-product attention for each head
        let mut output = Array2::zeros((seq_len, self.d_model));

        for h in 0..self.n_heads {
            let q_h = q.slice(s![.., h, ..]).to_owned();
            let k_h = k.slice(s![.., h, ..]).to_owned();
            let v_h = v.slice(s![.., h, ..]).to_owned();

            let attn_output = self.scaled_dot_product_attention(&q_h, &k_h, &v_h, mask);

            // Place head output in the correct position
            for i in 0..seq_len {
                for j in 0..self.head_dim {
                    output[[i, h * self.head_dim + j]] = attn_output[[i, j]];
                }
            }
        }

        // Final linear projection
        self.out_linear.forward(&output)
    }

    fn reshape_for_heads(&self, x: &Array2<f32>, seq_len: usize) -> Array3<f32> {
        let mut reshaped = Array3::zeros((seq_len, self.n_heads, self.head_dim));

        for i in 0..seq_len {
            for h in 0..self.n_heads {
                for j in 0..self.head_dim {
                    reshaped[[i, h, j]] = x[[i, h * self.head_dim + j]];
                }
            }
        }

        reshaped
    }

    fn scaled_dot_product_attention(
        &self,
        q: &Array2<f32>,
        k: &Array2<f32>,
        v: &Array2<f32>,
        mask: Option<&Array2<bool>>,
    ) -> Array2<f32> {
        let (seq_len, _) = q.dim();
        let scale = (self.head_dim as f32).sqrt();

        // Compute attention scores: Q @ K^T / sqrt(d_k)
        let mut scores = Array2::zeros((seq_len, seq_len));
        for i in 0..seq_len {
            for j in 0..seq_len {
                let mut score = 0.0;
                for k_idx in 0..self.head_dim {
                    score += q[[i, k_idx]] * k[[j, k_idx]];
                }
                scores[[i, j]] = score / scale;
            }
        }

        // Apply mask if provided (causal mask for autoregressive)
        if let Some(mask) = mask {
            for i in 0..seq_len {
                for j in 0..seq_len {
                    if !mask[[i, j]] {
                        scores[[i, j]] = f32::NEG_INFINITY;
                    }
                }
            }
        }

        // Softmax
        let attn_weights = crate::layers::softmax(&scores);

        // Apply attention to values: attention_weights @ V
        let mut output = Array2::zeros((seq_len, self.head_dim));
        for i in 0..seq_len {
            for j in 0..self.head_dim {
                let mut sum = 0.0;
                for k in 0..seq_len {
                    sum += attn_weights[[i, k]] * v[[k, j]];
                }
                output[[i, j]] = sum;
            }
        }

        output
    }
}

/// Create a causal mask for autoregressive attention
pub fn create_causal_mask(seq_len: usize) -> Array2<bool> {
    let mut mask = Array2::from_elem((seq_len, seq_len), false);
    for i in 0..seq_len {
        for j in 0..=i {
            mask[[i, j]] = true;
        }
    }
    mask
}
