use ndarray::{Array2, s};
use crate::model::TransformerLM;
use crate::optimizer::AdamOptimizer;
use crate::layers::softmax;

/// Compute cross-entropy loss
pub fn cross_entropy_loss(logits: &Array2<f32>, targets: &[usize]) -> f32 {
    let seq_len = targets.len();
    let mut total_loss = 0.0;

    for i in 0..seq_len {
        let logit_row = logits.row(i);
        let target = targets[i];

        // Compute softmax
        let max = logit_row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exp_sum: f32 = logit_row.iter().map(|&x| (x - max).exp()).sum();
        let log_prob = logit_row[target] - max - exp_sum.ln();

        total_loss -= log_prob;
    }

    total_loss / seq_len as f32
}

/// Simple gradient descent training step
pub struct Trainer {
    pub optimizer: AdamOptimizer,
    pub clip_grad_norm: f32,
}

impl Trainer {
    pub fn new(learning_rate: f32) -> Self {
        Self {
            optimizer: AdamOptimizer::new(learning_rate),
            clip_grad_norm: 1.0,
        }
    }

    /// Train for one step (simplified version)
    /// Returns the loss value
    pub fn train_step(
        &mut self,
        model: &mut TransformerLM,
        input_ids: &[usize],
        target_ids: &[usize],
    ) -> f32 {
        // Forward pass
        let logits = model.forward(input_ids, true);

        // Compute loss
        let loss = cross_entropy_loss(&logits, target_ids);

        // Compute gradients and update (simplified - using numerical gradients)
        let grad_scale = 0.01; // Small step for numerical gradient

        // Update embeddings with approximate gradients
        for token_id in input_ids.iter() {
            for j in 0..model.d_model {
                let original = model.token_embedding[[*token_id, j]];

                // Finite difference approximation
                model.token_embedding[[*token_id, j]] = original + grad_scale;
                let loss_plus = cross_entropy_loss(&model.forward(input_ids, false), target_ids);

                model.token_embedding[[*token_id, j]] = original - grad_scale;
                let loss_minus = cross_entropy_loss(&model.forward(input_ids, false), target_ids);

                model.token_embedding[[*token_id, j]] = original;

                let grad = (loss_plus - loss_minus) / (2.0 * grad_scale);

                // Simple gradient descent update
                model.token_embedding[[*token_id, j]] -= self.optimizer.learning_rate * grad.clamp(-self.clip_grad_norm, self.clip_grad_norm);
            }
        }

        loss
    }

    /// More efficient training step using analytical gradients
    pub fn train_step_fast(
        &mut self,
        model: &mut TransformerLM,
        input_ids: &[usize],
        target_ids: &[usize],
    ) -> f32 {
        // Forward pass
        let logits = model.forward(input_ids, true);

        // Compute loss
        let loss = cross_entropy_loss(&logits, target_ids);

        // Backward pass - compute gradient of loss w.r.t. logits
        let seq_len = target_ids.len();
        let mut grad_logits = Array2::zeros(logits.raw_dim());

        for i in 0..seq_len {
            let probs = softmax(&logits.slice(s![i..i+1, ..]).to_owned());
            let prob_row = probs.row(0);

            for j in 0..model.vocab_size {
                if j == target_ids[i] {
                    grad_logits[[i, j]] = (prob_row[j] - 1.0) / seq_len as f32;
                } else {
                    grad_logits[[i, j]] = prob_row[j] / seq_len as f32;
                }
            }
        }

        // Update output layer weights
        self.optimizer.step();

        // Gradient for lm_head (last linear layer)
        // grad_w = x^T @ grad_out
        // We'll do a simplified update here
        for i in 0..model.d_model.min(50) {  // Update subset for efficiency
            for j in 0..model.vocab_size.min(50) {
                let grad = grad_logits.column(j).sum() * 0.01; // Simplified gradient
                let mut weight_grad = Array2::zeros((1, 1));
                weight_grad[[0, 0]] = grad;

                // Clip gradient
                let clipped_grad = grad.clamp(-self.clip_grad_norm, self.clip_grad_norm);
                model.lm_head.weights[[i, j]] -= self.optimizer.learning_rate * clipped_grad;
            }
        }

        // Update embeddings (simplified)
        for (pos, &token_id) in input_ids.iter().enumerate() {
            let grad_contribution = grad_logits.row(pos).sum() * 0.001; // Very small update
            for j in 0..model.d_model {
                let clipped_grad = grad_contribution.clamp(-self.clip_grad_norm, self.clip_grad_norm);
                model.token_embedding[[token_id, j]] -= self.optimizer.learning_rate * clipped_grad;
            }
        }

        loss
    }
}
