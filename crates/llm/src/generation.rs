use crate::model::{TransformerLM, sample_from_logits};
use crate::tokenizer::CharTokenizer;

/// Text generation configuration
pub struct GenerationConfig {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_tokens: 100,
            temperature: 0.8,
            top_k: None,
            top_p: None,
        }
    }
}

/// Generate text from a prompt
pub fn generate_text(
    model: &TransformerLM,
    tokenizer: &CharTokenizer,
    prompt: &str,
    config: &GenerationConfig,
) -> String {
    let mut tokens = tokenizer.encode(prompt);

    if tokens.is_empty() {
        // Start with a random token if prompt is empty
        tokens.push(0);
    }

    // Generate tokens one at a time
    for _ in 0..config.max_tokens {
        // Get sequence (use last max_seq_len tokens if too long)
        let context_tokens = if tokens.len() > model.max_seq_len {
            &tokens[tokens.len() - model.max_seq_len..]
        } else {
            &tokens[..]
        };

        // Get logits for next token
        let logits = model.get_next_token_logits(context_tokens);

        // Apply top-k filtering if specified
        let next_token = if let Some(k) = config.top_k {
            sample_top_k(&logits, k, config.temperature)
        } else if let Some(p) = config.top_p {
            sample_top_p(&logits, p, config.temperature)
        } else {
            sample_from_logits(&logits, config.temperature)
        };

        tokens.push(next_token);

        // Optional: stop if we generate a specific end token
        // For now, just generate the requested number of tokens
    }

    tokenizer.decode(&tokens)
}

/// Sample from top-k tokens
fn sample_top_k(logits: &ndarray::Array1<f32>, k: usize, temperature: f32) -> usize {
    use ndarray::Array1;

    // Get top k indices
    let mut indexed_logits: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &val)| (i, val))
        .collect();

    indexed_logits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    let top_k_indices: Vec<usize> = indexed_logits.iter().take(k).map(|(i, _)| *i).collect();

    // Create filtered logits
    let mut filtered_logits = Array1::from_elem(logits.len(), f32::NEG_INFINITY);
    for &idx in &top_k_indices {
        filtered_logits[idx] = logits[idx];
    }

    sample_from_logits(&filtered_logits, temperature)
}

/// Sample from top-p (nucleus sampling)
fn sample_top_p(logits: &ndarray::Array1<f32>, p: f32, temperature: f32) -> usize {
    use ndarray::Array1;

    // Apply temperature and softmax
    let scaled_logits = logits.mapv(|x| x / temperature);
    let max = scaled_logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exp_logits: Array1<f32> = scaled_logits.mapv(|x| (x - max).exp());
    let sum: f32 = exp_logits.sum();
    let probs = exp_logits.mapv(|x| x / sum);

    // Sort by probability
    let mut indexed_probs: Vec<(usize, f32)> = probs
        .iter()
        .enumerate()
        .map(|(i, &val)| (i, val))
        .collect();

    indexed_probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    // Find nucleus
    let mut cumsum = 0.0;
    let mut nucleus_indices = Vec::new();

    for (idx, prob) in indexed_probs {
        cumsum += prob;
        nucleus_indices.push(idx);
        if cumsum >= p {
            break;
        }
    }

    // Create filtered logits
    let mut filtered_logits = Array1::from_elem(logits.len(), f32::NEG_INFINITY);
    for idx in nucleus_indices {
        filtered_logits[idx] = logits[idx];
    }

    sample_from_logits(&filtered_logits, temperature)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_generation_config() {
        let config = GenerationConfig::default();
        assert_eq!(config.max_tokens, 100);
        assert_eq!(config.temperature, 0.8);
    }
}
