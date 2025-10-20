/// Comprehensive tests for transformer model
///
/// Tests cover:
/// - Model creation
/// - Forward pass
/// - Dimensions
/// - Embedding layers
/// - Token sampling

mod common;

use llm_tutorial::model::{TransformerLM, sample_from_logits};
use ndarray::Array1;
use common::create_test_model;

#[test]
fn test_model_creation() {
    let model = create_test_model();

    assert_eq!(model.vocab_size, 50);
    assert_eq!(model.d_model, 32);
    assert_eq!(model.n_layers, 2);
    assert_eq!(model.n_heads, 4);
}

#[test]
fn test_model_forward_shape() {
    let model = create_test_model();
    let input_ids = vec![0, 1, 2, 3, 4];

    let output = model.forward(&input_ids, false);

    assert_eq!(output.shape(), &[5, 50]); // seq_len=5, vocab_size=50
}

#[test]
fn test_model_forward_different_lengths() {
    let model = create_test_model();

    for seq_len in [1, 5, 10, 15] {
        let input_ids: Vec<usize> = (0..seq_len).collect();
        let output = model.forward(&input_ids, false);

        assert_eq!(output.shape(), &[seq_len, model.vocab_size]);
    }
}

#[test]
fn test_model_max_sequence_length() {
    let model = create_test_model();
    let input_ids: Vec<usize> = vec![0; model.max_seq_len];

    // Should work at max length
    let output = model.forward(&input_ids, false);
    assert_eq!(output.shape()[0], model.max_seq_len);
}

#[test]
#[should_panic]
fn test_model_exceeds_max_length() {
    let model = create_test_model();
    let input_ids: Vec<usize> = vec![0; model.max_seq_len + 1];

    // Should panic when exceeding max length
    model.forward(&input_ids, false);
}

#[test]
fn test_model_get_next_token_logits() {
    let model = create_test_model();
    let input_ids = vec![0, 1, 2];

    let logits = model.get_next_token_logits(&input_ids);

    assert_eq!(logits.len(), model.vocab_size);
}

#[test]
fn test_model_embeddings_shape() {
    let model = create_test_model();

    assert_eq!(model.token_embedding.shape(), &[model.vocab_size, model.d_model]);
    assert_eq!(model.position_embedding.shape(), &[model.max_seq_len, model.d_model]);
}

#[test]
fn test_model_blocks_count() {
    let model = create_test_model();

    assert_eq!(model.blocks.len(), model.n_layers);
}

#[test]
fn test_model_training_mode() {
    let model = create_test_model();
    let input_ids = vec![0, 1, 2];

    let output_train = model.forward(&input_ids, true);
    let output_eval = model.forward(&input_ids, false);

    // Both should produce output with same shape
    assert_eq!(output_train.shape(), output_eval.shape());
}

#[test]
fn test_model_output_not_nan() {
    let model = create_test_model();
    let input_ids = vec![0, 1, 2, 3];

    let output = model.forward(&input_ids, false);

    for &val in output.iter() {
        assert!(!val.is_nan(), "Output should not contain NaN");
        assert!(!val.is_infinite(), "Output should not be infinite");
    }
}

#[test]
fn test_model_single_token() {
    let model = create_test_model();
    let input_ids = vec![0];

    let output = model.forward(&input_ids, false);

    assert_eq!(output.shape(), &[1, model.vocab_size]);
}

#[test]
fn test_sample_from_logits_temperature() {
    let logits = Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0]);

    // Sample multiple times
    let mut samples = Vec::new();
    for _ in 0..10 {
        let sample = sample_from_logits(&logits, 0.8);
        samples.push(sample);
        assert!(sample < 4, "Sample should be valid index");
    }

    // With temperature, we should get some variation
    // (though this is probabilistic)
}

#[test]
fn test_sample_from_logits_high_temperature() {
    let mut logits = Array1::from_vec(vec![1.0, 1.0, 1.0, 1.0]);

    // With uniform logits, all should be equally likely
    let sample = sample_from_logits(&logits, 1.0);
    assert!(sample < 4);
}

#[test]
fn test_sample_from_logits_low_temperature() {
    let mut logits = Array1::from_vec(vec![0.0, 0.0, 10.0, 0.0]);

    // With very low temperature and one dominant logit,
    // should almost always pick the max
    let sample = sample_from_logits(&logits, 0.1);
    assert_eq!(sample, 2);
}

#[test]
fn test_sample_from_logits_valid_indices() {
    let logits = Array1::from_vec(vec![1.0, 2.0, 3.0]);

    for _ in 0..20 {
        let sample = sample_from_logits(&logits, 1.0);
        assert!(sample < 3, "Sample should be valid index");
    }
}

#[test]
fn test_model_clone() {
    let model = create_test_model();
    let cloned = model.clone();

    assert_eq!(model.vocab_size, cloned.vocab_size);
    assert_eq!(model.d_model, cloned.d_model);
    assert_eq!(model.n_layers, cloned.n_layers);
}

#[test]
fn test_model_different_configs() {
    // Test various valid configurations
    for (vocab_size, d_model, n_layers, n_heads) in [
        (20, 16, 1, 2),
        (50, 32, 2, 4),
        (100, 64, 4, 8),
    ] {
        let model = TransformerLM::new(vocab_size, d_model, n_layers, n_heads, 64, 16, 0.1);
        let input_ids = vec![0, 1, 2];

        let output = model.forward(&input_ids, false);
        assert_eq!(output.shape(), &[3, vocab_size]);
    }
}

#[test]
fn test_model_zero_input() {
    let model = create_test_model();
    let input_ids = vec![0, 0, 0];

    let output = model.forward(&input_ids, false);

    // Should handle repeated tokens
    assert_eq!(output.shape()[0], 3);
}

#[test]
fn test_model_sequential_tokens() {
    let model = create_test_model();
    let input_ids: Vec<usize> = (0..10).collect();

    let output = model.forward(&input_ids, false);

    assert_eq!(output.shape(), &[10, model.vocab_size]);
}

#[test]
fn test_model_deterministic_forward() {
    let model = create_test_model();
    let input_ids = vec![0, 1, 2];

    let output1 = model.forward(&input_ids, false);
    let output2 = model.forward(&input_ids, false);

    // In eval mode, should be deterministic
    for i in 0..output1.len() {
        assert_eq!(
            output1.as_slice().unwrap()[i],
            output2.as_slice().unwrap()[i]
        );
    }
}
