/// Common test utilities and helpers
///
/// This module provides shared functionality for all tests to avoid duplication

use llm_tutorial::{TransformerLM, CharTokenizer};

/// Create a small test model with consistent parameters
pub fn create_test_model() -> TransformerLM {
    TransformerLM::new(
        50,   // vocab_size
        32,   // d_model (smaller for faster tests)
        2,    // n_layers
        4,    // n_heads
        64,   // d_ff
        16,   // max_seq_len
        0.1,  // dropout
    )
}

/// Create a test tokenizer from sample text
pub fn create_test_tokenizer() -> CharTokenizer {
    let sample_text = "hello world! this is a test. the quick brown fox jumps.";
    CharTokenizer::from_text(sample_text)
}

/// Create a minimal test tokenizer with known vocabulary
pub fn create_minimal_tokenizer() -> CharTokenizer {
    let text = "abc";
    CharTokenizer::from_text(text)
}

/// Assert that two floats are approximately equal
pub fn assert_approx_eq(a: f32, b: f32, epsilon: f32) {
    assert!(
        (a - b).abs() < epsilon,
        "Values not approximately equal: {} vs {} (epsilon: {})",
        a, b, epsilon
    );
}

/// Create sample training data
pub fn create_sample_text() -> String {
    String::from(
        "The quick brown fox jumps over the lazy dog. \
         A journey of a thousand miles begins with a single step. \
         To be or not to be, that is the question."
    )
}
