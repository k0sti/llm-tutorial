/// Comprehensive tests for multi-head attention mechanism
///
/// Tests cover:
/// - Attention initialization
/// - Forward pass dimensions
/// - Causal masking
/// - Multiple heads

mod common;

use ndarray::Array2;
use llm_tutorial::attention::{MultiHeadAttention, create_causal_mask};

#[test]
fn test_attention_creation() {
    let attention = MultiHeadAttention::new(64, 8);

    assert_eq!(attention.d_model, 64);
    assert_eq!(attention.n_heads, 8);
    assert_eq!(attention.head_dim, 8); // 64 / 8
}

#[test]
fn test_attention_dimension_check() {
    // Should panic if d_model not divisible by n_heads
    let result = std::panic::catch_unwind(|| {
        MultiHeadAttention::new(64, 7);
    });

    assert!(result.is_err());
}

#[test]
fn test_attention_forward_shape() {
    let attention = MultiHeadAttention::new(32, 4);
    let input = Array2::<f32>::ones((10, 32)); // seq_len=10, d_model=32

    let output = attention.forward(&input, None);

    assert_eq!(output.shape(), &[10, 32]);
}

#[test]
fn test_attention_with_mask() {
    let attention = MultiHeadAttention::new(32, 4);
    let input = Array2::<f32>::ones((5, 32));
    let mask = create_causal_mask(5);

    let output = attention.forward(&input, Some(&mask));

    assert_eq!(output.shape(), &[5, 32]);
}

#[test]
fn test_create_causal_mask_shape() {
    let mask = create_causal_mask(10);

    assert_eq!(mask.shape(), &[10, 10]);
}

#[test]
fn test_causal_mask_lower_triangular() {
    let mask = create_causal_mask(5);

    // Check that it's lower triangular (including diagonal)
    for i in 0..5 {
        for j in 0..5 {
            if j <= i {
                assert!(mask[[i, j]], "Position [{}, {}] should be true", i, j);
            } else {
                assert!(!mask[[i, j]], "Position [{}, {}] should be false", i, j);
            }
        }
    }
}

#[test]
fn test_causal_mask_diagonal() {
    let mask = create_causal_mask(5);

    // Diagonal should be true
    for i in 0..5 {
        assert!(mask[[i, i]]);
    }
}

#[test]
fn test_attention_single_head() {
    let attention = MultiHeadAttention::new(16, 1);
    let input = Array2::<f32>::ones((3, 16));

    let output = attention.forward(&input, None);

    assert_eq!(output.shape(), &[3, 16]);
}

#[test]
fn test_attention_multiple_heads() {
    let attention = MultiHeadAttention::new(64, 8);
    let input = Array2::<f32>::ones((4, 64));

    let output = attention.forward(&input, None);

    assert_eq!(output.shape(), &[4, 64]);
}

#[test]
fn test_attention_different_sequence_lengths() {
    let attention = MultiHeadAttention::new(32, 4);

    for seq_len in [1, 5, 10, 20] {
        let input = Array2::<f32>::ones((seq_len, 32));
        let output = attention.forward(&input, None);
        assert_eq!(output.shape(), &[seq_len, 32]);
    }
}

#[test]
fn test_attention_with_varying_input() {
    let attention = MultiHeadAttention::new(16, 2);
    let mut input = Array2::<f32>::zeros((3, 16));

    // Set varying input values
    for i in 0..3 {
        for j in 0..16 {
            input[[i, j]] = (i * 16 + j) as f32 / 100.0;
        }
    }

    let output = attention.forward(&input, None);

    // Output should not be all zeros or all the same
    let first = output[[0, 0]];
    let mut has_different = false;

    for &val in output.iter() {
        if (val - first).abs() > 0.001 {
            has_different = true;
            break;
        }
    }

    assert!(has_different, "Attention output should vary");
}

#[test]
fn test_causal_mask_size_one() {
    let mask = create_causal_mask(1);

    assert_eq!(mask.shape(), &[1, 1]);
    assert!(mask[[0, 0]]);
}

#[test]
fn test_causal_mask_blocks_future() {
    let mask = create_causal_mask(4);

    // Position 0 can only see position 0
    assert!(mask[[0, 0]]);
    assert!(!mask[[0, 1]]);
    assert!(!mask[[0, 2]]);
    assert!(!mask[[0, 3]]);

    // Position 1 can see positions 0 and 1
    assert!(mask[[1, 0]]);
    assert!(mask[[1, 1]]);
    assert!(!mask[[1, 2]]);
    assert!(!mask[[1, 3]]);

    // Position 3 can see all positions
    assert!(mask[[3, 0]]);
    assert!(mask[[3, 1]]);
    assert!(mask[[3, 2]]);
    assert!(mask[[3, 3]]);
}

#[test]
fn test_attention_output_not_nan() {
    let attention = MultiHeadAttention::new(32, 4);
    let input = Array2::<f32>::ones((5, 32));

    let output = attention.forward(&input, None);

    for &val in output.iter() {
        assert!(!val.is_nan(), "Output should not contain NaN");
        assert!(!val.is_infinite(), "Output should not be infinite");
    }
}

#[test]
fn test_attention_deterministic() {
    let attention = MultiHeadAttention::new(16, 2);
    let input = Array2::<f32>::ones((3, 16));

    let output1 = attention.forward(&input, None);
    let output2 = attention.forward(&input, None);

    // Should produce same output for same input
    for i in 0..output1.len() {
        assert_eq!(output1.as_slice().unwrap()[i], output2.as_slice().unwrap()[i]);
    }
}

#[test]
fn test_attention_head_dimensions() {
    // Test various valid head configurations
    for (d_model, n_heads) in [(32, 2), (64, 4), (128, 8), (256, 16)] {
        let attention = MultiHeadAttention::new(d_model, n_heads);
        assert_eq!(attention.head_dim, d_model / n_heads);
    }
}
