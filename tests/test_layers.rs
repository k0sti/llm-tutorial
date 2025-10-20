/// Comprehensive tests for neural network layers
///
/// Tests cover:
/// - Linear layer forward pass and dimensions
/// - Layer normalization correctness
/// - GELU activation function
/// - Softmax function
/// - Dropout behavior

mod common;

use ndarray::Array2;
use llm_tutorial::layers::{Linear, LayerNorm, gelu, softmax, Dropout};
use common::assert_approx_eq;

#[test]
fn test_linear_layer_dimensions() {
    let linear = Linear::new(10, 20);

    assert_eq!(linear.weights.shape(), &[10, 20]);
    assert_eq!(linear.bias.shape(), &[20]);
}

#[test]
fn test_linear_forward_shape() {
    let linear = Linear::new(10, 20);
    let input = Array2::<f32>::zeros((5, 10)); // batch_size=5, in_features=10

    let output = linear.forward(&input);

    assert_eq!(output.shape(), &[5, 20]); // batch_size=5, out_features=20
}

#[test]
fn test_linear_bias_effect() {
    let mut linear = Linear::new(2, 2);

    // Set known weights and bias
    linear.weights[[0, 0]] = 1.0;
    linear.weights[[0, 1]] = 0.0;
    linear.weights[[1, 0]] = 0.0;
    linear.weights[[1, 1]] = 1.0;
    linear.bias[0] = 1.0;
    linear.bias[1] = 2.0;

    let input = Array2::<f32>::zeros((1, 2));
    let output = linear.forward(&input);

    // Output should be just the bias when input is zero
    assert_approx_eq(output[[0, 0]], 1.0, 0.001);
    assert_approx_eq(output[[0, 1]], 2.0, 0.001);
}

#[test]
fn test_layer_norm_dimensions() {
    let ln = LayerNorm::new(10);

    assert_eq!(ln.gamma.shape(), &[10]);
    assert_eq!(ln.beta.shape(), &[10]);
}

#[test]
fn test_layer_norm_forward_shape() {
    let ln = LayerNorm::new(10);
    let input = Array2::<f32>::ones((5, 10));

    let output = ln.forward(&input);

    assert_eq!(output.shape(), input.shape());
}

#[test]
fn test_layer_norm_mean_variance() {
    let ln = LayerNorm::new(4);
    let mut input = Array2::<f32>::zeros((1, 4));

    // Set input to known values
    input[[0, 0]] = 1.0;
    input[[0, 1]] = 2.0;
    input[[0, 2]] = 3.0;
    input[[0, 3]] = 4.0;

    let output = ln.forward(&input);

    // After layer norm, mean should be close to 0 and variance close to 1
    let mean: f32 = output.row(0).mean().unwrap();
    let variance: f32 = output.row(0).mapv(|x| x * x).mean().unwrap();

    assert_approx_eq(mean, 0.0, 0.01);
    assert_approx_eq(variance, 1.0, 0.1); // Variance should be close to 1
}

#[test]
fn test_gelu_zero() {
    let input = Array2::<f32>::zeros((2, 3));
    let output = gelu(&input);

    // GELU(0) ≈ 0
    for &val in output.iter() {
        assert_approx_eq(val, 0.0, 0.001);
    }
}

#[test]
fn test_gelu_positive() {
    let mut input = Array2::<f32>::zeros((1, 1));
    input[[0, 0]] = 1.0;

    let output = gelu(&input);

    // GELU(1) ≈ 0.841
    assert_approx_eq(output[[0, 0]], 0.841, 0.01);
}

#[test]
fn test_gelu_shape_preservation() {
    let input = Array2::<f32>::ones((5, 10));
    let output = gelu(&input);

    assert_eq!(output.shape(), input.shape());
}

#[test]
fn test_softmax_shape() {
    let input = Array2::<f32>::ones((3, 5));
    let output = softmax(&input);

    assert_eq!(output.shape(), input.shape());
}

#[test]
fn test_softmax_sum_to_one() {
    let input = Array2::<f32>::ones((2, 4));
    let output = softmax(&input);

    // Each row should sum to 1
    for row in output.axis_iter(ndarray::Axis(0)) {
        let sum: f32 = row.sum();
        assert_approx_eq(sum, 1.0, 0.001);
    }
}

#[test]
fn test_softmax_uniform_input() {
    let input = Array2::<f32>::ones((1, 4));
    let output = softmax(&input);

    // All values should be equal (0.25) for uniform input
    for &val in output.iter() {
        assert_approx_eq(val, 0.25, 0.001);
    }
}

#[test]
fn test_softmax_max_selection() {
    let mut input = Array2::<f32>::zeros((1, 4));
    input[[0, 0]] = 1.0;
    input[[0, 1]] = 2.0;
    input[[0, 2]] = 3.0;  // Maximum
    input[[0, 3]] = 1.0;

    let output = softmax(&input);

    // The maximum position should have highest probability
    let max_idx = output.row(0)
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .map(|(idx, _)| idx)
        .unwrap();

    assert_eq!(max_idx, 2);
}

#[test]
fn test_dropout_no_training() {
    let dropout = Dropout::new(0.5);
    let input = Array2::<f32>::ones((3, 4));

    let output = dropout.forward(&input, false); // training=false

    // Should return input unchanged when not training
    assert_eq!(output, input);
}

#[test]
fn test_dropout_zero_probability() {
    let dropout = Dropout::new(0.0);
    let input = Array2::<f32>::ones((3, 4));

    let output = dropout.forward(&input, true);

    // Should return input unchanged with p=0
    assert_eq!(output, input);
}

#[test]
fn test_dropout_training_shape() {
    let dropout = Dropout::new(0.3);
    let input = Array2::<f32>::ones((5, 6));

    let output = dropout.forward(&input, true);

    assert_eq!(output.shape(), input.shape());
}

#[test]
fn test_dropout_scaling() {
    let dropout = Dropout::new(0.5);
    let input = Array2::<f32>::ones((100, 100));

    let output = dropout.forward(&input, true);

    // Average should be close to 1.0 due to scaling (not 0.5)
    let mean: f32 = output.mean().unwrap();
    assert_approx_eq(mean, 1.0, 0.2); // Rough approximation with randomness
}

#[test]
fn test_linear_weight_initialization_bounds() {
    let linear = Linear::new(100, 100);

    // Weights should be initialized with reasonable bounds
    let max = linear.weights.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let min = linear.weights.iter().cloned().fold(f32::INFINITY, f32::min);

    // Should be roughly in range [-0.2, 0.2] for size 100
    assert!(max < 1.0);
    assert!(min > -1.0);
}

#[test]
fn test_layer_norm_gamma_beta_initialization() {
    let ln = LayerNorm::new(10);

    // Gamma should be initialized to ones
    for &val in ln.gamma.iter() {
        assert_approx_eq(val, 1.0, 0.001);
    }

    // Beta should be initialized to zeros
    for &val in ln.beta.iter() {
        assert_approx_eq(val, 0.0, 0.001);
    }
}
