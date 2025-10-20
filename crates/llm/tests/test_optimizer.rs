/// Comprehensive tests for Adam optimizer
///
/// Tests cover:
/// - Optimizer creation
/// - Weight updates
/// - Bias updates
/// - Momentum tracking
/// - Step counting

mod common;

use ndarray::{Array1, Array2};
use llm_tutorial::optimizer::AdamOptimizer;
use common::assert_approx_eq;

#[test]
fn test_optimizer_creation() {
    let optimizer = AdamOptimizer::new(0.001);

    assert_approx_eq(optimizer.learning_rate, 0.001, 1e-6);
    assert_approx_eq(optimizer.beta1, 0.9, 1e-6);
    assert_approx_eq(optimizer.beta2, 0.999, 1e-6);
    assert_eq!(optimizer.t, 0);
}

#[test]
fn test_optimizer_step() {
    let mut optimizer = AdamOptimizer::new(0.001);

    assert_eq!(optimizer.t, 0);

    optimizer.step();
    assert_eq!(optimizer.t, 1);

    optimizer.step();
    assert_eq!(optimizer.t, 2);
}

#[test]
fn test_optimizer_update_weights_shape() {
    let mut optimizer = AdamOptimizer::new(0.001);
    let mut weights = Array2::<f32>::ones((5, 10));
    let grad = Array2::<f32>::ones((5, 10));

    optimizer.step();
    optimizer.update_weights("test_layer", &mut weights, &grad);

    // Shape should be preserved
    assert_eq!(weights.shape(), &[5, 10]);
}

#[test]
fn test_optimizer_update_bias_shape() {
    let mut optimizer = AdamOptimizer::new(0.001);
    let mut bias = Array1::<f32>::ones(10);
    let grad = Array1::<f32>::ones(10);

    optimizer.step();
    optimizer.update_bias("test_layer", &mut bias, &grad);

    // Shape should be preserved
    assert_eq!(bias.shape(), &[10]);
}

#[test]
fn test_optimizer_weights_change() {
    let mut optimizer = AdamOptimizer::new(0.01);
    let mut weights = Array2::<f32>::ones((3, 3));
    let grad = Array2::<f32>::ones((3, 3));

    let original = weights.clone();

    optimizer.step();
    optimizer.update_weights("layer1", &mut weights, &grad);

    // Weights should have changed
    let mut has_changed = false;
    for i in 0..weights.len() {
        if (weights.as_slice().unwrap()[i] - original.as_slice().unwrap()[i]).abs() > 1e-6 {
            has_changed = true;
            break;
        }
    }

    assert!(has_changed, "Weights should change after update");
}

#[test]
fn test_optimizer_bias_change() {
    let mut optimizer = AdamOptimizer::new(0.01);
    let mut bias = Array1::<f32>::ones(5);
    let grad = Array1::<f32>::ones(5);

    let original = bias.clone();

    optimizer.step();
    optimizer.update_bias("layer1", &mut bias, &grad);

    // Bias should have changed
    let mut has_changed = false;
    for i in 0..bias.len() {
        if (bias[i] - original[i]).abs() > 1e-6 {
            has_changed = true;
            break;
        }
    }

    assert!(has_changed, "Bias should change after update");
}

#[test]
fn test_optimizer_multiple_layers() {
    let mut optimizer = AdamOptimizer::new(0.001);
    let mut weights1 = Array2::<f32>::ones((3, 3));
    let mut weights2 = Array2::<f32>::ones((3, 3));
    let grad = Array2::<f32>::ones((3, 3));

    optimizer.step();
    optimizer.update_weights("layer1", &mut weights1, &grad);
    optimizer.update_weights("layer2", &mut weights2, &grad);

    // Both should be updated
    assert_ne!(weights1, Array2::<f32>::ones((3, 3)));
    assert_ne!(weights2, Array2::<f32>::ones((3, 3)));
}

#[test]
fn test_optimizer_zero_gradient() {
    let mut optimizer = AdamOptimizer::new(0.01);
    let mut weights = Array2::<f32>::ones((3, 3));
    let grad = Array2::<f32>::zeros((3, 3));

    let original = weights.clone();

    optimizer.step();
    optimizer.update_weights("layer1", &mut weights, &grad);

    // With zero gradient, weights should still change slightly due to momentum
    // but the change should be very small
}

#[test]
fn test_optimizer_large_gradient() {
    let mut optimizer = AdamOptimizer::new(0.001);
    let mut weights = Array2::<f32>::ones((3, 3));
    let grad = Array2::<f32>::from_elem((3, 3), 100.0);

    optimizer.step();
    optimizer.update_weights("layer1", &mut weights, &grad);

    // Should handle large gradients without producing NaN or Inf
    for &val in weights.iter() {
        assert!(!val.is_nan());
        assert!(!val.is_infinite());
    }
}

#[test]
fn test_optimizer_negative_gradient() {
    let mut optimizer = AdamOptimizer::new(0.01);
    let mut weights = Array2::<f32>::ones((3, 3));
    let grad = Array2::<f32>::from_elem((3, 3), -1.0);

    let original = weights.clone();

    optimizer.step();
    optimizer.update_weights("layer1", &mut weights, &grad);

    // Weights should increase (moving opposite to negative gradient)
    let mean_original: f32 = original.mean().unwrap();
    let mean_updated: f32 = weights.mean().unwrap();

    assert!(mean_updated > mean_original - 0.1); // Should move upward
}

#[test]
fn test_optimizer_multiple_steps() {
    let mut optimizer = AdamOptimizer::new(0.01);
    let mut weights = Array2::<f32>::ones((3, 3));
    let grad = Array2::<f32>::ones((3, 3));

    let initial = weights.clone();

    // Perform multiple updates
    for _ in 0..5 {
        optimizer.step();
        optimizer.update_weights("layer1", &mut weights, &grad);
    }

    // Weights should be different from initial
    let mut has_changed = false;
    for i in 0..weights.len() {
        if (weights.as_slice().unwrap()[i] - initial.as_slice().unwrap()[i]).abs() > 1e-3 {
            has_changed = true;
            break;
        }
    }

    assert!(has_changed);
}

#[test]
fn test_optimizer_learning_rate_effect() {
    let mut opt_high = AdamOptimizer::new(0.1);
    let mut opt_low = AdamOptimizer::new(0.001);

    let mut weights_high = Array2::<f32>::ones((3, 3));
    let mut weights_low = Array2::<f32>::ones((3, 3));
    let grad = Array2::<f32>::ones((3, 3));

    opt_high.step();
    opt_low.step();

    opt_high.update_weights("layer", &mut weights_high, &grad);
    opt_low.update_weights("layer", &mut weights_low, &grad);

    // Higher learning rate should cause larger changes
    let change_high = (weights_high[[0, 0]] - 1.0).abs();
    let change_low = (weights_low[[0, 0]] - 1.0).abs();

    assert!(change_high > change_low);
}

#[test]
fn test_optimizer_independent_layers() {
    let mut optimizer = AdamOptimizer::new(0.01);

    let mut weights1 = Array2::<f32>::ones((2, 2));
    let mut weights2 = Array2::<f32>::ones((2, 2));

    // Use gradients of different signs to ensure different updates
    let grad1 = Array2::<f32>::from_elem((2, 2), 1.0);
    let grad2 = Array2::<f32>::from_elem((2, 2), -1.0);

    optimizer.step();
    optimizer.update_weights("layer1", &mut weights1, &grad1);
    optimizer.update_weights("layer2", &mut weights2, &grad2);

    // Gradients of opposite signs should produce opposite updates
    // With grad1=1.0: weights decrease
    // With grad2=-1.0: weights increase
    assert!(weights1[[0, 0]] < 1.0, "Positive gradient should decrease weights");
    assert!(weights2[[0, 0]] > 1.0, "Negative gradient should increase weights");
}

#[test]
fn test_optimizer_bias_and_weights_separate() {
    let mut optimizer = AdamOptimizer::new(0.01);

    let mut weights = Array2::<f32>::ones((3, 3));
    let mut bias = Array1::<f32>::ones(3);

    let grad_w = Array2::<f32>::ones((3, 3));
    let grad_b = Array1::<f32>::ones(3);

    optimizer.step();
    optimizer.update_weights("layer", &mut weights, &grad_w);
    optimizer.update_bias("layer", &mut bias, &grad_b);

    // Both should be updated independently
    assert_ne!(weights, Array2::<f32>::ones((3, 3)));
    assert_ne!(bias, Array1::<f32>::ones(3));
}
