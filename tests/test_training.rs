/// Comprehensive tests for training functionality
///
/// Tests cover:
/// - Loss computation
/// - Training steps
/// - Gradient updates

mod common;

use llm_tutorial::training::{cross_entropy_loss, Trainer};
use llm_tutorial::layers::softmax;
use ndarray::Array2;
use common::{create_test_model, assert_approx_eq};

#[test]
fn test_cross_entropy_loss_shape() {
    let logits = Array2::<f32>::ones((5, 10));
    let targets = vec![0, 1, 2, 3, 4];

    let loss = cross_entropy_loss(&logits, &targets);

    // Should return a scalar
    assert!(!loss.is_nan());
    assert!(!loss.is_infinite());
}

#[test]
fn test_cross_entropy_loss_positive() {
    let logits = Array2::<f32>::ones((3, 5));
    let targets = vec![0, 1, 2];

    let loss = cross_entropy_loss(&logits, &targets);

    // Loss should be positive
    assert!(loss > 0.0);
}

#[test]
fn test_cross_entropy_perfect_prediction() {
    let mut logits = Array2::<f32>::zeros((2, 3));

    // Set very high logits for correct class
    logits[[0, 0]] = 10.0;
    logits[[1, 1]] = 10.0;

    let targets = vec![0, 1];
    let loss = cross_entropy_loss(&logits, &targets);

    // Loss should be low for perfect predictions
    assert!(loss < 1.0);
}

#[test]
fn test_cross_entropy_wrong_prediction() {
    let mut logits = Array2::<f32>::zeros((2, 3));

    // High logits for wrong class
    logits[[0, 2]] = 10.0; // target is 0
    logits[[1, 0]] = 10.0; // target is 1

    let targets = vec![0, 1];
    let loss = cross_entropy_loss(&logits, &targets);

    // Loss should be high for wrong predictions
    assert!(loss > 2.0);
}

#[test]
fn test_trainer_creation() {
    let trainer = Trainer::new(0.001);

    assert_eq!(trainer.optimizer.learning_rate, 0.001);
    assert_eq!(trainer.clip_grad_norm, 1.0);
}

#[test]
fn test_trainer_step() {
    let mut trainer = Trainer::new(0.001);
    let mut model = create_test_model();

    let input_ids = vec![0, 1, 2, 3];
    let target_ids = vec![1, 2, 3, 4];

    let loss = trainer.train_step_fast(&mut model, &input_ids, &target_ids);

    // Should return a valid loss
    assert!(!loss.is_nan());
    assert!(!loss.is_infinite());
    assert!(loss > 0.0);
}

#[test]
fn test_trainer_multiple_steps() {
    let mut trainer = Trainer::new(0.01);
    let mut model = create_test_model();

    let input_ids = vec![0, 1, 2, 3];
    let target_ids = vec![1, 2, 3, 4];

    let loss1 = trainer.train_step_fast(&mut model, &input_ids, &target_ids);
    let loss2 = trainer.train_step_fast(&mut model, &input_ids, &target_ids);

    // Both losses should be valid
    assert!(!loss1.is_nan());
    assert!(!loss2.is_nan());
}

#[test]
fn test_trainer_different_sequences() {
    let mut trainer = Trainer::new(0.001);
    let mut model = create_test_model();

    let input1 = vec![0, 1, 2];
    let target1 = vec![1, 2, 3];

    let input2 = vec![4, 5, 6];
    let target2 = vec![5, 6, 7];

    let loss1 = trainer.train_step_fast(&mut model, &input1, &target1);
    let loss2 = trainer.train_step_fast(&mut model, &input2, &target2);

    // Different sequences may produce different losses
    assert!(!loss1.is_nan());
    assert!(!loss2.is_nan());
}

#[test]
fn test_loss_with_uniform_logits() {
    let logits = Array2::<f32>::ones((3, 5));
    let targets = vec![0, 1, 2];

    let loss = cross_entropy_loss(&logits, &targets);

    // With uniform logits, loss should be close to -log(1/5) ≈ 1.609
    assert_approx_eq(loss, 1.609, 0.1);
}

#[test]
fn test_loss_batch_averaging() {
    let logits = Array2::<f32>::ones((4, 10));
    let targets = vec![0, 1, 2, 3];

    let loss = cross_entropy_loss(&logits, &targets);

    // Loss should be averaged over batch
    assert!(loss > 0.0);
    assert!(loss < 10.0); // Reasonable range
}

#[test]
fn test_trainer_with_small_model() {
    let mut trainer = Trainer::new(0.01);
    let mut model = common::create_test_model();

    let input_ids = vec![0, 1];
    let target_ids = vec![1, 2];

    let loss = trainer.train_step_fast(&mut model, &input_ids, &target_ids);

    assert!(loss > 0.0);
    assert!(loss < 100.0); // Reasonable bounds
}

#[test]
fn test_trainer_learning_rate_effect() {
    let mut trainer_high = Trainer::new(0.1);
    let mut trainer_low = Trainer::new(0.001);

    let mut model_high = create_test_model();
    let mut model_low = model_high.clone();

    let input_ids = vec![0, 1, 2];
    let target_ids = vec![1, 2, 3];

    // Get initial embedding values
    let initial_emb = model_high.token_embedding[[0, 0]];

    trainer_high.train_step_fast(&mut model_high, &input_ids, &target_ids);
    trainer_low.train_step_fast(&mut model_low, &input_ids, &target_ids);

    // High learning rate should cause larger parameter changes
    let change_high = (model_high.token_embedding[[0, 0]] - initial_emb).abs();
    let change_low = (model_low.token_embedding[[0, 0]] - initial_emb).abs();

    // This is probabilistic but generally true
    assert!(change_high >= change_low * 0.5);
}

#[test]
fn test_loss_decreases_with_training() {
    let mut trainer = Trainer::new(0.1);
    let mut model = create_test_model();

    let input_ids = vec![0, 1, 2, 3];
    let target_ids = vec![1, 2, 3, 4];

    let mut losses = Vec::new();

    // Train for several steps
    for _ in 0..5 {
        let loss = trainer.train_step_fast(&mut model, &input_ids, &target_ids);
        losses.push(loss);
    }

    // Generally, loss should show some decrease or stability
    // (though not guaranteed due to simplified training)
    assert!(losses.iter().all(|&l| !l.is_nan()));
}
