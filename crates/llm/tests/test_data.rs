/// Comprehensive tests for data loading utilities
///
/// Tests cover:
/// - DataLoader creation
/// - Batch generation
/// - Input/target alignment
/// - Edge cases

mod common;

use llm_tutorial::data::DataLoader;

#[test]
fn test_dataloader_creation() {
    let tokens: Vec<usize> = (0..100).collect();
    let loader = DataLoader::new(tokens, 10, 4);

    assert_eq!(loader.seq_len, 10);
    assert_eq!(loader.batch_size, 4);
}

#[test]
fn test_dataloader_next_batch() {
    let tokens: Vec<usize> = (0..100).collect();
    let mut loader = DataLoader::new(tokens, 10, 2);

    let batch = loader.next_batch();
    assert!(batch.is_some());

    let (inputs, targets) = batch.unwrap();
    assert_eq!(inputs.len(), 2); // batch_size
    assert_eq!(targets.len(), 2);
}

#[test]
fn test_dataloader_input_target_alignment() {
    let tokens: Vec<usize> = (0..50).collect();
    let mut loader = DataLoader::new(tokens, 5, 1);

    let batch = loader.next_batch().unwrap();
    let (inputs, targets) = batch;

    // Targets should be inputs shifted by 1
    let input = &inputs[0];
    let target = &targets[0];

    for i in 0..input.len() {
        assert_eq!(input[i] + 1, target[i]);
    }
}

#[test]
fn test_dataloader_sequence_length() {
    let tokens: Vec<usize> = (0..100).collect();
    let mut loader = DataLoader::new(tokens.clone(), 15, 3);

    let batch = loader.next_batch().unwrap();
    let (inputs, targets) = batch;

    for input in inputs {
        assert_eq!(input.len(), 15);
    }

    for target in targets {
        assert_eq!(target.len(), 15);
    }
}

#[test]
fn test_dataloader_exhaustion() {
    let tokens: Vec<usize> = (0..30).collect();
    let mut loader = DataLoader::new(tokens, 5, 2);

    let mut count = 0;
    while loader.next_batch().is_some() {
        count += 1;
        if count > 10 {
            break; // Safety limit
        }
    }

    // Should eventually exhaust
    assert!(count > 0);
}

#[test]
fn test_dataloader_reset() {
    let tokens: Vec<usize> = (0..50).collect();
    let mut loader = DataLoader::new(tokens, 10, 2);

    // Get first batch
    let first_batch = loader.next_batch().unwrap();

    // Reset and get first batch again
    loader.reset();
    let reset_batch = loader.next_batch().unwrap();

    // Should be the same
    assert_eq!(first_batch.0[0], reset_batch.0[0]);
}

#[test]
fn test_dataloader_num_batches() {
    let tokens: Vec<usize> = (0..100).collect();
    let loader = DataLoader::new(tokens, 10, 2);

    let num_batches = loader.num_batches();
    assert!(num_batches > 0);
}

#[test]
fn test_dataloader_small_dataset() {
    let tokens: Vec<usize> = vec![0, 1, 2, 3, 4, 5];
    let mut loader = DataLoader::new(tokens, 2, 1);

    let batch = loader.next_batch();
    assert!(batch.is_some());
}

#[test]
fn test_dataloader_batch_size() {
    let tokens: Vec<usize> = (0..100).collect();
    let mut loader = DataLoader::new(tokens, 5, 3);

    let batch = loader.next_batch().unwrap();
    let (inputs, targets) = batch;

    // Should return up to batch_size sequences
    assert!(inputs.len() <= 3);
    assert_eq!(inputs.len(), targets.len());
}

#[test]
fn test_dataloader_sequential_access() {
    let tokens: Vec<usize> = (0..50).collect();
    let mut loader = DataLoader::new(tokens, 5, 1);

    let batch1 = loader.next_batch().unwrap();
    let batch2 = loader.next_batch().unwrap();

    let (inputs1, _) = batch1;
    let (inputs2, _) = batch2;

    // Second batch should start at the position after the first batch's seq_len
    // First batch: [0, 1, 2, 3, 4], starts at pos 0
    // After first batch, pos advances by seq_len (5), so next batch starts at 5
    assert_eq!(inputs1[0][inputs1[0].len() - 1] + 1, inputs2[0][0]);
}

#[test]
fn test_dataloader_none_when_exhausted() {
    let tokens: Vec<usize> = (0..20).collect();
    let mut loader = DataLoader::new(tokens, 5, 1);

    // Exhaust the loader
    while loader.next_batch().is_some() {}

    // Next call should return None
    assert!(loader.next_batch().is_none());
}

#[test]
fn test_dataloader_reset_after_exhaustion() {
    let tokens: Vec<usize> = (0..30).collect();
    let mut loader = DataLoader::new(tokens, 5, 1);

    // Exhaust
    while loader.next_batch().is_some() {}

    // Reset and try again
    loader.reset();
    let batch = loader.next_batch();

    assert!(batch.is_some());
}

#[test]
fn test_dataloader_single_token() {
    let tokens: Vec<usize> = (0..100).collect();
    let mut loader = DataLoader::new(tokens, 1, 1);

    let batch = loader.next_batch();
    assert!(batch.is_some());

    let (inputs, targets) = batch.unwrap();
    assert_eq!(inputs[0].len(), 1);
    assert_eq!(targets[0].len(), 1);
}

#[test]
fn test_dataloader_large_batch() {
    let tokens: Vec<usize> = (0..1000).collect();
    let mut loader = DataLoader::new(tokens, 10, 50);

    let batch = loader.next_batch();
    assert!(batch.is_some());

    let (inputs, targets) = batch.unwrap();
    assert!(inputs.len() <= 50);
}

#[test]
fn test_dataloader_values_in_bounds() {
    let tokens: Vec<usize> = (0..50).collect();
    let mut loader = DataLoader::new(tokens.clone(), 5, 2);

    let batch = loader.next_batch().unwrap();
    let (inputs, targets) = batch;

    for input in inputs {
        for &val in &input {
            assert!(val < tokens.len());
        }
    }

    for target in targets {
        for &val in &target {
            assert!(val < tokens.len());
        }
    }
}
