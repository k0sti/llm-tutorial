/// Comprehensive tests for model checkpointing
///
/// Tests cover:
/// - Saving checkpoints
/// - Loading checkpoints
/// - Model/tokenizer persistence
/// - Round-trip consistency

mod common;

use llm_tutorial::{save_checkpoint, load_checkpoint};
use common::{create_test_model, create_test_tokenizer};
use std::fs;
use std::sync::atomic::{AtomicUsize, Ordering};

// Global counter for unique test paths
static TEST_COUNTER: AtomicUsize = AtomicUsize::new(0);

fn get_unique_test_path(name: &str) -> String {
    let id = TEST_COUNTER.fetch_add(1, Ordering::SeqCst);
    format!("test_checkpoints/{}_{}", name, id)
}

fn cleanup_test_checkpoint(path: &str) {
    // Clean up test files
    let _ = fs::remove_file(format!("{}.meta.json", path));
    let _ = fs::remove_file(format!("{}.tokenizer.json", path));
    let _ = fs::remove_file(format!("{}.weights.bin", path));

    // Try to clean up parent directory (may fail if not empty, which is fine)
    if let Some(parent) = std::path::Path::new(path).parent() {
        let _ = fs::remove_dir(parent);
    }
}

#[test]
fn test_save_checkpoint() {
    let model = create_test_model();
    let tokenizer = create_test_tokenizer();
    let path = get_unique_test_path("test_save");

    let result = save_checkpoint(&model, &tokenizer, &path, 100);

    assert!(result.is_ok());

    // Check that files were created
    assert!(std::path::Path::new(&format!("{}.meta.json", path)).exists());
    assert!(std::path::Path::new(&format!("{}.tokenizer.json", path)).exists());
    assert!(std::path::Path::new(&format!("{}.weights.bin", path)).exists());

    cleanup_test_checkpoint(&path);
}

#[test]
fn test_load_checkpoint() {
    let model = create_test_model();
    let tokenizer = create_test_tokenizer();
    let path = get_unique_test_path("test_load");

    // Save first
    let save_result = save_checkpoint(&model, &tokenizer, &path, 100);
    if let Err(ref e) = save_result {
        eprintln!("Save error: {}", e);
    }
    assert!(save_result.is_ok(), "Failed to save checkpoint");

    // Load
    let result = load_checkpoint(&path);
    if let Err(ref e) = result {
        eprintln!("Load error: {}", e);
    }
    assert!(result.is_ok(), "Failed to load checkpoint");

    let (loaded_model, loaded_tokenizer) = result.unwrap();

    // Check model parameters match
    assert_eq!(loaded_model.vocab_size, model.vocab_size);
    assert_eq!(loaded_model.d_model, model.d_model);
    assert_eq!(loaded_model.n_layers, model.n_layers);

    // Check tokenizer vocab size matches
    assert_eq!(loaded_tokenizer.vocab_size, tokenizer.vocab_size);

    cleanup_test_checkpoint(&path);
}

#[test]
fn test_checkpoint_round_trip() {
    let model = create_test_model();
    let tokenizer = create_test_tokenizer();
    let path = get_unique_test_path("test_roundtrip");

    // Save
    save_checkpoint(&model, &tokenizer, &path, 100).unwrap();

    // Load
    let (loaded_model, loaded_tokenizer) = load_checkpoint(&path).unwrap();

    // Check dimensions match
    assert_eq!(loaded_model.token_embedding.shape(), model.token_embedding.shape());
    assert_eq!(loaded_model.position_embedding.shape(), model.position_embedding.shape());

    // Check some embedding values
    assert_eq!(loaded_model.token_embedding[[0, 0]], model.token_embedding[[0, 0]]);
    assert_eq!(loaded_model.position_embedding[[0, 0]], model.position_embedding[[0, 0]]);

    cleanup_test_checkpoint(&path);
}

#[test]
fn test_checkpoint_tokenizer_preservation() {
    let model = create_test_model();
    let tokenizer = create_test_tokenizer();
    let path = get_unique_test_path("test_tokenizer");

    let test_text = "hello world";
    let encoded = tokenizer.encode(test_text);

    // Save
    save_checkpoint(&model, &tokenizer, &path, 100).unwrap();

    // Load
    let (_, loaded_tokenizer) = load_checkpoint(&path).unwrap();

    // Check encoding still works
    let loaded_encoded = loaded_tokenizer.encode(test_text);
    assert_eq!(encoded, loaded_encoded);

    // Check decoding still works
    let decoded = loaded_tokenizer.decode(&encoded);
    assert_eq!(decoded, test_text);

    cleanup_test_checkpoint(&path);
}

#[test]
fn test_load_nonexistent_checkpoint() {
    let result = load_checkpoint("test_checkpoints/nonexistent");

    assert!(result.is_err());
}

#[test]
fn test_save_checkpoint_creates_directory() {
    let model = create_test_model();
    let tokenizer = create_test_tokenizer();
    let path = get_unique_test_path("test_nested");

    let result = save_checkpoint(&model, &tokenizer, &path, 100);

    assert!(result.is_ok());

    // Check that the parent directory was created
    if let Some(parent) = std::path::Path::new(&path).parent() {
        assert!(parent.exists());
    }

    cleanup_test_checkpoint(&path);
}

#[test]
fn test_checkpoint_metadata() {
    let model = create_test_model();
    let tokenizer = create_test_tokenizer();
    let path = get_unique_test_path("test_metadata");

    save_checkpoint(&model, &tokenizer, &path, 42).unwrap();

    // Read metadata file
    let metadata_path = format!("{}.meta.json", path);
    let metadata_str = fs::read_to_string(metadata_path).unwrap();

    // Check that it contains expected fields
    assert!(metadata_str.contains("vocab_size"));
    assert!(metadata_str.contains("d_model"));
    assert!(metadata_str.contains("n_layers"));
    assert!(metadata_str.contains("training_steps"));

    cleanup_test_checkpoint(&path);
}

#[test]
fn test_checkpoint_different_models() {
    let model1 = create_test_model();
    let model2 = common::create_test_model();
    let tokenizer = create_test_tokenizer();

    let path1 = get_unique_test_path("model1");
    let path2 = get_unique_test_path("model2");

    save_checkpoint(&model1, &tokenizer, &path1, 100).unwrap();
    save_checkpoint(&model2, &tokenizer, &path2, 200).unwrap();

    let (loaded1, _) = load_checkpoint(&path1).unwrap();
    let (loaded2, _) = load_checkpoint(&path2).unwrap();

    assert_eq!(loaded1.vocab_size, model1.vocab_size);
    assert_eq!(loaded2.vocab_size, model2.vocab_size);

    cleanup_test_checkpoint(&path1);
    cleanup_test_checkpoint(&path2);
}

#[test]
fn test_checkpoint_preserves_embeddings() {
    let model = create_test_model();
    let tokenizer = create_test_tokenizer();
    let path = get_unique_test_path("test_embeddings");

    // Get some embedding values before saving
    let token_emb_value = model.token_embedding[[5, 10]];
    let pos_emb_value = model.position_embedding[[3, 7]];

    save_checkpoint(&model, &tokenizer, &path, 100).unwrap();

    let (loaded_model, _) = load_checkpoint(&path).unwrap();

    // Check that specific values are preserved
    assert_eq!(loaded_model.token_embedding[[5, 10]], token_emb_value);
    assert_eq!(loaded_model.position_embedding[[3, 7]], pos_emb_value);

    cleanup_test_checkpoint(&path);
}

#[test]
fn test_multiple_save_load_cycles() {
    let mut model = create_test_model();
    let tokenizer = create_test_tokenizer();
    let path = get_unique_test_path("test_cycles");

    // Modify a value
    model.token_embedding[[0, 0]] = 42.0;

    // Save and load multiple times
    for _ in 0..3 {
        save_checkpoint(&model, &tokenizer, &path, 100).unwrap();
        let (loaded, _) = load_checkpoint(&path).unwrap();
        model = loaded;
    }

    // Check value is still preserved
    assert_eq!(model.token_embedding[[0, 0]], 42.0);

    cleanup_test_checkpoint(&path);
}

#[test]
fn test_checkpoint_with_special_chars() {
    let model = create_test_model();
    let text = "hello world! 123 @#$";
    let tokenizer = llm_tutorial::CharTokenizer::from_text(text);
    let path = get_unique_test_path("test_special");

    save_checkpoint(&model, &tokenizer, &path, 100).unwrap();

    let (_, loaded_tokenizer) = load_checkpoint(&path).unwrap();

    let encoded = loaded_tokenizer.encode(text);
    let decoded = loaded_tokenizer.decode(&encoded);

    assert_eq!(decoded, text);

    cleanup_test_checkpoint(&path);
}
