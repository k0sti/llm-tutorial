use std::fs::{File, create_dir_all};
use std::io::{Write, Read, BufWriter, BufReader};
use std::path::Path;
use serde::{Serialize, Deserialize};
use crate::model::TransformerLM;
use crate::tokenizer::CharTokenizer;

/// Model checkpoint metadata
#[derive(Serialize, Deserialize)]
pub struct CheckpointMetadata {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub max_seq_len: usize,
    pub dropout: f32,
    pub training_steps: usize,
}

/// Save model checkpoint
pub fn save_checkpoint(
    model: &TransformerLM,
    tokenizer: &CharTokenizer,
    path: &str,
    training_steps: usize,
) -> std::io::Result<()> {
    // Create directory if it doesn't exist
    if let Some(parent) = Path::new(path).parent() {
        create_dir_all(parent)?;
    }

    let metadata = CheckpointMetadata {
        vocab_size: model.vocab_size,
        d_model: model.d_model,
        n_layers: model.n_layers,
        n_heads: model.n_heads,
        d_ff: model.d_ff,
        max_seq_len: model.max_seq_len,
        dropout: model.dropout,
        training_steps,
    };

    // Save metadata
    let metadata_path = format!("{}.meta.json", path);
    let metadata_json = serde_json::to_string_pretty(&metadata)?;
    let mut file = File::create(metadata_path)?;
    file.write_all(metadata_json.as_bytes())?;

    // Save tokenizer
    let tokenizer_path = format!("{}.tokenizer.json", path);
    let tokenizer_data = TokenizerData {
        char_to_idx: tokenizer.char_to_idx.iter().map(|(k, v)| (*k, *v)).collect(),
        idx_to_char: tokenizer.idx_to_char.iter().map(|(k, v)| (*k, *v)).collect(),
        vocab_size: tokenizer.vocab_size,
    };
    let tokenizer_json = serde_json::to_string_pretty(&tokenizer_data)?;
    let mut file = File::create(tokenizer_path)?;
    file.write_all(tokenizer_json.as_bytes())?;

    // Save model weights (as binary)
    let weights_path = format!("{}.weights.bin", path);
    let file = File::create(weights_path)?;
    let mut writer = BufWriter::new(file);

    // Write token embeddings
    let token_emb_flat: Vec<f32> = model.token_embedding.iter().cloned().collect();
    write_array(&mut writer, &token_emb_flat)?;

    // Write position embeddings
    let pos_emb_flat: Vec<f32> = model.position_embedding.iter().cloned().collect();
    write_array(&mut writer, &pos_emb_flat)?;

    println!("✓ Checkpoint saved to {}", path);
    Ok(())
}

/// Load model checkpoint
pub fn load_checkpoint(path: &str) -> std::io::Result<(TransformerLM, CharTokenizer)> {
    // Load metadata
    let metadata_path = format!("{}.meta.json", path);
    let file = File::open(metadata_path)?;
    let reader = BufReader::new(file);
    let metadata: CheckpointMetadata = serde_json::from_reader(reader)?;

    // Load tokenizer
    let tokenizer_path = format!("{}.tokenizer.json", path);
    let file = File::open(tokenizer_path)?;
    let reader = BufReader::new(file);
    let tokenizer_data: TokenizerData = serde_json::from_reader(reader)?;

    let tokenizer = CharTokenizer {
        char_to_idx: tokenizer_data.char_to_idx.into_iter().collect(),
        idx_to_char: tokenizer_data.idx_to_char.into_iter().collect(),
        vocab_size: tokenizer_data.vocab_size,
    };

    // Create model
    let mut model = TransformerLM::new(
        metadata.vocab_size,
        metadata.d_model,
        metadata.n_layers,
        metadata.n_heads,
        metadata.d_ff,
        metadata.max_seq_len,
        metadata.dropout,
    );

    // Load weights
    let weights_path = format!("{}.weights.bin", path);
    let file = File::open(weights_path)?;
    let mut reader = BufReader::new(file);

    // Read token embeddings
    let token_emb_size = metadata.vocab_size * metadata.d_model;
    let token_emb_flat = read_array(&mut reader, token_emb_size)?;
    for i in 0..metadata.vocab_size {
        for j in 0..metadata.d_model {
            model.token_embedding[[i, j]] = token_emb_flat[i * metadata.d_model + j];
        }
    }

    // Read position embeddings
    let pos_emb_size = metadata.max_seq_len * metadata.d_model;
    let pos_emb_flat = read_array(&mut reader, pos_emb_size)?;
    for i in 0..metadata.max_seq_len {
        for j in 0..metadata.d_model {
            model.position_embedding[[i, j]] = pos_emb_flat[i * metadata.d_model + j];
        }
    }

    println!("✓ Checkpoint loaded from {}", path);
    Ok((model, tokenizer))
}

// Helper struct for tokenizer serialization
#[derive(Serialize, Deserialize)]
struct TokenizerData {
    char_to_idx: Vec<(char, usize)>,
    idx_to_char: Vec<(usize, char)>,
    vocab_size: usize,
}

// Helper functions for binary I/O
fn write_array(writer: &mut BufWriter<File>, data: &[f32]) -> std::io::Result<()> {
    let len = data.len() as u64;
    writer.write_all(&len.to_le_bytes())?;
    for &val in data {
        writer.write_all(&val.to_le_bytes())?;
    }
    Ok(())
}

fn read_array(reader: &mut BufReader<File>, expected_size: usize) -> std::io::Result<Vec<f32>> {
    let mut len_bytes = [0u8; 8];
    reader.read_exact(&mut len_bytes)?;
    let len = u64::from_le_bytes(len_bytes) as usize;

    assert_eq!(len, expected_size, "Array size mismatch");

    let mut data = Vec::with_capacity(len);
    for _ in 0..len {
        let mut val_bytes = [0u8; 4];
        reader.read_exact(&mut val_bytes)?;
        data.push(f32::from_le_bytes(val_bytes));
    }
    Ok(data)
}
