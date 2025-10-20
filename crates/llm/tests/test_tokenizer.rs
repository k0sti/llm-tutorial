/// Comprehensive tests for the character-level tokenizer
///
/// Tests cover:
/// - Tokenizer creation
/// - Encoding and decoding
/// - Vocabulary construction
/// - Edge cases

mod common;

use llm_tutorial::CharTokenizer;

#[test]
fn test_tokenizer_creation() {
    let text = "hello world";
    let tokenizer = CharTokenizer::from_text(text);

    // Should create vocabulary from unique characters
    assert!(tokenizer.vocab_size > 0);
    assert!(tokenizer.vocab_size <= text.len()); // At most as many as characters
}

#[test]
fn test_encode_decode_round_trip() {
    let text = "hello world";
    let tokenizer = CharTokenizer::from_text(text);

    let encoded = tokenizer.encode(text);
    let decoded = tokenizer.decode(&encoded);

    assert_eq!(text, decoded);
}

#[test]
fn test_encode_length() {
    let text = "hello";
    let tokenizer = CharTokenizer::from_text(text);

    let encoded = tokenizer.encode(text);
    assert_eq!(encoded.len(), text.len());
}

#[test]
fn test_vocabulary_size() {
    let text = "aabbcc";
    let tokenizer = CharTokenizer::from_text(text);

    // Only 3 unique characters
    assert_eq!(tokenizer.vocab_size, 3);
}

#[test]
fn test_empty_string() {
    let text = "abc";
    let tokenizer = CharTokenizer::from_text(text);

    let encoded = tokenizer.encode("");
    assert_eq!(encoded.len(), 0);

    let decoded = tokenizer.decode(&[]);
    assert_eq!(decoded, "");
}

#[test]
fn test_special_characters() {
    let text = "hello, world!\n\t";
    let tokenizer = CharTokenizer::from_text(text);

    let encoded = tokenizer.encode(text);
    let decoded = tokenizer.decode(&encoded);

    assert_eq!(text, decoded);
}

#[test]
fn test_get_char() {
    let text = "abc";
    let tokenizer = CharTokenizer::from_text(text);

    // Get character at each index
    for idx in 0..tokenizer.vocab_size {
        assert!(tokenizer.get_char(idx).is_some());
    }

    // Out of bounds should return None
    assert!(tokenizer.get_char(tokenizer.vocab_size + 10).is_none());
}

#[test]
fn test_get_idx() {
    let text = "abc";
    let tokenizer = CharTokenizer::from_text(text);

    assert!(tokenizer.get_idx('a').is_some());
    assert!(tokenizer.get_idx('b').is_some());
    assert!(tokenizer.get_idx('c').is_some());

    // Character not in vocabulary
    assert!(tokenizer.get_idx('z').is_none());
}

#[test]
fn test_encode_unknown_chars() {
    let text = "abc";
    let tokenizer = CharTokenizer::from_text(text);

    // Try to encode text with unknown characters
    let encoded = tokenizer.encode("abcxyz");

    // Should only encode known characters
    assert_eq!(encoded.len(), 3); // Only 'a', 'b', 'c' are known
}

#[test]
fn test_unicode_characters() {
    let text = "hello 世界 🌍";
    let tokenizer = CharTokenizer::from_text(text);

    let encoded = tokenizer.encode(text);
    let decoded = tokenizer.decode(&encoded);

    assert_eq!(text, decoded);
}

#[test]
fn test_repeated_characters() {
    let text = "aaaa";
    let tokenizer = CharTokenizer::from_text(text);

    assert_eq!(tokenizer.vocab_size, 1);

    let encoded = tokenizer.encode(text);
    assert_eq!(encoded.len(), 4);

    // All should be the same token
    assert!(encoded.iter().all(|&x| x == encoded[0]));
}

#[test]
fn test_large_vocabulary() {
    let text = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    let tokenizer = CharTokenizer::from_text(text);

    // Should have all unique characters
    assert_eq!(tokenizer.vocab_size, text.len());
}

#[test]
fn test_decode_preserves_order() {
    let text = "hello";
    let tokenizer = CharTokenizer::from_text(text);

    let encoded = tokenizer.encode(text);

    // Manually decode each token and check order
    let mut decoded = String::new();
    for &idx in &encoded {
        if let Some(ch) = tokenizer.get_char(idx) {
            decoded.push(ch);
        }
    }

    assert_eq!(text, decoded);
}
