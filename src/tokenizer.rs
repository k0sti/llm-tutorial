use std::collections::HashMap;

/// Character-level tokenizer
#[derive(Clone)]
pub struct CharTokenizer {
    pub char_to_idx: HashMap<char, usize>,
    pub idx_to_char: HashMap<usize, char>,
    pub vocab_size: usize,
}

impl CharTokenizer {
    /// Create a tokenizer from text corpus
    pub fn from_text(text: &str) -> Self {
        let mut chars: Vec<char> = text.chars().collect();
        chars.sort();
        chars.dedup();

        let mut char_to_idx = HashMap::new();
        let mut idx_to_char = HashMap::new();

        for (idx, ch) in chars.iter().enumerate() {
            char_to_idx.insert(*ch, idx);
            idx_to_char.insert(idx, *ch);
        }

        let vocab_size = chars.len();

        Self {
            char_to_idx,
            idx_to_char,
            vocab_size,
        }
    }

    /// Encode text to token indices
    pub fn encode(&self, text: &str) -> Vec<usize> {
        text.chars()
            .filter_map(|ch| self.char_to_idx.get(&ch).copied())
            .collect()
    }

    /// Decode token indices to text
    pub fn decode(&self, indices: &[usize]) -> String {
        indices
            .iter()
            .filter_map(|&idx| self.idx_to_char.get(&idx))
            .collect()
    }

    /// Get character at index
    pub fn get_char(&self, idx: usize) -> Option<char> {
        self.idx_to_char.get(&idx).copied()
    }

    /// Get index of character
    pub fn get_idx(&self, ch: char) -> Option<usize> {
        self.char_to_idx.get(&ch).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tokenizer() {
        let text = "hello world";
        let tokenizer = CharTokenizer::from_text(text);

        let encoded = tokenizer.encode("hello");
        let decoded = tokenizer.decode(&encoded);

        assert_eq!(decoded, "hello");
    }
}
