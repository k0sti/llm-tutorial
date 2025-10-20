use std::fs;
use std::io;

/// Load text from a file
pub fn load_text_file(path: &str) -> io::Result<String> {
    fs::read_to_string(path)
}

/// Create training batches from token indices
pub struct DataLoader {
    pub tokens: Vec<usize>,
    pub seq_len: usize,
    pub batch_size: usize,
    current_pos: usize,
}

impl DataLoader {
    pub fn new(tokens: Vec<usize>, seq_len: usize, batch_size: usize) -> Self {
        Self {
            tokens,
            seq_len,
            batch_size,
            current_pos: 0,
        }
    }

    /// Get next batch of sequences
    /// Returns (inputs, targets) where targets are inputs shifted by 1
    pub fn next_batch(&mut self) -> Option<(Vec<Vec<usize>>, Vec<Vec<usize>>)> {
        if self.current_pos + self.seq_len + 1 >= self.tokens.len() {
            return None;
        }

        let mut inputs = Vec::new();
        let mut targets = Vec::new();

        for _ in 0..self.batch_size {
            if self.current_pos + self.seq_len + 1 >= self.tokens.len() {
                break;
            }

            let input_seq = self.tokens[self.current_pos..self.current_pos + self.seq_len].to_vec();
            let target_seq = self.tokens[self.current_pos + 1..self.current_pos + self.seq_len + 1].to_vec();

            inputs.push(input_seq);
            targets.push(target_seq);

            self.current_pos += self.seq_len;
        }

        if inputs.is_empty() {
            None
        } else {
            Some((inputs, targets))
        }
    }

    /// Reset to beginning of data
    pub fn reset(&mut self) {
        self.current_pos = 0;
    }

    /// Get total number of batches
    pub fn num_batches(&self) -> usize {
        (self.tokens.len() - self.seq_len - 1) / (self.seq_len * self.batch_size)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dataloader() {
        let tokens: Vec<usize> = (0..100).collect();
        let mut loader = DataLoader::new(tokens, 10, 2);

        let batch = loader.next_batch();
        assert!(batch.is_some());

        let (inputs, targets) = batch.unwrap();
        assert_eq!(inputs.len(), 2);
        assert_eq!(targets.len(), 2);
        assert_eq!(inputs[0].len(), 10);
        assert_eq!(targets[0].len(), 10);
    }
}
