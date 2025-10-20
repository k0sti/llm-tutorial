use llm_tutorial::{TransformerLM, CharTokenizer};

fn main() {
    let args: Vec<String> = std::env::args().collect();

    if args.len() < 2 {
        print_usage();
        return;
    }

    match args[1].as_str() {
        "train" => {
            println!("Training mode - to be implemented in Phase 2");
            println!("This will include:");
            println!("  - Loading training data");
            println!("  - Forward/backward passes");
            println!("  - Gradient descent optimization");
            println!("  - Model checkpoint saving");
        }
        "generate" => {
            println!("Inference mode - to be implemented in Phase 2");
            println!("This will include:");
            println!("  - Loading trained model");
            println!("  - Text generation with sampling");
            println!("  - Temperature control");
        }
        "demo" => {
            demo_model();
        }
        _ => {
            print_usage();
        }
    }
}

fn print_usage() {
    println!("LLM Tutorial - Simple Transformer Language Model");
    println!();
    println!("Usage:");
    println!("  cargo run -- train <data_file>      Train the model");
    println!("  cargo run -- generate <prompt>      Generate text");
    println!("  cargo run -- demo                   Demo model structure");
    println!();
    println!("Phase 1 Complete:");
    println!("  ✓ Neural network layers (Linear, LayerNorm, GELU, Dropout)");
    println!("  ✓ Multi-head self-attention");
    println!("  ✓ Transformer blocks with residual connections");
    println!("  ✓ Complete TransformerLM architecture");
    println!("  ✓ Character-level tokenizer");
    println!("  ✓ Data loading utilities");
    println!();
    println!("Phase 2 (To be implemented):");
    println!("  - Training loop with backpropagation");
    println!("  - Optimizer (Adam)");
    println!("  - Text generation with sampling");
    println!("  - Model save/load");
}

fn demo_model() {
    println!("=== LLM Demo ===\n");

    // Create a small model
    let vocab_size = 50;
    let d_model = 64;
    let n_layers = 2;
    let n_heads = 4;
    let d_ff = 256;
    let max_seq_len = 128;
    let dropout = 0.1;

    println!("Creating model with parameters:");
    println!("  Vocabulary size: {}", vocab_size);
    println!("  Model dimension: {}", d_model);
    println!("  Number of layers: {}", n_layers);
    println!("  Number of heads: {}", n_heads);
    println!("  Feedforward dimension: {}", d_ff);
    println!("  Max sequence length: {}", max_seq_len);
    println!("  Dropout: {}", dropout);

    let model = TransformerLM::new(
        vocab_size,
        d_model,
        n_layers,
        n_heads,
        d_ff,
        max_seq_len,
        dropout,
    );

    println!("\n✓ Model created successfully!");

    // Demo tokenizer
    println!("\n=== Tokenizer Demo ===\n");
    let sample_text = "hello world! this is a test.";
    println!("Sample text: \"{}\"", sample_text);

    let tokenizer = CharTokenizer::from_text(sample_text);
    println!("Vocabulary size: {}", tokenizer.vocab_size);

    let encoded = tokenizer.encode(sample_text);
    println!("Encoded: {:?}", encoded);

    let decoded = tokenizer.decode(&encoded);
    println!("Decoded: \"{}\"", decoded);

    // Demo forward pass
    println!("\n=== Forward Pass Demo ===\n");
    let input_ids = vec![1, 2, 3, 4, 5];
    println!("Input token IDs: {:?}", input_ids);

    let output = model.forward(&input_ids, false);
    println!("Output shape: ({}, {})", output.shape()[0], output.shape()[1]);
    println!("(sequence_length, vocab_size)");

    println!("\n✓ Forward pass successful!");
    println!("\nPhase 1 implementation complete!");
    println!("Ready for Phase 2: Training and Inference");
}
