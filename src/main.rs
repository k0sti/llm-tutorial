use llm_tutorial::{TransformerLM, CharTokenizer, Trainer, generate_text, GenerationConfig, save_checkpoint, load_checkpoint};
use llm_tutorial::data::{load_text_file, DataLoader};

fn main() {
    let args: Vec<String> = std::env::args().collect();

    if args.len() < 2 {
        print_usage();
        return;
    }

    match args[1].as_str() {
        "train" => {
            if args.len() < 3 {
                eprintln!("Error: Please provide a data file");
                eprintln!("Usage: cargo run -- train <data_file>");
                return;
            }
            train_model(&args[2]);
        }
        "generate" => {
            let prompt = if args.len() >= 3 {
                args[2..].join(" ")
            } else {
                String::from("")
            };
            generate_from_model(&prompt);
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
    println!("Phase 2 Complete:");
    println!("  ✓ Training loop with backpropagation");
    println!("  ✓ Adam optimizer");
    println!("  ✓ Text generation with sampling (temperature, top-k, top-p)");
    println!("  ✓ Model save/load");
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

fn train_model(data_file: &str) {
    println!("=== Training Mode ===\n");

    // Load training data
    println!("Loading training data from {}...", data_file);
    let text = match load_text_file(data_file) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("Error loading file: {}", e);
            return;
        }
    };

    println!("Loaded {} characters", text.len());

    // Create tokenizer
    println!("Creating tokenizer...");
    let tokenizer = CharTokenizer::from_text(&text);
    println!("Vocabulary size: {}", tokenizer.vocab_size);

    // Tokenize text
    let tokens = tokenizer.encode(&text);
    println!("Tokenized to {} tokens", tokens.len());

    // Model hyperparameters
    let d_model = 64;
    let n_layers = 2;
    let n_heads = 4;
    let d_ff = 256;
    let max_seq_len = 32;
    let dropout = 0.1;

    // Training hyperparameters
    let seq_len = 16;
    let batch_size = 4;
    let learning_rate = 0.001;
    let num_epochs = 5;

    println!("\nModel Configuration:");
    println!("  Model dimension: {}", d_model);
    println!("  Layers: {}", n_layers);
    println!("  Heads: {}", n_heads);
    println!("  Sequence length: {}", seq_len);
    println!("  Batch size: {}", batch_size);
    println!("  Learning rate: {}", learning_rate);
    println!("  Epochs: {}", num_epochs);

    // Create model
    println!("\nInitializing model...");
    let mut model = TransformerLM::new(
        tokenizer.vocab_size,
        d_model,
        n_layers,
        n_heads,
        d_ff,
        max_seq_len,
        dropout,
    );

    // Create trainer
    let mut trainer = Trainer::new(learning_rate);

    // Create data loader
    let mut data_loader = DataLoader::new(tokens.clone(), seq_len, batch_size);
    let num_batches = data_loader.num_batches();

    println!("\n=== Starting Training ===\n");

    for epoch in 1..=num_epochs {
        println!("Epoch {}/{}", epoch, num_epochs);
        data_loader.reset();

        let mut epoch_loss = 0.0;
        let mut batch_count = 0;

        while let Some((inputs, targets)) = data_loader.next_batch() {
            for (input_seq, target_seq) in inputs.iter().zip(targets.iter()) {
                let loss = trainer.train_step_fast(&mut model, input_seq, target_seq);
                epoch_loss += loss;
                batch_count += 1;

                if batch_count % 10 == 0 {
                    print!(".");
                    std::io::Write::flush(&mut std::io::stdout()).unwrap();
                }
            }
        }

        let avg_loss = epoch_loss / batch_count as f32;
        println!("\n  Average loss: {:.4}", avg_loss);

        // Generate sample text after each epoch
        println!("  Sample generation:");
        let config = GenerationConfig {
            max_tokens: 50,
            temperature: 0.8,
            top_k: None,
            top_p: None,
        };
        let sample = generate_text(&model, &tokenizer, "the ", &config);
        println!("  \"{}\"", sample);
        println!();
    }

    // Save checkpoint
    println!("Saving model checkpoint...");
    let checkpoint_path = "checkpoints/model";
    match save_checkpoint(&model, &tokenizer, checkpoint_path, num_epochs * num_batches) {
        Ok(_) => println!("✓ Training complete! Model saved to {}", checkpoint_path),
        Err(e) => eprintln!("Error saving checkpoint: {}", e),
    }
}

fn generate_from_model(prompt: &str) {
    println!("=== Generation Mode ===\n");

    // Load checkpoint
    println!("Loading model checkpoint...");
    let checkpoint_path = "checkpoints/model";
    let (model, tokenizer) = match load_checkpoint(checkpoint_path) {
        Ok((m, t)) => (m, t),
        Err(e) => {
            eprintln!("Error loading checkpoint: {}", e);
            eprintln!("Make sure to train a model first with: cargo run -- train <data_file>");
            return;
        }
    };

    // Generation config
    let config = GenerationConfig {
        max_tokens: 200,
        temperature: 0.8,
        top_k: Some(40),
        top_p: None,
    };

    println!("Generating text with prompt: \"{}\"", prompt);
    println!("Configuration:");
    println!("  Max tokens: {}", config.max_tokens);
    println!("  Temperature: {}", config.temperature);
    println!("  Top-k: {:?}", config.top_k);
    println!("\n--- Generated Text ---\n");

    let generated = generate_text(&model, &tokenizer, prompt, &config);
    println!("{}", generated);

    println!("\n--- End ---");
}
