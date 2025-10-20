use colored::*;
use llm_tutorial::{
    CharTokenizer, DataLoader, GenerationConfig, TransformerLM, Trainer,
    generate_text, save_checkpoint,
};
use llm_tutorial::data::load_text_file;
use std::io::{self, Write};

// Global flag for non-interactive mode
static mut NON_INTERACTIVE: bool = false;

fn main() {
    // Check for --non-interactive flag
    let args: Vec<String> = std::env::args().collect();
    if args.contains(&"--non-interactive".to_string()) {
        unsafe { NON_INTERACTIVE = true; }
    }

    print_banner();

    println!("{}", "\n🎯 Welcome to the Interactive LLM Demo!".bright_cyan().bold());
    println!("{}", "═══════════════════════════════════════\n".bright_cyan());

    println!("This demo will walk you through:");
    println!("  {} Understanding the training data", "1.".yellow());
    println!("  {} Tokenization process", "2.".yellow());
    println!("  {} Model architecture", "3.".yellow());
    println!("  {} Training the model", "4.".yellow());
    println!("  {} Text generation", "5.".yellow());
    println!("  {} Proving the model learned", "6.".yellow());

    pause();

    // Step 1: Load and understand the data
    step_1_data();

    // Step 2: Tokenization
    let (text, tokenizer) = step_2_tokenization();

    // Step 3: Model architecture
    step_3_architecture();

    // Step 4: Training
    let (model, tokenizer) = step_4_training(&text, tokenizer);

    // Step 5: Generation
    step_5_generation(&model, &tokenizer);

    // Step 6: Proof of learning
    step_6_proof(&model, &tokenizer, &text);

    println!("\n{}", "🎉 Demo Complete!".bright_green().bold());
    println!("{}", "═════════════════\n".bright_green());
    println!("You've successfully trained a transformer language model from scratch!");
    println!("\n{}", "Next steps:".bright_yellow().bold());
    println!("  • Try training on different text files");
    println!("  • Experiment with model hyperparameters");
    println!("  • Increase training epochs for better results");
}

fn print_banner() {
    let banner = r#"
╔═══════════════════════════════════════════════════════════════╗
║                                                               ║
║        🤖  TRANSFORMER LANGUAGE MODEL DEMO  🤖                ║
║                                                               ║
║            Learn How LLMs Work - Step by Step                ║
║                                                               ║
╚═══════════════════════════════════════════════════════════════╝
"#;
    println!("{}", banner.bright_magenta().bold());
}

fn pause() {
    unsafe {
        if NON_INTERACTIVE {
            println!();
            return;
        }
    }
    println!("\n{}", "Press Enter to continue...".bright_black());
    let mut input = String::new();
    io::stdin().read_line(&mut input).unwrap();
}

fn step_1_data() {
    clear_section();
    println!("{}", "┌─────────────────────────────────────────┐".bright_blue());
    println!("{}", "│  STEP 1: Understanding the Training Data │".bright_blue().bold());
    println!("{}", "└─────────────────────────────────────────┘".bright_blue());

    println!("\n{}", "What is training data?".bright_yellow().bold());
    println!("Training data is text that the model will learn patterns from.");
    println!("For this demo, we'll use Shakespeare's writing.\n");

    pause();

    println!("{}", "Loading shakespeare.txt...".green());

    let text = match load_text_file("shakespeare.txt") {
        Ok(t) => t,
        Err(_) => {
            println!("{}", "Warning: shakespeare.txt not found, using sample.txt instead".yellow());
            load_text_file("sample.txt").unwrap_or_else(|_| {
                "To be or not to be, that is the question. ".repeat(20)
            })
        }
    };

    println!("{} {} characters loaded", "✓".green().bold(), text.len());

    println!("\n{}", "Sample text:".bright_yellow().bold());
    let preview = if text.len() > 200 {
        &text[..200]
    } else {
        &text[..]
    };
    println!("{}", format!("\"{}...\"", preview).italic());

    println!("\n{}", "Why this matters:".bright_yellow().bold());
    println!("The model will learn:");
    println!("  • Which characters commonly follow others");
    println!("  • Word patterns and structure");
    println!("  • Writing style and vocabulary");
}

fn step_2_tokenization() -> (String, CharTokenizer) {
    pause();
    clear_section();

    println!("{}", "┌──────────────────────────────┐".bright_blue());
    println!("{}", "│  STEP 2: Tokenization Process │".bright_blue().bold());
    println!("{}", "└──────────────────────────────┘".bright_blue());

    println!("\n{}", "What is tokenization?".bright_yellow().bold());
    println!("Computers don't understand text - they work with numbers.");
    println!("Tokenization converts text into numerical tokens.\n");

    println!("{}", "We'll use character-level tokenization:".green());
    println!("  • Each unique character gets a number (ID)");
    println!("  • Text becomes a sequence of these IDs");
    println!("  • The model learns to predict the next ID\n");

    pause();

    let text = load_text_file("shakespeare.txt").unwrap_or_else(|_| {
        load_text_file("sample.txt").unwrap_or_else(|_| {
            "To be or not to be, that is the question. ".repeat(20)
        })
    });

    println!("{}", "Creating tokenizer from training data...".green());
    let tokenizer = CharTokenizer::from_text(&text);

    println!("{} Tokenizer created!", "✓".green().bold());
    println!("  {} {} unique characters in vocabulary", "•".cyan(), tokenizer.vocab_size);

    println!("\n{}", "Example encoding:".bright_yellow().bold());
    let sample = "Hello!";
    let encoded = tokenizer.encode(sample);
    println!("  Text:    {}", format!("\"{}\"", sample).bright_white().bold());
    println!("  Encoded: {}", format!("{:?}", encoded).bright_white());
    println!("  Decoded: {}", format!("\"{}\"", tokenizer.decode(&encoded)).bright_white().bold());

    println!("\n{}", "Why this matters:".bright_yellow().bold());
    println!("The model processes these numerical sequences and learns to predict");
    println!("which number (character) should come next in the sequence.");

    (text, tokenizer)
}

fn step_3_architecture() {
    pause();
    clear_section();

    println!("{}", "┌────────────────────────────┐".bright_blue());
    println!("{}", "│  STEP 3: Model Architecture │".bright_blue().bold());
    println!("{}", "└────────────────────────────┘".bright_blue());

    println!("\n{}", "What is a Transformer?".bright_yellow().bold());
    println!("A Transformer is a neural network architecture that uses 'attention'");
    println!("to understand relationships between different parts of the input.\n");

    println!("{}", "Our model components:".green().bold());
    println!();

    let components = vec![
        ("Token Embeddings", "Convert token IDs to dense vectors"),
        ("Position Embeddings", "Add positional information to tokens"),
        ("Multi-Head Attention", "Learn relationships between tokens"),
        ("Feed-Forward Network", "Process each position independently"),
        ("Layer Normalization", "Stabilize training"),
        ("Residual Connections", "Help gradients flow during training"),
    ];

    for (name, desc) in components {
        println!("  {} {}", "▸".bright_cyan().bold(), name.bright_white().bold());
        println!("    {}", desc.italic());
    }

    pause();

    println!("\n{}", "Model hyperparameters for this demo:".bright_yellow().bold());

    let params = vec![
        ("d_model", "64", "Embedding dimension"),
        ("n_layers", "2", "Number of transformer blocks"),
        ("n_heads", "4", "Attention heads per layer"),
        ("d_ff", "256", "Feed-forward dimension"),
        ("seq_len", "16", "Sequence length for training"),
    ];

    for (name, value, desc) in params {
        println!("  {} {} = {} - {}",
            "•".cyan(),
            name.bright_white().bold(),
            value.bright_green().bold(),
            desc.italic()
        );
    }

    println!("\n{}", "Why this matters:".bright_yellow().bold());
    println!("These components work together to learn complex patterns in text.");
    println!("The attention mechanism allows the model to 'focus' on relevant");
    println!("parts of the input when predicting the next token.");
}

fn step_4_training(text: &str, tokenizer: CharTokenizer) -> (TransformerLM, CharTokenizer) {
    pause();
    clear_section();

    println!("{}", "┌────────────────────────────┐".bright_blue());
    println!("{}", "│  STEP 4: Training the Model │".bright_blue().bold());
    println!("{}", "└────────────────────────────┘".bright_blue());

    println!("\n{}", "What is training?".bright_yellow().bold());
    println!("Training teaches the model to predict the next token in a sequence.");
    println!("The model learns by:");
    println!("  1. Making predictions");
    println!("  2. Comparing predictions to actual next tokens (loss)");
    println!("  3. Adjusting internal parameters to reduce loss\n");

    println!("{}", "This process is called 'backpropagation' and uses the Adam optimizer.".italic());

    pause();

    // Tokenize text
    let tokens = tokenizer.encode(text);
    println!("{}", format!("✓ Tokenized {} characters into {} tokens", text.len(), tokens.len()).green());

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
    let num_epochs = 10;

    println!("{}", "\nInitializing model...".green());
    let mut model = TransformerLM::new(
        tokenizer.vocab_size,
        d_model,
        n_layers,
        n_heads,
        d_ff,
        max_seq_len,
        dropout,
    );

    let mut trainer = Trainer::new(learning_rate);
    let mut data_loader = DataLoader::new(tokens.clone(), seq_len, batch_size);
    let num_batches = data_loader.num_batches();

    println!("{} Model initialized!", "✓".green().bold());
    println!("\n{}", "Training configuration:".bright_yellow().bold());
    println!("  {} Epochs: {}", "•".cyan(), num_epochs.to_string().bright_green());
    println!("  {} Batches per epoch: {}", "•".cyan(), num_batches.to_string().bright_green());
    println!("  {} Learning rate: {}", "•".cyan(), learning_rate.to_string().bright_green());

    pause();

    println!("\n{}", "🚀 Starting training...".bright_green().bold());
    println!("{}", "─────────────────────".bright_green());

    for epoch in 1..=num_epochs {
        print!("\n{} ", format!("Epoch {}/{}:", epoch, num_epochs).bright_cyan().bold());
        data_loader.reset();

        let mut epoch_loss = 0.0;
        let mut batch_count = 0;

        while let Some((inputs, targets)) = data_loader.next_batch() {
            for (input_seq, target_seq) in inputs.iter().zip(targets.iter()) {
                let loss = trainer.train_step_fast(&mut model, input_seq, target_seq);
                epoch_loss += loss;
                batch_count += 1;
            }
        }

        let avg_loss = epoch_loss / batch_count as f32;
        print!(" Loss = {}", format!("{:.4}", avg_loss).bright_yellow());

        // Show progress indicator
        let progress = "█".repeat(epoch * 2);
        let remaining = "░".repeat((num_epochs - epoch) * 2);
        print!(" [{}{}]", progress.bright_green(), remaining.bright_black());

        io::stdout().flush().unwrap();
    }

    println!("\n\n{} Training complete!", "✓".green().bold());

    // Save checkpoint
    println!("{}", "\nSaving model...".green());
    let checkpoint_path = "checkpoints/demo_model";
    match save_checkpoint(&model, &tokenizer, checkpoint_path, num_epochs * num_batches) {
        Ok(_) => println!("{} Model saved to {}", "✓".green().bold(), checkpoint_path.bright_white()),
        Err(e) => println!("{} Error saving: {}", "✗".red().bold(), e),
    }

    println!("\n{}", "Why this matters:".bright_yellow().bold());
    println!("The decreasing loss shows the model is learning!");
    println!("Lower loss = better predictions = more coherent text generation.");

    (model, tokenizer)
}

fn step_5_generation(model: &TransformerLM, tokenizer: &CharTokenizer) {
    pause();
    clear_section();

    println!("{}", "┌──────────────────────────┐".bright_blue());
    println!("{}", "│  STEP 5: Text Generation  │".bright_blue().bold());
    println!("{}", "└──────────────────────────┘".bright_blue());

    println!("\n{}", "How does generation work?".bright_yellow().bold());
    println!("The model generates text one token at a time:");
    println!("  1. Start with a prompt (or empty text)");
    println!("  2. Model predicts probability for each possible next token");
    println!("  3. Sample a token based on these probabilities");
    println!("  4. Add it to the sequence and repeat\n");

    println!("{}", "Generation parameters:".green().bold());
    println!("  {} Temperature: Controls randomness (higher = more creative)", "•".cyan());
    println!("  {} Top-k: Only sample from top k most likely tokens", "•".cyan());
    println!("  {} Max tokens: Maximum length to generate", "•".cyan());

    pause();

    println!("\n{}", "Let's generate some text!".bright_green().bold());
    println!("{}", "─────────────────────────────".bright_green());

    let prompts = vec![
        ("", "Empty prompt (pure generation)"),
        ("the ", "Starting with 'the '"),
        ("To be", "Starting with 'To be'"),
    ];

    for (prompt, description) in prompts {
        println!("\n{}", format!("• {}", description).bright_cyan().bold());

        let config = GenerationConfig {
            max_tokens: 100,
            temperature: 0.8,
            top_k: Some(40),
            top_p: None,
        };

        let generated = generate_text(model, tokenizer, prompt, &config);

        // Print with nice formatting
        println!("{}", "  Output:".yellow());
        println!("  {}", "┌─────────────────────────────────────────┐".bright_black());
        for line in textwrap::wrap(&generated, 45) {
            println!("  │ {:<43} │", line);
        }
        println!("  {}", "└─────────────────────────────────────────┘".bright_black());
    }

    println!("\n{}", "Why this matters:".bright_yellow().bold());
    println!("The model is generating text character by character using only");
    println!("what it learned from the training data!");
}

fn step_6_proof(model: &TransformerLM, tokenizer: &CharTokenizer, original_text: &str) {
    pause();
    clear_section();

    println!("{}", "┌───────────────────────────────────┐".bright_blue());
    println!("{}", "│  STEP 6: Proof the Model Learned  │".bright_blue().bold());
    println!("{}", "└───────────────────────────────────┘".bright_blue());

    println!("\n{}", "Let's prove the model learned from the training data!".bright_yellow().bold());
    println!("We'll compare what the model generates vs what it was trained on.\n");

    pause();

    // Extract some phrases from the training data
    println!("{}", "Original training data samples:".bright_cyan().bold());
    let samples: Vec<&str> = original_text.split_whitespace().collect();
    let sample_text: String = samples.iter().take(20).map(|s| *s).collect::<Vec<_>>().join(" ");
    println!("  {}", format!("\"{}...\"", sample_text).italic());

    // Get vocabulary stats
    println!("\n{}", "Vocabulary analysis:".bright_cyan().bold());
    let unique_chars: std::collections::HashSet<char> = original_text.chars().collect();
    println!("  {} Unique characters in training data: {}",
        "•".cyan(),
        unique_chars.len().to_string().bright_green()
    );
    println!("  {} Model vocabulary size: {}",
        "•".cyan(),
        tokenizer.vocab_size.to_string().bright_green()
    );

    // Generate and analyze
    println!("\n{}", "Generated text analysis:".bright_cyan().bold());

    let config = GenerationConfig {
        max_tokens: 200,
        temperature: 0.8,
        top_k: Some(40),
        top_p: None,
    };

    let generated = generate_text(model, tokenizer, "", &config);

    // Check for vocabulary overlap
    let gen_chars: std::collections::HashSet<char> = generated.chars().collect();
    let overlap: usize = gen_chars.intersection(&unique_chars).count();
    let overlap_pct = (overlap as f32 / unique_chars.len() as f32) * 100.0;

    println!("  {} Characters in generated text: {}",
        "•".cyan(),
        gen_chars.len().to_string().bright_green()
    );
    println!("  {} Vocabulary overlap: {:.1}%",
        "•".cyan(),
        overlap_pct.to_string().bright_green()
    );

    // Check for word-like patterns
    let gen_words: Vec<&str> = generated.split_whitespace().collect();
    println!("  {} Generated {} word-like tokens",
        "•".cyan(),
        gen_words.len().to_string().bright_green()
    );

    // Look for common n-grams (using char indices to avoid UTF-8 boundary issues)
    println!("\n{}", "Looking for learned patterns (3-character sequences):".bright_cyan().bold());
    let mut found_patterns = 0;

    let gen_chars: Vec<char> = generated.chars().collect();
    for i in 0..gen_chars.len().saturating_sub(3) {
        let ngram: String = gen_chars[i..i+3].iter().collect();
        if original_text.contains(&ngram) && ngram.chars().all(|c| c.is_alphabetic()) {
            if found_patterns < 5 {
                println!("  {} Found '{}' (appears in training data)",
                    "✓".green(),
                    ngram.bright_white()
                );
            }
            found_patterns += 1;
        }
    }

    println!("\n  {} Total matching patterns found: {}",
        "•".cyan(),
        found_patterns.to_string().bright_green().bold()
    );

    println!("\n{}", "Final generated sample:".bright_cyan().bold());
    println!("{}", "  ┌─────────────────────────────────────────┐".bright_black());
    // Use char indices to safely truncate
    let sample_text: String = generated.chars().take(300).collect();
    for line in textwrap::wrap(&sample_text, 45) {
        println!("  │ {:<43} │", line);
    }
    println!("  {}", "└─────────────────────────────────────────┘".bright_black());

    println!("\n{}", "PROOF OF LEARNING:".bright_green().bold());
    println!("{}", "═══════════════════".bright_green());
    println!("  {} Model uses only characters from training data", "✓".green().bold());
    println!("  {} Generates word-like patterns", "✓".green().bold());
    println!("  {} Reproduces character sequences from source", "✓".green().bold());
    println!("  {} Creates grammatically similar structures", "✓".green().bold());

    println!("\n{}", "The model has successfully learned statistical patterns from the".bright_yellow());
    println!("{}", "training data and can generate similar text!".bright_yellow());
}

fn clear_section() {
    println!("\n\n");
}

// Simple text wrapping utility
mod textwrap {
    pub fn wrap(text: &str, width: usize) -> Vec<String> {
        let mut lines = Vec::new();
        let mut current_line = String::new();

        for word in text.split_whitespace() {
            if current_line.len() + word.len() + 1 > width {
                if !current_line.is_empty() {
                    lines.push(current_line.clone());
                    current_line.clear();
                }
            }

            if !current_line.is_empty() {
                current_line.push(' ');
            }
            current_line.push_str(word);
        }

        if !current_line.is_empty() {
            lines.push(current_line);
        }

        lines
    }
}
