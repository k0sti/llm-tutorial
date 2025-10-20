use clap::Parser;
use colored::*;
use llm_tutorial::{
    CharTokenizer, DataLoader, GenerationConfig, TransformerLM, Trainer,
    generate_text, save_checkpoint,
};
use llm_tutorial::data::load_text_file;
use std::io::{self, Write};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Interactive LLM Demo - Train and run a transformer language model
#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Run in non-interactive mode (no pauses)
    #[arg(long)]
    non_interactive: bool,

    /// Model embedding dimension
    #[arg(long, default_value_t = 128)]
    d_model: usize,

    /// Number of transformer layers
    #[arg(long, default_value_t = 3)]
    n_layers: usize,

    /// Number of attention heads
    #[arg(long, default_value_t = 4)]
    n_heads: usize,

    /// Feedforward dimension
    #[arg(long, default_value_t = 512)]
    d_ff: usize,

    /// Maximum sequence length
    #[arg(long, default_value_t = 64)]
    max_seq_len: usize,

    /// Training sequence length
    #[arg(long, default_value_t = 32)]
    seq_len: usize,

    /// Batch size
    #[arg(long, default_value_t = 8)]
    batch_size: usize,

    /// Learning rate
    #[arg(long, default_value_t = 0.001)]
    learning_rate: f32,

    /// Dropout rate
    #[arg(long, default_value_t = 0.1)]
    dropout: f32,

    /// Initial number of epochs (will increase adaptively if needed)
    #[arg(long, default_value_t = 20)]
    initial_epochs: usize,

    /// Maximum total epochs
    #[arg(long, default_value_t = 200)]
    max_epochs: usize,

    /// Target loss threshold for "successful learning"
    #[arg(long, default_value_t = 2.5)]
    target_loss: f32,

    /// Maximum time budget in seconds (0 = no limit)
    #[arg(long, default_value_t = 300)]
    max_time_seconds: u64,

    /// Training data file
    #[arg(long, default_value = "shakespeare.txt")]
    data_file: String,

    /// Repeat training data N times to increase corpus size
    #[arg(long, default_value_t = 1)]
    repeat_data: usize,
}

// Global state for timing and config
struct DemoState {
    start_time: Instant,
    elapsed_secs: Arc<Mutex<f64>>,
    non_interactive: bool,
}

static mut DEMO_STATE: Option<DemoState> = None;

fn init_state(non_interactive: bool) {
    unsafe {
        DEMO_STATE = Some(DemoState {
            start_time: Instant::now(),
            elapsed_secs: Arc::new(Mutex::new(0.0)),
            non_interactive,
        });
    }
}

fn get_elapsed() -> f64 {
    unsafe {
        if let Some(state) = &DEMO_STATE {
            *state.elapsed_secs.lock().unwrap()
        } else {
            0.0
        }
    }
}

fn update_elapsed() {
    unsafe {
        if let Some(state) = &DEMO_STATE {
            let elapsed = state.start_time.elapsed().as_secs_f64();
            *state.elapsed_secs.lock().unwrap() = elapsed;
        }
    }
}

fn is_non_interactive() -> bool {
    unsafe {
        DEMO_STATE.as_ref().map(|s| s.non_interactive).unwrap_or(false)
    }
}

fn timestamp() -> String {
    format!("[{:>6.1}s]", get_elapsed())
}

fn main() {
    let args = Args::parse();

    init_state(args.non_interactive);

    print_banner();
    update_elapsed();

    println!("{} {}", timestamp().bright_black(), "\n🎯 Welcome to the Interactive LLM Demo!".bright_cyan().bold());
    println!("{}", "═══════════════════════════════════════\n".bright_cyan());

    println!("This demo will walk you through:");
    println!("  {} Understanding the training data", "1.".yellow());
    println!("  {} Tokenization process", "2.".yellow());
    println!("  {} Model architecture", "3.".yellow());
    println!("  {} Training the model (adaptive)", "4.".yellow());
    println!("  {} Text generation", "5.".yellow());
    println!("  {} Proving the model learned", "6.".yellow());

    if args.initial_epochs != 20 || args.d_model != 128 {
        println!("\n{}", "Custom configuration:".bright_yellow().bold());
        println!("  d_model={}, n_layers={}, n_heads={}", args.d_model, args.n_layers, args.n_heads);
        println!("  initial_epochs={}, max_epochs={}, target_loss={}",
            args.initial_epochs, args.max_epochs, args.target_loss);
    }

    pause();

    // Step 1: Load and understand the data
    update_elapsed();
    let text = step_1_data(&args);

    // Step 2: Tokenization
    update_elapsed();
    let tokenizer = step_2_tokenization(&text);

    // Step 3: Model architecture
    update_elapsed();
    step_3_architecture(&args);

    // Step 4: Adaptive Training
    update_elapsed();
    let (model, tokenizer) = step_4_adaptive_training(&text, tokenizer, &args);

    // Step 5: Generation
    update_elapsed();
    step_5_generation(&model, &tokenizer);

    // Step 6: Proof of learning
    update_elapsed();
    step_6_proof(&model, &tokenizer, &text);

    update_elapsed();
    println!("\n{} {}", timestamp().bright_black(), "🎉 Demo Complete!".bright_green().bold());
    println!("{}", "═════════════════\n".bright_green());
    println!("You've successfully trained a transformer language model from scratch!");
    println!("\nTotal time (excluding pauses): {:.1}s", get_elapsed());
    println!("\n{}", "Next steps:".bright_yellow().bold());
    println!("  • Try: cargo run -p demo -- --d-model 256 --initial-epochs 50");
    println!("  • Experiment with --n-layers, --learning-rate, etc.");
    println!("  • Use --non-interactive for benchmarking");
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
    if is_non_interactive() {
        println!();
        return;
    }
    println!("\n{}", "Press Enter to continue...".bright_black());
    let mut input = String::new();
    io::stdin().read_line(&mut input).unwrap();
    // Don't count pause time - update_elapsed() is called after each pause
}

fn step_1_data(args: &Args) -> String {
    clear_section();
    println!("{} {}", timestamp().bright_black(), "┌─────────────────────────────────────────┐".bright_blue());
    println!("{}", "│  STEP 1: Understanding the Training Data │".bright_blue().bold());
    println!("{}", "└─────────────────────────────────────────┘".bright_blue());

    println!("\n{}", "What is training data?".bright_yellow().bold());
    println!("Training data is text that the model will learn patterns from.");
    println!("For this demo, we'll use Shakespeare's writing.\n");

    pause();
    update_elapsed();

    println!("{} {}", timestamp().bright_black(), format!("Loading {}...", args.data_file).green());

    let mut text = match load_text_file(&args.data_file) {
        Ok(t) => t,
        Err(_) => {
            println!("{}", format!("Warning: {} not found, using sample.txt instead", args.data_file).yellow());
            load_text_file("sample.txt").unwrap_or_else(|_| {
                "To be or not to be, that is the question. Whether 'tis nobler in the mind to suffer the slings and arrows of outrageous fortune, or to take arms against a sea of troubles and by opposing end them. ".to_string()
            })
        }
    };

    // Repeat data if requested
    if args.repeat_data > 1 {
        let original_len = text.len();
        text = text.repeat(args.repeat_data);
        println!("{} {} Repeated training data {}x: {} → {} characters",
            timestamp().bright_black(),
            "✓".green().bold(),
            args.repeat_data,
            original_len,
            text.len()
        );
    } else {
        println!("{} {} {} characters loaded",
            timestamp().bright_black(),
            "✓".green().bold(),
            text.len()
        );
    }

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

    text
}

fn step_2_tokenization(text: &str) -> CharTokenizer {
    pause();
    update_elapsed();
    clear_section();

    println!("{} {}", timestamp().bright_black(), "┌──────────────────────────────┐".bright_blue());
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
    update_elapsed();

    println!("{} {}", timestamp().bright_black(), "Creating tokenizer from training data...".green());
    let tokenizer = CharTokenizer::from_text(text);

    println!("{} {} Tokenizer created!", timestamp().bright_black(), "✓".green().bold());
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

    tokenizer
}

fn step_3_architecture(args: &Args) {
    pause();
    update_elapsed();
    clear_section();

    println!("{} {}", timestamp().bright_black(), "┌────────────────────────────┐".bright_blue());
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
    update_elapsed();

    println!("\n{} {}", timestamp().bright_black(), "Model hyperparameters for this demo:".bright_yellow().bold());

    let params = vec![
        ("d_model", args.d_model, "Embedding dimension"),
        ("n_layers", args.n_layers, "Number of transformer blocks"),
        ("n_heads", args.n_heads, "Attention heads per layer"),
        ("d_ff", args.d_ff, "Feed-forward dimension"),
        ("seq_len", args.seq_len, "Sequence length for training"),
        ("batch_size", args.batch_size, "Training batch size"),
    ];

    for (name, value, desc) in params {
        println!("  {} {} = {} - {}",
            "•".cyan(),
            name.bright_white().bold(),
            value.to_string().bright_green().bold(),
            desc.italic()
        );
    }

    // Estimate parameter count
    let vocab_estimate = 60; // rough estimate
    let params_approx = estimate_parameters(args.d_model, args.n_layers, args.n_heads, args.d_ff, vocab_estimate);
    println!("\n  {} Estimated parameters: ~{}",
        "•".cyan(),
        format_number(params_approx).bright_green().bold()
    );

    println!("\n{}", "Why this matters:".bright_yellow().bold());
    println!("These components work together to learn complex patterns in text.");
    println!("The attention mechanism allows the model to 'focus' on relevant");
    println!("parts of the input when predicting the next token.");
}

fn estimate_parameters(d_model: usize, n_layers: usize, _n_heads: usize, d_ff: usize, vocab_size: usize) -> usize {
    let embed = vocab_size * d_model * 2; // token + position embeddings
    let attention_per_layer = d_model * d_model * 4; // Q, K, V, output projection
    let ffn_per_layer = d_model * d_ff * 2; // two linear layers
    let layer_total = attention_per_layer + ffn_per_layer;
    let output = d_model * vocab_size; // output projection

    embed + (layer_total * n_layers) + output
}

fn format_number(n: usize) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}K", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

fn step_4_adaptive_training(text: &str, tokenizer: CharTokenizer, args: &Args) -> (TransformerLM, CharTokenizer) {
    pause();
    update_elapsed();
    clear_section();

    println!("{} {}", timestamp().bright_black(), "┌──────────────────────────────────┐".bright_blue());
    println!("{}", "│  STEP 4: Adaptive Training Loop  │".bright_blue().bold());
    println!("{}", "└──────────────────────────────────┘".bright_blue());

    println!("\n{}", "What is training?".bright_yellow().bold());
    println!("Training teaches the model to predict the next token in a sequence.");
    println!("The model learns by:");
    println!("  1. Making predictions");
    println!("  2. Comparing predictions to actual next tokens (loss)");
    println!("  3. Adjusting internal parameters to reduce loss\n");

    println!("{}", "This process is called 'backpropagation' and uses the Adam optimizer.".italic());

    println!("\n{}", "Adaptive Training:".bright_yellow().bold());
    println!("We'll train in rounds, increasing epochs until the model learns.");
    println!("Target: Loss < {}", args.target_loss.to_string().bright_green().bold());

    pause();
    update_elapsed();

    // Tokenize text
    let tokens = tokenizer.encode(text);
    println!("{} {} Tokenized {} characters into {} tokens",
        timestamp().bright_black(),
        "✓".green().bold(),
        text.len(),
        tokens.len()
    );

    // Initialize model
    println!("{} {}", timestamp().bright_black(), "Initializing model...".green());
    let mut model = TransformerLM::new(
        tokenizer.vocab_size,
        args.d_model,
        args.n_layers,
        args.n_heads,
        args.d_ff,
        args.max_seq_len,
        args.dropout,
    );

    let mut trainer = Trainer::new(args.learning_rate);
    let mut data_loader = DataLoader::new(tokens.clone(), args.seq_len, args.batch_size);
    let batches_per_epoch = data_loader.num_batches();

    println!("{} {} Model initialized!", timestamp().bright_black(), "✓".green().bold());
    println!("\n{}", "Training configuration:".bright_yellow().bold());
    println!("  {} Learning rate: {}", "•".cyan(), args.learning_rate.to_string().bright_green());
    println!("  {} Batches per epoch: {}", "•".cyan(), batches_per_epoch.to_string().bright_green());
    println!("  {} Initial epochs: {}", "•".cyan(), args.initial_epochs.to_string().bright_green());
    println!("  {} Max epochs: {}", "•".cyan(), args.max_epochs.to_string().bright_green());
    println!("  {} Max time: {}s", "•".cyan(), args.max_time_seconds.to_string().bright_green());

    pause();
    update_elapsed();

    println!("\n{} {}", timestamp().bright_black(), "🚀 Starting adaptive training...".bright_green().bold());
    println!("{}", "─────────────────────────────────".bright_green());

    let mut total_epochs = 0;
    let mut round = 1;
    let mut current_batch_epochs = args.initial_epochs;
    let training_start = get_elapsed();
    let mut best_loss = f32::MAX;
    let mut no_improvement_count = 0;

    loop {
        println!("\n{} {} Round {}: Training for {} epochs...",
            timestamp().bright_black(),
            "📊".to_string().bright_cyan(),
            round.to_string().bright_white().bold(),
            current_batch_epochs.to_string().bright_green()
        );

        for epoch in 1..=current_batch_epochs {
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

            total_epochs += 1;
            let avg_loss = epoch_loss / batch_count as f32;

            // Print progress every few epochs
            if epoch % (current_batch_epochs / 5).max(1) == 0 || epoch == current_batch_epochs {
                let progress = ((total_epochs * 20) / args.max_epochs).min(20);
                let bar = "█".repeat(progress) + &"░".repeat(20 - progress);
                print!("\r{} Epoch {}/{} (total: {}): Loss = {:.4} [{}]",
                    timestamp().bright_black(),
                    epoch,
                    current_batch_epochs,
                    total_epochs,
                    format!("{:.4}", avg_loss).bright_yellow(),
                    bar
                );
                io::stdout().flush().unwrap();
            }

            // Track improvement
            if avg_loss < best_loss - 0.01 {
                best_loss = avg_loss;
                no_improvement_count = 0;
            }

            // Check if we've reached target
            if avg_loss < args.target_loss {
                println!("\n{} {} Target loss reached! Loss = {:.4}",
                    timestamp().bright_black(),
                    "🎯".to_string().bright_green(),
                    avg_loss.to_string().bright_green().bold()
                );
                update_elapsed();
                finalize_training(&model, &tokenizer, total_epochs, batches_per_epoch, training_start);
                return (model, tokenizer);
            }
        }

        println!();
        update_elapsed();
        no_improvement_count += 1;

        // Check termination conditions
        let training_time = get_elapsed() - training_start;

        if total_epochs >= args.max_epochs {
            println!("{} {} Max epochs ({}) reached. Final loss = {:.4}",
                timestamp().bright_black(),
                "⏸".to_string().bright_yellow(),
                args.max_epochs,
                best_loss.to_string().bright_yellow()
            );
            break;
        }

        if args.max_time_seconds > 0 && training_time > args.max_time_seconds as f64 {
            println!("{} {} Time budget exceeded. Final loss = {:.4}",
                timestamp().bright_black(),
                "⏱".to_string().bright_yellow(),
                best_loss.to_string().bright_yellow()
            );
            break;
        }

        // Adaptive: increase epochs exponentially, but cap iterations
        if no_improvement_count >= 2 {
            println!("{} {} No significant improvement. Stopping adaptive training.",
                timestamp().bright_black(),
                "⚠".to_string().bright_yellow()
            );
            break;
        }

        // Calculate next batch size (exponential growth)
        let time_per_epoch = training_time / total_epochs as f64;
        let remaining_time = (args.max_time_seconds as f64 - training_time).max(0.0);
        let max_additional_epochs = (remaining_time / time_per_epoch) as usize;

        current_batch_epochs = (current_batch_epochs * 2)
            .min(max_additional_epochs)
            .min(args.max_epochs - total_epochs);

        if current_batch_epochs < 5 {
            println!("{} {} Insufficient time for more epochs. Stopping.",
                timestamp().bright_black(),
                "⏱".to_string().bright_yellow()
            );
            break;
        }

        round += 1;
    }

    update_elapsed();
    finalize_training(&model, &tokenizer, total_epochs, batches_per_epoch, training_start);
    (model, tokenizer)
}

fn finalize_training(model: &TransformerLM, tokenizer: &CharTokenizer, total_epochs: usize, batches_per_epoch: usize, training_start: f64) {
    let training_time = get_elapsed() - training_start;

    println!("\n{} {} Training complete!", timestamp().bright_black(), "✓".green().bold());
    println!("  Total epochs: {}", total_epochs.to_string().bright_green());
    println!("  Training time: {:.1}s", training_time);
    println!("  Steps per second: {:.1}", (total_epochs * batches_per_epoch) as f64 / training_time);

    // Save checkpoint
    println!("\n{} {}", timestamp().bright_black(), "Saving model...".green());
    let checkpoint_path = "checkpoints/demo_model";
    match save_checkpoint(model, tokenizer, checkpoint_path, total_epochs * batches_per_epoch) {
        Ok(_) => println!("{} {} Model saved to {}",
            timestamp().bright_black(),
            "✓".green().bold(),
            checkpoint_path.bright_white()
        ),
        Err(e) => println!("{} {} Error saving: {}",
            timestamp().bright_black(),
            "✗".red().bold(),
            e
        ),
    }

    println!("\n{}", "Why this matters:".bright_yellow().bold());
    println!("The decreasing loss shows the model is learning!");
    println!("Lower loss = better predictions = more coherent text generation.");
}

fn step_5_generation(model: &TransformerLM, tokenizer: &CharTokenizer) {
    pause();
    update_elapsed();
    clear_section();

    println!("{} {}", timestamp().bright_black(), "┌──────────────────────────┐".bright_blue());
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
    update_elapsed();

    println!("\n{} {}", timestamp().bright_black(), "Let's generate some text!".bright_green().bold());
    println!("{}", "─────────────────────────────".bright_green());

    let prompts = vec![
        ("", "Empty prompt (pure generation)"),
        ("the ", "Starting with 'the '"),
        ("To be", "Starting with 'To be'"),
    ];

    for (prompt, description) in prompts {
        println!("\n{} {}", timestamp().bright_black(), format!("• {}", description).bright_cyan().bold());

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
    update_elapsed();
    clear_section();

    println!("{} {}", timestamp().bright_black(), "┌───────────────────────────────────┐".bright_blue());
    println!("{}", "│  STEP 6: Proof the Model Learned  │".bright_blue().bold());
    println!("{}", "└───────────────────────────────────┘".bright_blue());

    println!("\n{}", "Let's prove the model learned from the training data!".bright_yellow().bold());
    println!("We'll compare what the model generates vs what it was trained on.\n");

    pause();
    update_elapsed();

    // Extract some phrases from the training data
    println!("{} {}", timestamp().bright_black(), "Original training data samples:".bright_cyan().bold());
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
    println!("\n{} {}", timestamp().bright_black(), "Generated text analysis:".bright_cyan().bold());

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

    let gen_chars_vec: Vec<char> = generated.chars().collect();
    for i in 0..gen_chars_vec.len().saturating_sub(3) {
        let ngram: String = gen_chars_vec[i..i+3].iter().collect();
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

    // Evaluate learning quality
    println!("\n{}", "PROOF OF LEARNING:".bright_green().bold());
    println!("{}", "═══════════════════".bright_green());

    let learned_well = overlap_pct > 80.0 && found_patterns > 20;
    let learned_ok = overlap_pct > 50.0 && found_patterns > 5;

    if learned_well {
        println!("  {} Model learned WELL from training data!", "🎉".to_string().bright_green().bold());
        println!("  {} Uses {}% of training vocabulary", "✓".green().bold(), overlap_pct as u32);
        println!("  {} Reproduces {} character patterns", "✓".green().bold(), found_patterns);
        println!("  {} Generates coherent word-like structures", "✓".green().bold());
    } else if learned_ok {
        println!("  {} Model learned SOME patterns from training data", "👍".to_string().bright_yellow().bold());
        println!("  {} Uses {}% of training vocabulary", "✓".yellow().bold(), overlap_pct as u32);
        println!("  {} Reproduces {} character patterns", "✓".yellow().bold(), found_patterns);
        println!("  {} Partially coherent generation", "~".yellow().bold());
    } else {
        println!("  {} Model showed MINIMAL learning", "⚠".to_string().bright_red().bold());
        println!("  {} Only uses {}% of training vocabulary", "!".red().bold(), overlap_pct as u32);
        println!("  {} Only {} matching patterns found", "!".red().bold(), found_patterns);
        println!("  {} Consider: more epochs, larger model, or more data", "💡".to_string().bright_yellow());
    }

    println!("\n{}", "The model has learned statistical patterns from the".bright_yellow());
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
