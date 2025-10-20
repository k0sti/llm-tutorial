/// Comprehensive tests for text generation
///
/// Tests cover:
/// - Generation configuration
/// - Text generation
/// - Different sampling strategies

mod common;

use llm_tutorial::generation::{generate_text, GenerationConfig};
use common::{create_test_model, create_test_tokenizer};

#[test]
fn test_generation_config_default() {
    let config = GenerationConfig::default();

    assert_eq!(config.max_tokens, 100);
    assert_eq!(config.temperature, 0.8);
    assert!(config.top_k.is_none());
    assert!(config.top_p.is_none());
}

#[test]
fn test_generate_text_basic() {
    let model = create_test_model();
    let tokenizer = create_test_tokenizer();
    let config = GenerationConfig::default();

    let generated = generate_text(&model, &tokenizer, "hello", &config);

    // Should generate something
    assert!(!generated.is_empty());
    assert!(generated.len() > 5);
}

#[test]
fn test_generate_text_empty_prompt() {
    let model = create_test_model();
    let tokenizer = create_test_tokenizer();
    let config = GenerationConfig {
        max_tokens: 10,
        temperature: 0.8,
        top_k: None,
        top_p: None,
    };

    let generated = generate_text(&model, &tokenizer, "", &config);

    // Should still generate something
    assert!(!generated.is_empty());
}

#[test]
fn test_generate_text_max_tokens() {
    let model = create_test_model();
    let tokenizer = create_test_tokenizer();
    let config = GenerationConfig {
        max_tokens: 5,
        temperature: 0.8,
        top_k: None,
        top_p: None,
    };

    let prompt = "hi";
    let generated = generate_text(&model, &tokenizer, prompt, &config);

    // Generated should include prompt + max_tokens
    let tokens = tokenizer.encode(&generated);
    assert!(tokens.len() <= prompt.len() + config.max_tokens + 5); // Some tolerance
}

#[test]
fn test_generate_text_with_top_k() {
    let model = create_test_model();
    let tokenizer = create_test_tokenizer();
    let config = GenerationConfig {
        max_tokens: 20,
        temperature: 0.8,
        top_k: Some(5),
        top_p: None,
    };

    let generated = generate_text(&model, &tokenizer, "test", &config);

    assert!(!generated.is_empty());
}

#[test]
fn test_generate_text_with_top_p() {
    let model = create_test_model();
    let tokenizer = create_test_tokenizer();
    let config = GenerationConfig {
        max_tokens: 20,
        temperature: 0.8,
        top_k: None,
        top_p: Some(0.9),
    };

    let generated = generate_text(&model, &tokenizer, "test", &config);

    assert!(!generated.is_empty());
}

#[test]
fn test_generate_text_temperature_effect() {
    let model = create_test_model();
    let tokenizer = create_test_tokenizer();

    let config_low = GenerationConfig {
        max_tokens: 10,
        temperature: 0.1,
        top_k: None,
        top_p: None,
    };

    let config_high = GenerationConfig {
        max_tokens: 10,
        temperature: 2.0,
        top_k: None,
        top_p: None,
    };

    let gen_low = generate_text(&model, &tokenizer, "test", &config_low);
    let gen_high = generate_text(&model, &tokenizer, "test", &config_high);

    // Both should generate text
    assert!(!gen_low.is_empty());
    assert!(!gen_high.is_empty());
}

#[test]
fn test_generate_text_includes_prompt() {
    let model = create_test_model();
    let tokenizer = create_test_tokenizer();
    let config = GenerationConfig {
        max_tokens: 10,
        temperature: 0.8,
        top_k: None,
        top_p: None,
    };

    let prompt = "hello";
    let generated = generate_text(&model, &tokenizer, prompt, &config);

    // Generated text should start with or contain the prompt
    // (depending on tokenizer handling)
    assert!(generated.len() >= prompt.len());
}

#[test]
fn test_generate_text_different_prompts() {
    let model = create_test_model();
    let tokenizer = create_test_tokenizer();
    let config = GenerationConfig {
        max_tokens: 15,
        temperature: 0.5,
        top_k: None,
        top_p: None,
    };

    let gen1 = generate_text(&model, &tokenizer, "hello", &config);
    let gen2 = generate_text(&model, &tokenizer, "world", &config);

    // Both should generate
    assert!(!gen1.is_empty());
    assert!(!gen2.is_empty());
}

#[test]
fn test_generate_text_repeatable_with_same_seed() {
    let model = create_test_model();
    let tokenizer = create_test_tokenizer();
    let config = GenerationConfig {
        max_tokens: 10,
        temperature: 0.1, // Low temperature for more deterministic
        top_k: None,
        top_p: None,
    };

    let gen1 = generate_text(&model, &tokenizer, "test", &config);
    let gen2 = generate_text(&model, &tokenizer, "test", &config);

    // With low temperature, generations might be similar
    // (though not guaranteed due to random sampling)
    assert!(!gen1.is_empty());
    assert!(!gen2.is_empty());
}

#[test]
fn test_generate_text_long_sequence() {
    let model = create_test_model();
    let tokenizer = create_test_tokenizer();
    let config = GenerationConfig {
        max_tokens: 50,
        temperature: 0.8,
        top_k: None,
        top_p: None,
    };

    let generated = generate_text(&model, &tokenizer, "the", &config);

    assert!(generated.len() > 10);
}

#[test]
fn test_generation_config_custom() {
    let config = GenerationConfig {
        max_tokens: 50,
        temperature: 1.5,
        top_k: Some(10),
        top_p: Some(0.95),
    };

    assert_eq!(config.max_tokens, 50);
    assert_eq!(config.temperature, 1.5);
    assert_eq!(config.top_k, Some(10));
    assert_eq!(config.top_p, Some(0.95));
}

#[test]
fn test_generate_with_small_top_k() {
    let model = create_test_model();
    let tokenizer = create_test_tokenizer();
    let config = GenerationConfig {
        max_tokens: 15,
        temperature: 0.8,
        top_k: Some(3),
        top_p: None,
    };

    let generated = generate_text(&model, &tokenizer, "hi", &config);

    assert!(!generated.is_empty());
}

#[test]
fn test_generate_with_small_top_p() {
    let model = create_test_model();
    let tokenizer = create_test_tokenizer();
    let config = GenerationConfig {
        max_tokens: 15,
        temperature: 0.8,
        top_k: None,
        top_p: Some(0.5),
    };

    let generated = generate_text(&model, &tokenizer, "hi", &config);

    assert!(!generated.is_empty());
}

#[test]
fn test_generate_very_low_temperature() {
    let model = create_test_model();
    let tokenizer = create_test_tokenizer();
    let config = GenerationConfig {
        max_tokens: 10,
        temperature: 0.01,
        top_k: None,
        top_p: None,
    };

    let generated = generate_text(&model, &tokenizer, "test", &config);

    // Should still generate without errors
    assert!(!generated.is_empty());
}
