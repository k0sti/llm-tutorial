# Testing Guide

## Testing Philosophy

This project follows a **strict separation between implementation and tests**. All tests are located in the `tests/` directory, completely separate from the implementation code in `src/`.

### Why Separate Tests from Implementation?

1. **Reduces Git Conflicts**: When test and implementation are developed by different people or teams, separating them prevents merge conflicts in the same files.

2. **Clearer Responsibility**: Implementation developers focus on `src/`, test developers focus on `tests/`. This separation of concerns makes collaboration easier.

3. **Better Organization**: Large projects benefit from having tests in a dedicated location rather than scattered throughout implementation files.

4. **Easier Navigation**: Developers can quickly find all tests in one place without navigating through implementation code.

5. **Independent Evolution**: Tests can evolve independently from implementation. You can refactor tests without touching implementation files.

## Project Testing Policy

**⚠️ IMPORTANT: All tests MUST be in the `tests/` directory.**

- **DO NOT** add inline tests in `src/*.rs` files using `#[cfg(test)]` modules
- **DO** create separate test files in `tests/` directory
- **DO** use the `common/` module for shared test utilities

This policy ensures:
- Clean separation of concerns
- Minimal conflicts during collaborative development
- Easy test discovery and maintenance
- Clear testing infrastructure

## Test Structure

```
tests/
├── common/
│   └── mod.rs              # Shared test utilities and helpers
├── test_tokenizer.rs       # Tokenizer tests
├── test_layers.rs          # Neural network layer tests
├── test_attention.rs       # Attention mechanism tests
├── test_model.rs           # Transformer model tests
├── test_data.rs            # Data loading tests
├── test_optimizer.rs       # Optimizer tests
├── test_training.rs        # Training loop tests
├── test_generation.rs      # Text generation tests
└── test_checkpoint.rs      # Model save/load tests
```

## Common Test Utilities

The `tests/common/mod.rs` module provides shared functionality:

- `create_test_model()` - Creates a small test model
- `create_test_tokenizer()` - Creates a test tokenizer
- `create_minimal_tokenizer()` - Creates minimal tokenizer with known vocab
- `assert_approx_eq()` - Asserts approximate equality for floats
- `create_sample_text()` - Generates sample training data

### Usage Example

```rust
mod common;

use common::{create_test_model, assert_approx_eq};

#[test]
fn test_something() {
    let model = create_test_model();
    // ... test code
}
```

## Test Categories

### 1. Unit Tests
Test individual components in isolation:
- Layer forward passes
- Tokenizer encoding/decoding
- Optimizer updates
- Loss computation

### 2. Integration Tests
Test interactions between components:
- Model forward pass (layers + attention)
- Training step (model + optimizer + loss)
- Generation (model + tokenizer + sampling)

### 3. Round-trip Tests
Verify consistency through multiple operations:
- Encode → Decode (tokenizer)
- Save → Load (checkpoints)
- Train → Evaluate (model)

### 4. Edge Case Tests
Test boundary conditions:
- Empty inputs
- Single token
- Maximum length
- Unknown characters
- Zero gradients

## Running Tests

### Run All Tests
```bash
cargo test
```

### Run Specific Test Module
```bash
cargo test test_tokenizer
cargo test test_model
cargo test test_training
```

### Run Specific Test
```bash
cargo test test_tokenizer::test_encode_decode_round_trip
```

### Run Tests with Output
```bash
cargo test -- --nocapture
```

### Run Tests in Parallel
```bash
cargo test -- --test-threads=4
```

## Writing New Tests

When adding new functionality, follow these steps:

### 1. Create Test File
If testing a new module `src/foo.rs`, create `tests/test_foo.rs`:

```rust
/// Comprehensive tests for foo module
///
/// Tests cover:
/// - Basic functionality
/// - Edge cases
/// - Error handling

mod common;

use llm_tutorial::foo::YourStruct;

#[test]
fn test_basic_functionality() {
    // Test code
}
```

### 2. Add Common Utilities
If you need shared test helpers, add them to `tests/common/mod.rs`:

```rust
pub fn create_test_foo() -> Foo {
    Foo::new(/* test params */)
}
```

### 3. Test Guidelines

**DO:**
- Test public API behavior
- Test edge cases and error conditions
- Use descriptive test names (e.g., `test_tokenizer_handles_empty_string`)
- Keep tests independent and isolated
- Use common utilities to avoid duplication
- Add documentation comments explaining what is tested

**DON'T:**
- Test implementation details
- Create interdependent tests
- Use hardcoded paths without cleanup
- Rely on execution order
- Add tests to `src/` files

### 4. Test Naming Convention

```rust
#[test]
fn test_{component}_{behavior}_{condition}() {
    // Example: test_tokenizer_encode_empty_string
}
```

## Test Coverage

Current test coverage by module:

| Module | Test File | Tests | Coverage |
|--------|-----------|-------|----------|
| Tokenizer | `test_tokenizer.rs` | 18 | Comprehensive |
| Layers | `test_layers.rs` | 21 | Comprehensive |
| Attention | `test_attention.rs` | 19 | Comprehensive |
| Data | `test_data.rs` | 18 | Comprehensive |
| Model | `test_model.rs` | 23 | Comprehensive |
| Optimizer | `test_optimizer.rs` | 18 | Comprehensive |
| Training | `test_training.rs` | 14 | Core functionality |
| Generation | `test_generation.rs` | 18 | Comprehensive |
| Checkpoint | `test_checkpoint.rs` | 15 | Comprehensive |

**Total: 164+ tests**

## Continuous Integration

When setting up CI, use these commands:

```bash
# Run all tests
cargo test --all

# Run with verbose output
cargo test --verbose

# Check test compilation
cargo test --no-run
```

## Debugging Failed Tests

### 1. Run Single Test with Output
```bash
cargo test test_name -- --nocapture
```

### 2. Use Debug Prints
```rust
#[test]
fn test_something() {
    let result = compute();
    eprintln!("Debug: result = {:?}", result);
    assert_eq!(result, expected);
}
```

### 3. Check Test File
```bash
cargo test test_tokenizer 2>&1 | grep -A 10 "FAILED"
```

## Best Practices

### Test Isolation
```rust
#[test]
fn test_with_cleanup() {
    let path = "test_data/temp_file";

    // Setup
    create_test_file(path);

    // Test
    let result = process_file(path);
    assert!(result.is_ok());

    // Cleanup
    std::fs::remove_file(path).ok();
}
```

### Approximate Equality for Floats
```rust
use common::assert_approx_eq;

#[test]
fn test_float_computation() {
    let result = compute(); // Returns f32
    assert_approx_eq(result, 1.23, 0.001); // epsilon = 0.001
}
```

### Testing Errors
```rust
#[test]
#[should_panic]
fn test_panics_on_invalid_input() {
    process_invalid_data();
}

#[test]
fn test_returns_error() {
    let result = process_invalid_data();
    assert!(result.is_err());
}
```

## Contributing Tests

When contributing tests:

1. **Follow the separation policy** - All tests in `tests/` directory
2. **Add comprehensive coverage** - Cover normal cases, edge cases, and errors
3. **Use common utilities** - Avoid duplicating test setup code
4. **Document test intent** - Add module-level comments explaining what is tested
5. **Keep tests focused** - One test should verify one behavior
6. **Ensure tests pass** - Run `cargo test` before committing

## Questions?

If you're unsure about where to put a test or how to structure it, refer to existing test files in the `tests/` directory. They follow consistent patterns that you can replicate.

Remember: **Tests belong in `tests/`, not in `src/`!**
