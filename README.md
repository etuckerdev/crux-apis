# `crux-apis`

The core API crate for the CRUX framework.

## Overview

`crux-apis` provides the stable, minimal API surface for developers creating new Minds and integrating with the CRUX runtime. It defines the fundamental traits, data structures, and error types that form the contract between a Mind and the system.

## Key Traits and Structures

### `Mind` Trait
Defines the interface for all cognitive modules (Minds). Each Mind must implement this trait, specifying its analysis logic and input/output schemas.

```rust
pub trait Mind {
    fn analyze(&self, ctx: &Context) -> Result<String, MindError>;
}
```

### `Context` Struct
Encapsulates all contextual data provided to a Mind, including environment, user input, and system state.

```rust
pub struct Context {
    pub user_input: String,
    pub environment: Environment,
    // ... other fields ...
}
```

### `MindError` Enum
Comprehensive error type for robust failure management, including API errors, timeouts, and data issues.

```rust
pub enum MindError {
    ApiError(String),
    Timeout,
    InvalidInput,
    // ... other variants ...
}
```

## Example Usage

Implementing a custom Mind:
```rust
use crux_apis::{Mind, Context, MindError};

struct MyCustomMind;

impl Mind for MyCustomMind {
    fn analyze(&self, ctx: &Context) -> Result<String, MindError> {
        if ctx.user_input.is_empty() {
            return Err(MindError::InvalidInput);
        }
        Ok(format!("Received: {}", ctx.user_input))
    }
}
```

## Integration Notes
- Used by `crux-core` and all Mind implementations
- Integrated with `crux-runtime` for orchestration and pipeline execution
- Compatible with advanced reasoning engines (e.g., crux-manifold-engine)

## Serialization
All types are designed to be serializable for seamless data flow and interoperability.

## Contribution Guide
1. Fork the repository
2. Create a feature branch
3. Add or extend traits, structs, or error types
4. Write tests and documentation
5. Submit a pull request

## License
MIT License

## Credits
Developed by the CRUX AI Research Team. See CONTRIBUTORS.md for details.
