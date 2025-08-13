pub mod models;

use async_trait::async_trait;
pub use models::Context;
pub use models::Voice;
pub use models::*;
use std::any::Any;

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::fmt::Debug;
use std::sync::Arc;
use thiserror::Error;

#[derive(Error, Debug, Clone, Serialize, Deserialize)]
pub enum MindError {
    #[error("Configuration error: {0}")]
    Configuration(String),
    #[error("Input validation error: {0}")]
    Validation(String),
    #[error("Mind loading error: {0}")]
    MindLoad(String),
    #[error("Cog resolution error: {0}")]
    CogResolution(String),
    #[error("Schema validation error: {0}")]
    SchemaValidation(String),
    #[error("LLM operation failed: {0}")]
    LlmError(String),
    #[error("Memory operation failed: {0}")]
    MemoryError(String),
    #[error("Pipeline error: {0}")]
    PipelineError(String),
    #[error("An unexpected error occurred: {0}")]
    Unexpected(String),
    #[error("Output formatting error: {0}")]
    OutputFormatting(String),
    #[error("Input parsing error: {0}")]
    InputParsing(String),
    #[error("Memory access operation failed: {0}")]
    MemoryAccess(String),
    #[error("External service operation failed: {0}")]
    External(String),
    #[error("Processing error: {0}")]
    Processing(String),
    #[error("Execution error: {0}")]
    ExecutionError(String),
    #[error("Missing input: {0}")]
    MissingInput(String),
    #[error("Runtime error: {0}")]
    RuntimeError(String),
    #[error("Serialization error: {0}")]
    Serialization(String),
    #[error("Tool execution error: {0}")]
    ToolExecution(String),
    #[error("Persistence error: {0}")]
    Persistence(String),
    #[error("Mind not found: {0}")]
    MindNotFound(String),
}

impl From<anyhow::Error> for MindError {
    fn from(err: anyhow::Error) -> Self {
        MindError::Unexpected(err.to_string())
    }
}

impl From<serde_json::Error> for MindError {
    fn from(err: serde_json::Error) -> Self {
        MindError::Serialization(err.to_string())
    }
}

/// The single, unified output type for all Minds.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum MindOutput {
    /// Simple text output for direct communication.
    Text(String),

    /// A structured command for the runtime or tools to execute.
    Action(ActionPayload),

    /// Structured data (e.g., JSON) for other Minds or a UI to consume.
    Structured(serde_json::Value),

    /// A special type to indicate the successful end of a pipeline or no further action.
    Done,
}

/// Payload for actionable commands that CruxNativeMind can generate
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "action_type", content = "params")]
pub enum ActionPayload {
    CreateFile { path: String, content: String },
    ModifyFile { path: String, new_content: String },
    // Future actions can be added here
}

pub type MindResult<T = MindOutput> = Result<T, MindError>;

#[async_trait]
pub trait Mind<PL: Send + Sync + Debug + 'static>: Send + Sync + Debug + Any {
    fn name(&self) -> &str;
    fn voice(&self) -> Voice;
    async fn run(&mut self, context: &mut Context<PL>) -> MindResult<MindOutput>;
    fn box_clone(&self) -> Box<dyn Mind<PL>>;
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;
}

pub trait MindConstructor<PL>: Send + Sync {
    fn create(&self) -> Box<dyn Mind<PL>>;
    fn name(&self) -> &str;
}

#[async_trait]
pub trait EmbeddingStore: Send + Sync + std::fmt::Debug {
    async fn store_embedding(&mut self, key: String, embedding: Vec<f32>) -> anyhow::Result<()>;
    async fn get_embedding(&self, key: &str) -> anyhow::Result<Option<Vec<f32>>>;
    async fn find_similar_embeddings(
        &self,
        query_embedding: Vec<f32>,
        top_k: usize,
    ) -> anyhow::Result<Vec<(String, f32)>>;
}

pub trait MemoryAccess: Send + Sync + Debug {
    fn store(&mut self, key: String, value: String) -> Result<()>;
    fn retrieve(&self, key: &str) -> Result<Option<String>>;
    fn delete(&mut self, key: &str) -> Result<bool>;
    fn list_keys(&self) -> Result<Vec<String>>;
    fn retrieve_all(&self) -> Result<std::collections::HashMap<String, String>>; // Added missing method
    fn entries(&self) -> Result<Vec<(String, String)>>; // Added missing method
    fn clear(&mut self) -> Result<()>; // Added missing method
}

pub trait PluginLoader<PL>: Send + Sync {
    fn load_plugin(&self, plugin_name: &str) -> anyhow::Result<PL>;
}

#[async_trait]
pub trait MindLoader<PluginLoader>: Send + Sync + Debug {
    async fn load_mind(&self, mind_name: &str) -> MindResult<Arc<dyn Mind<PluginLoader>>>;
    async fn load_manifest_from_file(&self, path: &str) -> Result<(), MindError>;
    fn get_available_minds(&self) -> Vec<String>;
}

#[cfg(test)]
mod tests {
    use super::*;

    // Test for MindError serialization and deserialization
    #[test]
    fn test_mind_error_serialization_deserialization() {
        let original_error = MindError::Configuration("Invalid API key".to_string());
        let serialized = serde_json::to_string(&original_error).unwrap();
        let deserialized: MindError = serde_json::from_str(&serialized).unwrap();

        assert_eq!(original_error.to_string(), deserialized.to_string());

        let original_error =
            MindError::LlmError("LLM call failed: Rate limit exceeded".to_string());
        let serialized = serde_json::to_string(&original_error).unwrap();
        let deserialized: MindError = serde_json::from_str(&serialized).unwrap();

        assert_eq!(original_error.to_string(), deserialized.to_string());
    }

    #[test]
    fn test_mind_result_ok() {
        let result: MindResult = Ok(MindOutput::Text("Success".to_string()));
        assert!(result.is_ok());
        if let Ok(MindOutput::Text(val)) = result {
            assert_eq!(val, "Success");
        }
    }

    #[test]
    fn test_mind_result_err() {
        let result: MindResult = Err(MindError::Unexpected("Something went wrong".to_string()));
        assert!(result.is_err());
        if let Err(MindError::Unexpected(msg)) = result {
            assert_eq!(msg, "Something went wrong");
        } else {
            panic!("Unexpected error type");
        }
    }

    // Test for Mind trait implementation (dummy mind)
    #[derive(Debug)]
    struct DummyMind;

    #[async_trait]
    impl Mind<MockPluginLoader> for DummyMind {
        fn name(&self) -> &str {
            "dummy_mind"
        }
        fn voice(&self) -> Voice {
            Voice::Coder // Changed from Voice::System
        }
        async fn run(
            &mut self,
            _context: &mut Context<MockPluginLoader>,
        ) -> MindResult<MindOutput> {
            Ok(MindOutput::Text("Dummy mind ran successfully".to_string()))
        }
        fn box_clone(&self) -> Box<dyn Mind<MockPluginLoader>> {
            Box::new(DummyMind)
        }
        fn as_any(&self) -> &dyn Any {
            self
        }
        fn as_any_mut(&mut self) -> &mut dyn Any {
            self
        }
    }

    // Dummy implementations for Context dependencies
    #[derive(Debug)]
    struct MockMemoryAccess;

    impl MemoryAccess for MockMemoryAccess {
        fn store(&mut self, _key: String, _value: String) -> Result<()> {
            Ok(())
        }
        fn retrieve(&self, _key: &str) -> Result<Option<String>> {
            Ok(None)
        }
        fn delete(&mut self, _key: &str) -> Result<bool> {
            Ok(false)
        }
        fn list_keys(&self) -> Result<Vec<String>> {
            Ok(vec![])
        }
        fn retrieve_all(&self) -> Result<std::collections::HashMap<String, String>> {
            Ok(std::collections::HashMap::new())
        }
        fn entries(&self) -> Result<Vec<(String, String)>> {
            Ok(vec![])
        }
        fn clear(&mut self) -> Result<()> {
            Ok(())
        }
    }

    #[derive(Debug)]
    struct MockEmbeddingStore;

    #[async_trait]
    impl EmbeddingStore for MockEmbeddingStore {
        async fn store_embedding(
            &mut self,
            _key: String,
            _embedding: Vec<f32>,
        ) -> anyhow::Result<()> {
            Ok(())
        }
        async fn get_embedding(&self, _key: &str) -> anyhow::Result<Option<Vec<f32>>> {
            Ok(None)
        }
        async fn find_similar_embeddings(
            &self,
            _query_embedding: Vec<f32>,
            _top_k: usize,
        ) -> anyhow::Result<Vec<(String, f32)>> {
            Ok(vec![])
        }
    }

    #[derive(Debug)]
    struct MockMindLoader;

    #[async_trait]
    impl MindLoader<MockPluginLoader> for MockMindLoader {
        async fn load_mind(&self, _mind_name: &str) -> MindResult<Arc<dyn Mind<MockPluginLoader>>> {
            Err(MindError::MindNotFound("Mock mind not found".to_string()))
        }
        async fn load_manifest_from_file(&self, _path: &str) -> Result<(), MindError> {
            Ok(())
        }
        fn get_available_minds(&self) -> Vec<String> {
            vec![]
        }
    }

    // Dummy PluginLoader type
    #[derive(Debug)]
    struct MockPluginLoader;

    #[test]
    fn test_dummy_mind_name() {
        let mind = DummyMind;
        assert_eq!(mind.name(), "dummy_mind");
    }

    #[tokio::test]
    async fn test_dummy_mind_run() {
        use std::sync::Arc;
        use tokio::runtime::Handle;
        use tokio::sync::Mutex;

        let memory_access = Arc::new(Mutex::new(MockMemoryAccess));
        let pipeline = Arc::new(Mutex::new(vec![]));
        let plugin_loader = Arc::new(Mutex::new(MockPluginLoader));
        let mind_loader = Arc::new(MockMindLoader);
        let runtime_handle = Handle::current();
        let embedding_store = Arc::new(Mutex::new(MockEmbeddingStore));

        let mut context = Context::new(
            memory_access,
            pipeline,
            plugin_loader,
            mind_loader,
            runtime_handle,
            embedding_store,
        );

        let mut mind = DummyMind;
        let result = mind.run(&mut context).await;
        assert!(result.is_ok());
        let output = result.unwrap();
        match output {
            MindOutput::Text(text) => assert_eq!(text, "Dummy mind ran successfully"),
            _ => panic!("Expected MindOutput::Text"),
        }
    }
}
