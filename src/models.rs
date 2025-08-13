use crate::{EmbeddingStore, MemoryAccess, Mind, MindError, MindLoader, MindResult};
use anyhow::Result;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs;
use std::path::Path;
use std::sync::Arc;
use strum_macros::{Display, EnumString};
use tokio::runtime::Handle;
use tokio::sync::Mutex;

#[derive(Debug, Clone, Default)]
pub struct DefaultMindLoader;

impl DefaultMindLoader {
    pub fn new() -> Self {
        DefaultMindLoader {}
    }
}

#[async_trait::async_trait]
impl<PL> MindLoader<PL> for DefaultMindLoader {
    async fn load_mind(&self, _mind_name: &str) -> MindResult<Arc<dyn Mind<PL>>> {
        Err(MindError::Configuration(
            "DefaultMindLoader is a stub implementation".to_string(),
        ))
    }

    async fn load_manifest_from_file(&self, _path: &str) -> Result<(), MindError> {
        Err(MindError::Configuration(
            "DefaultMindLoader is a stub implementation".to_string(),
        ))
    }

    fn get_available_minds(&self) -> Vec<String> {
        vec![]
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmMessage {
    pub role: String,
    pub content: String,
}

#[derive(Debug, PartialEq, Clone, Copy, Default, Serialize, Deserialize)]
pub enum OutputStyle {
    Concise,
    Playful,
    #[default]
    Standard,
}

#[derive(
    Debug, PartialEq, Eq, Hash, Clone, Copy, Serialize, Deserialize, EnumString, Display, Default,
)]
pub enum Voice {
    Architect,
    #[default]
    Coder,
    Analyst,
    Orchestrator,
    Synthesizer,
    Teacher,
    Commander,
    Oracle,
    Strategist,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConversationTurn {
    pub role: String,
    pub content: String,
    pub timestamp: DateTime<Utc>,
    pub tokens: u32,
}

#[derive(Debug, Clone)]
pub struct Context<PL> {
    pub input_data: serde_json::Value,
    pub style: OutputStyle,
    pub current_cycle: u32,
    pub trace_log: Vec<TraceStep>,
    pub memory_access: Arc<Mutex<dyn MemoryAccess + Send>>,
    pub plugin_loader: Arc<Mutex<PL>>,
    pub pipeline: Arc<Mutex<Vec<Arc<dyn Mind<PL>>>>>, // Corrected angle bracket
    pub last_n_plans: Vec<String>,
    pub mind_loader: Arc<dyn MindLoader<PL> + Send + Sync>,
    pub runtime_handle: Handle,
    pub conversation_history: Arc<Mutex<VecDeque<ConversationTurn>>>,
    pub current_token_count: Arc<Mutex<u32>>,
    pub max_context_tokens: u32,
    pub embedding_store: Arc<Mutex<dyn EmbeddingStore + Send>>,
}

impl<PL> Context<PL> {
    pub fn new(
        memory_access: Arc<Mutex<dyn MemoryAccess + Send>>,
        pipeline: Arc<Mutex<Vec<Arc<dyn Mind<PL>>>>>, // Corrected angle bracket
        plugin_loader: Arc<Mutex<PL>>,
        mind_loader: Arc<dyn MindLoader<PL> + Send + Sync>,
        runtime_handle: Handle,
        embedding_store: Arc<Mutex<dyn EmbeddingStore + Send>>,
    ) -> Self {
        Context {
            input_data: serde_json::Value::Null,
            memory_access,
            style: OutputStyle::default(),
            pipeline,
            plugin_loader,
            mind_loader,
            current_cycle: 0,
            trace_log: Vec::new(),
            last_n_plans: Vec::new(),
            runtime_handle,
            conversation_history: Arc::new(Mutex::new(VecDeque::new())),
            current_token_count: Arc::new(Mutex::new(0)),
            max_context_tokens: 4000,
            embedding_store,
        }
    }

    pub fn set_input_json(
        &mut self,
        json_value: serde_json::Value,
    ) -> Result<(), serde_json::Error> {
        self.input_data = json_value;
        Ok(())
    }

    pub fn set_input_string(&mut self, input_str: String) -> Result<(), serde_json::Error> {
        self.input_data = serde_json::json!({
            "query": input_str
        });
        Ok(())
    }

    pub fn parse_input<T>(&self) -> Result<T, serde_json::Error>
    where
        T: serde::de::DeserializeOwned,
    {
        serde_json::from_value(self.input_data.clone())
    }

    pub fn get_input_field(&self, field: &str) -> Option<&serde_json::Value> {
        self.input_data.get(field)
    }

    pub fn get_query(&self) -> Option<&str> {
        self.input_data.get("query").and_then(|v| v.as_str())
    }

    pub fn get_system_prompt(&self) -> Option<String> {
        self.input_data
            .get("system_prompt")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
    }

    pub async fn with_shared_memory<F, R>(&mut self, f: F) -> R
    where
        F: FnOnce(&mut dyn MemoryAccess) -> R,
    {
        let mut memory_guard = self.memory_access.lock().await;
        f(&mut *memory_guard)
    }

    pub fn add_trace_step(&mut self, step: TraceStep) {
        self.trace_log.push(step);
    }

    pub async fn persist_trace_log(&mut self) -> MindResult<()> {
        let trace_json = serde_json::to_string(&self.trace_log)
            .map_err(|e| MindError::Serialization(format!("Failed to serialize trace log: {e}")))?;
        self.with_shared_memory(|memory| memory.store("trace_log".to_string(), trace_json))
            .await
            .map_err(|e| MindError::MemoryError(format!("Failed to store trace log: {e}")))?;
        Ok(())
    }

    pub async fn load_mind_on_demand(&self, mind_name: &str) -> MindResult<Arc<dyn Mind<PL>>> {
        self.mind_loader.load_mind(mind_name).await
    }

    pub async fn add_message_to_history(
        &self,
        role: String,
        content: String,
        tokens: u32,
    ) -> MindResult<()> {
        let mut history = self.conversation_history.lock().await;
        let mut current_tokens = self.current_token_count.lock().await;

        let new_turn = ConversationTurn {
            role,
            content,
            timestamp: Utc::now(),
            tokens,
        };

        history.push_back(new_turn);
        *current_tokens += tokens;

        while *current_tokens > self.max_context_tokens && !history.is_empty() {
            if let Some(oldest_turn) = history.pop_front() {
                *current_tokens -= oldest_turn.tokens;
            }
        }
        Ok(())
    }

    pub async fn get_conversation_messages(&self) -> Vec<LlmMessage> {
        let history = self.conversation_history.lock().await;
        history
            .iter()
            .map(|turn| LlmMessage {
                role: turn.role.clone(),
                content: turn.content.clone(),
            })
            .collect()
    }

    pub fn set_max_context_tokens(&mut self, max_tokens: u32) {
        self.max_context_tokens = max_tokens;
    }

    pub fn with_query(mut self, query: Option<&str>) -> Self {
        if let Some(q) = query {
            self.input_data["query"] = serde_json::Value::String(q.to_string());
        } else {
            self.input_data["query"] = serde_json::Value::Null;
        }
        self
    }

    // New methods for file system access
    pub async fn get_rust_files(&self) -> MindResult<Vec<String>> {
        let mut rust_files = Vec::new();

        // Core project files
        let core_paths = vec![
            "Cargo.toml",
            "src/main.rs",
            "crux-core/Cargo.toml",
            "crux-core/src/lib.rs",
            "crux-core/src/minds/mod.rs",
            "crux-core/src/minds/chat.rs",
            "crux-core/src/minds/orchestrator.rs",
            "crux-core/src/minds/companion_chat.rs",
            "crux-core/src/minds/personal_vault.rs",
            "crux-core/src/minds/project_context.rs",
            "crux-core/src/minds/code_architect.rs",
            "crux-core/src/minds/knowledge_synthesis.rs",
            "crux-runtime/Cargo.toml",
            "crux-runtime/src/lib.rs",
            "crux-chat-cli/Cargo.toml",
            "crux-chat-cli/src/main.rs",
        ];

        for path in core_paths {
            if Path::new(path).exists() {
                rust_files.push(path.to_string());
            }
        }

        Ok(rust_files)
    }

    pub async fn read_code_file(&self, file_path: &str) -> MindResult<String> {
        let path = Path::new(file_path);
        fs::read_to_string(path)
            .map_err(|e| MindError::ExecutionError(format!("Failed to read file {file_path}: {e}")))
    }

    pub async fn search_code_files(&self, pattern: &str) -> MindResult<String> {
        let mut results = Vec::new();
        // Search through all Rust files in the project
        let files_to_search = self.get_rust_files().await.unwrap_or_else(|_| {
            vec![
                "src/main.rs".to_string(),
                "Cargo.toml".to_string(),
                "crux-core/src/lib.rs".to_string(),
                "crux-core/src/minds/mod.rs".to_string(),
            ]
        });

        for file_path in files_to_search {
            match self.read_code_file(&file_path).await {
                Ok(content) => {
                    for (line_num, line) in content.lines().enumerate() {
                        if line.contains(pattern) {
                            results.push(format!("{}:{}: {}", file_path, line_num + 1, line));
                        }
                    }
                }
                Err(_) => { /* info!("Error reading file {}: {}", file_path, e); */ } // Removed info! call
            }
        }
        Ok(results.join("\n"))
    }

    /// Add file content to context for minds to process
    pub async fn add_file_context(&mut self, file_path: &str, content: &str) -> MindResult<()> {
        // Ensure "files" is an object
        if !self.input_data.get("files").is_some_and(|v| v.is_object()) {
            self.input_data["files"] = serde_json::json!({});
        }
        if let Some(files) = self.input_data["files"].as_object_mut() {
            files.insert(
                file_path.to_string(),
                serde_json::Value::String(content.to_string()),
            );
        }
        Ok(())
    }

    /// Set project root for file operations
    pub async fn set_project_root(&mut self, root: &str) -> MindResult<()> {
        self.input_data["project_root"] = serde_json::Value::String(root.to_string());
        Ok(())
    }
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct TraceStep {
    pub step_id: String,
    pub module: String,
    pub topology: Option<String>,
    pub memory_key: Option<String>,
    pub duration_ms: u64,
    pub success: bool,
    pub error_message: Option<String>,
}

impl TraceStep {
    pub fn new(step_id: String, module: String) -> Self {
        Self {
            step_id,
            module,
            topology: None,
            memory_key: None,
            duration_ms: 0,
            success: false,
            error_message: None,
        }
    }

    pub fn with_topology(mut self, topology: String) -> Self {
        self.topology = Some(topology);
        self
    }

    pub fn with_memory_key(mut self, memory_key: String) -> Self {
        self.memory_key = Some(memory_key);
        self
    }

    pub fn complete_success(mut self, duration_ms: u64) -> Self {
        self.duration_ms = duration_ms;
        self.success = true;
        self
    }

    pub fn complete_error(mut self, duration_ms: u64, error_message: String) -> Self {
        self.duration_ms = duration_ms;
        self.success = false;
        self.error_message = Some(error_message);
        self
    }
}

/// Local wrapper for serde_json::Error to allow conversion to MindError
pub struct SerdeJsonError(pub serde_json::Error);

impl From<SerdeJsonError> for MindError {
    fn from(err: SerdeJsonError) -> Self {
        MindError::InputParsing(format!("JSON parsing error: {}", err.0))
    }
}

/// Local wrapper for anyhow::Error to allow conversion to MindError
pub struct AnyhowError(pub anyhow::Error);

impl From<AnyhowError> for MindError {
    fn from(err: AnyhowError) -> Self {
        MindError::Unexpected(err.0.to_string())
    }
}

pub trait CognitiveData: Serialize {
    fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    fn to_yaml(&self) -> Result<String, serde_yaml::Error> {
        serde_yaml::to_string(self)
    }

    fn validate(&self) -> Result<(), String> {
        // Basic validation: ensure all fields are present
        // This can be expanded with more sophisticated validation logic
        Ok(())
    }

    fn pretty_print(&self) {
        match self.to_json() {
            Ok(json) => println!("{json}"),
            Err(e) => eprintln!("Failed to serialize to JSON: {e}"),
        }
    }
}
#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct MindMetadata {
    pub name: String,
    pub description: String,
    pub capabilities: Vec<MindCapability>,
}

impl CognitiveData for MindMetadata {}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct MindCapability {
    pub name: String,
    pub description: String,
    pub requirements: Vec<MindRequirement>,
}

impl CognitiveData for MindCapability {}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct MindRequirement {
    pub name: String,
    pub description: String,
}

impl CognitiveData for MindRequirement {}
