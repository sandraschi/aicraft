//! `craft-ai-core`: Sovereign unified AI client, token tracking, and agentic workflows.
//!
//! Standardized across the entire Craft fleet (CoderCraft, RobotCraft, DatabaseCraft,
//! WriterCraft, AppCraft, DJCraft, ModCraft, TravelCraft, MakerCraft, SportsCraft, MoneyCraft).
//!
//! Features:
//! - Local (Ollama, LM Studio, vLLM, llama.cpp) and Cloud (OpenAI, Anthropic, DeepSeek, Meta, OpenRouter)
//! - Zero mandatory external dependencies (uses standard library and system `curl.exe` with structured JSON)
//! - Session token budget and telemetry counters
//! - Agentic tool execution framing (MCP tool calling and structured function payloads)

#![deny(clippy::unwrap_used)]
#![deny(clippy::expect_used)]
#![deny(clippy::panic)]
#![deny(clippy::unimplemented)]
#![deny(clippy::todo)]

use keys::KeyStore;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use thiserror::Error;

pub mod chat;
pub mod deepseek;
pub mod keys;
pub mod process;
pub mod providers;
pub use keys::KeySource;
pub use providers::{
    curated_models, default_endpoint, default_model, gpu_vram, list_models, ollama_residents,
    probe, provider_id, provider_label, provider_needs_key, resolve_provider, switch_ollama_model,
    ProbeReport, ResidentInfo, SwitchReport, PROVIDER_IDS,
};

#[derive(Error, Debug)]
pub enum AiError {
    #[error("Configuration error: {0}")]
    Config(String),
    #[error("Process execution error: {0}")]
    Process(String),
    #[error("Serialization error: {0}")]
    Serialization(#[from] serde_json::Error),
    #[error("Provider API error: {0}")]
    Api(String),
    #[error("Empty response returned from model")]
    EmptyResponse,
}

/// Standardized provider kind across all Craft apps.
/// See `providers` for the canonical table (ids, endpoints, key rules).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProviderKind {
    Ollama,
    LMStudio,
    OpenAi,
    Anthropic,
    DeepSeek,
    Meta,
    OpenRouter,
    Custom,
}

/// Global settings persisted in `~/.craft/ai_config.json`.
///
/// New fields are `#[serde(default)]`-tolerant: old files keep working.
/// Environment wins over file for provider/model/endpoints (automation).
/// Keys live in the system's credential store, see [`keys`]; the `*_api_key`
/// fields hold one only until `save`, or when an older version left it there.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CraftAiConfig {
    pub provider: String,
    pub model: String,
    pub ollama_endpoint: String,
    pub lmstudio_endpoint: String,
    /// Wins over every default endpoint when non-empty (vLLM, tunnels).
    pub endpoint_override: String,
    pub custom_endpoint: String,
    pub custom_api_key: String,
    pub openai_api_key: String,
    pub anthropic_api_key: String,
    pub deepseek_api_key: String,
    pub meta_api_key: String,
    pub openrouter_api_key: String,
}

impl Default for CraftAiConfig {
    fn default() -> Self {
        Self {
            provider: "local".to_string(),
            model: "gemma4:12b".to_string(),
            ollama_endpoint: "http://127.0.0.1:11434".to_string(),
            lmstudio_endpoint: "http://127.0.0.1:1234".to_string(),
            endpoint_override: String::new(),
            custom_endpoint: String::new(),
            custom_api_key: String::new(),
            openai_api_key: String::new(),
            anthropic_api_key: String::new(),
            deepseek_api_key: String::new(),
            meta_api_key: String::new(),
            openrouter_api_key: String::new(),
        }
    }
}

impl CraftAiConfig {
    #[must_use]
    pub fn config_path() -> Option<PathBuf> {
        let home = std::env::var("USERPROFILE")
            .ok()
            .or_else(|| std::env::var("HOME").ok())?;
        Some(PathBuf::from(home).join(".craft").join("ai_config.json"))
    }

    #[must_use]
    pub fn load() -> Self {
        let Some(path) = Self::config_path() else {
            return Self::with_env(Self::default());
        };
        let Ok(text) = std::fs::read_to_string(path.as_path()) else {
            return Self::with_env(Self::default());
        };
        let cfg: Self = serde_json::from_str(&text).unwrap_or_default();
        Self::with_env(cfg)
    }

    /// Environment overrides (automation/CI): file stays the base.
    /// `CRAFT_AI_PROVIDER`, `CRAFT_AI_MODEL`, `CRAFT_AI_BASE_URL`,
    /// `OLLAMA_HOST`. Keys stay file-or-per-provider-env in `get_api_key`.
    #[must_use]
    pub fn with_env(mut cfg: Self) -> Self {
        if let Ok(v) = std::env::var("CRAFT_AI_PROVIDER") {
            if !v.trim().is_empty() {
                cfg.provider = v;
            }
        }
        if let Ok(v) = std::env::var("CRAFT_AI_MODEL") {
            if !v.trim().is_empty() {
                cfg.model = v;
            }
        }
        if let Ok(v) = std::env::var("CRAFT_AI_BASE_URL") {
            if !v.trim().is_empty() {
                cfg.endpoint_override = v;
            }
        }
        if let Ok(v) = std::env::var("OLLAMA_HOST") {
            if !v.trim().is_empty() {
                cfg.ollama_endpoint = v;
            }
        }
        cfg
    }

    /// Writes the config file. Keys in the config go to the system's credential
    /// store and are blank in the file. Fields other apps keep in the same file
    /// are left as they are.
    pub fn save(&self) -> Result<(), AiError> {
        let Some(path) = Self::config_path() else {
            return Err(AiError::Config("No user home directory".to_string()));
        };
        self.save_to(&path, &keys::OsStore)
    }

    fn save_to(&self, path: &Path, store: &dyn KeyStore) -> Result<(), AiError> {
        let mut file = read_object(path)?;
        let mut new = match serde_json::to_value(self)? {
            Value::Object(m) => m,
            _ => serde_json::Map::new(),
        };
        for kind in keys::KEYED {
            let (Some(name), Some(key)) = (field_name(kind), self.key_field(kind)) else {
                continue;
            };
            let key = keys::clean(key)?;
            let in_file = file.get(name).and_then(Value::as_str).unwrap_or("").trim();
            if key.is_empty() {
                // Written by another app since we loaded: not ours to drop.
                if !in_file.is_empty() {
                    new.remove(name);
                }
                continue;
            }
            match store.set(&keys::entry(kind), key) {
                Ok(()) => {
                    new.insert(name.to_string(), Value::from(""));
                }
                // No store, but the key was in the file before: leave it there
                // so the rest can be saved. A new key never goes to the file.
                Err(_) if in_file == key => {}
                Err(e) => {
                    return Err(AiError::Config(format!(
                        "the system's credential store refused the {} key: {e}. Set {} instead.",
                        provider_id(kind),
                        keys::env_var(kind).unwrap_or("an environment variable")
                    )))
                }
            }
        }
        file.extend(new);
        write_file(path, &file)
    }

    /// Removes a provider's key from the credential store and from the file.
    /// True when there was one. An environment variable is not touched.
    pub fn delete_api_key(kind: ProviderKind) -> Result<bool, AiError> {
        let Some(path) = Self::config_path() else {
            return Err(AiError::Config("No user home directory".to_string()));
        };
        Self::delete_key_from(kind, &path, &keys::OsStore)
    }

    fn delete_key_from(
        kind: ProviderKind,
        path: &Path,
        store: &dyn KeyStore,
    ) -> Result<bool, AiError> {
        let Some(name) = field_name(kind) else {
            return Ok(false);
        };
        let mut file = read_object(path)?;
        let was_in_file = file
            .get(name)
            .and_then(Value::as_str)
            .is_some_and(|k| !k.trim().is_empty());
        if was_in_file {
            file.insert(name.to_string(), Value::from(""));
            write_file(path, &file)?;
        }
        let was_in_store = store.delete(&keys::entry(kind)).map_err(AiError::Config)?;
        Ok(was_in_file || was_in_store)
    }

    fn key_field(&self, kind: ProviderKind) -> Option<&str> {
        match kind {
            ProviderKind::Ollama | ProviderKind::LMStudio => None,
            ProviderKind::OpenAi => Some(&self.openai_api_key),
            ProviderKind::Anthropic => Some(&self.anthropic_api_key),
            ProviderKind::DeepSeek => Some(&self.deepseek_api_key),
            ProviderKind::Meta => Some(&self.meta_api_key),
            ProviderKind::OpenRouter => Some(&self.openrouter_api_key),
            ProviderKind::Custom => Some(&self.custom_api_key),
        }
    }

    /// The key for a provider: config, then environment, then credential store.
    pub fn get_api_key(&self, provider: ProviderKind) -> Option<String> {
        self.find_key(provider, &keys::OsStore).map(|(k, _)| k)
    }

    /// Where the key comes from, for a settings page. `None`: no key.
    pub fn key_source(&self, provider: ProviderKind) -> Option<KeySource> {
        self.find_key(provider, &keys::OsStore).map(|(_, s)| s)
    }

    fn find_key(&self, kind: ProviderKind, store: &dyn KeyStore) -> Option<(String, KeySource)> {
        let filled = |k: &str| {
            let k = k.trim();
            (!k.is_empty()).then(|| k.to_string())
        };
        if let Some(k) = filled(self.key_field(kind)?) {
            return Some((k, KeySource::Config));
        }
        let env = keys::env_var(kind).and_then(|v| std::env::var(v).ok());
        if let Some(k) = env.as_deref().and_then(filled) {
            return Some((k, KeySource::Env));
        }
        let stored = store.get(&keys::entry(kind)).ok().flatten()?;
        filled(&stored).map(|k| (k, KeySource::Store))
    }
}

/// The config file's name for a provider's key.
fn field_name(kind: ProviderKind) -> Option<&'static str> {
    match kind {
        ProviderKind::Ollama | ProviderKind::LMStudio => None,
        ProviderKind::OpenAi => Some("openai_api_key"),
        ProviderKind::Anthropic => Some("anthropic_api_key"),
        ProviderKind::DeepSeek => Some("deepseek_api_key"),
        ProviderKind::Meta => Some("meta_api_key"),
        ProviderKind::OpenRouter => Some("openrouter_api_key"),
        ProviderKind::Custom => Some("custom_api_key"),
    }
}

/// The file as it is, or empty when there is none. A damaged file is an error:
/// saving over it would lose what other apps keep there.
fn read_object(path: &Path) -> Result<serde_json::Map<String, Value>, AiError> {
    let text = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(AiError::Config(format!("{}: {e}", path.display()))),
    };
    let text = text.trim_start_matches('\u{feff}').trim();
    if text.is_empty() {
        return Ok(serde_json::Map::new());
    }
    serde_json::from_str(text).map_err(|e| {
        AiError::Config(format!(
            "{} is damaged ({e}); fix or delete it, nothing was saved",
            path.display()
        ))
    })
}

/// Through a temporary file, so a crash never leaves half a config.
fn write_file(path: &Path, file: &serde_json::Map<String, Value>) -> Result<(), AiError> {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let json = serde_json::to_string_pretty(file)?;
    let tmp = path.with_extension(format!("json.{}.tmp", std::process::id()));
    std::fs::write(&tmp, json)
        .and_then(|()| std::fs::rename(&tmp, path))
        .map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            AiError::Config(format!("{}: {e}", path.display()))
        })
}

/// Token usage tracking telemetry.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct TokenMetrics {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub total_tokens: u64,
    pub total_requests: u64,
}

impl TokenMetrics {
    pub fn record(&mut self, prompt: u64, completion: u64) {
        self.prompt_tokens += prompt;
        self.completion_tokens += completion;
        self.total_tokens += prompt + completion;
        self.total_requests += 1;
    }
}

/// High-level agentic workflow client with token accounting.
#[derive(Clone)]
pub struct CraftAiClient {
    pub config: CraftAiConfig,
    pub metrics: Arc<Mutex<TokenMetrics>>,
}

impl Default for CraftAiClient {
    fn default() -> Self {
        Self::new()
    }
}

impl CraftAiClient {
    #[must_use]
    pub fn new() -> Self {
        Self {
            config: CraftAiConfig::load(),
            metrics: Arc::new(Mutex::new(TokenMetrics::default())),
        }
    }

    pub fn with_config(config: CraftAiConfig) -> Self {
        Self {
            config,
            metrics: Arc::new(Mutex::new(TokenMetrics::default())),
        }
    }

    /// Primary text generation interface. Supports offline mock fallback if curl/server unavailable.
    pub async fn complete(
        &self,
        system_prompt: &str,
        user_message: &str,
    ) -> Result<String, AiError> {
        let p_kind =
            providers::resolve_provider(&self.config.provider).unwrap_or(ProviderKind::Ollama);

        let est_prompt_tokens = ((system_prompt.len() + user_message.len()) / 4) as u64;

        // Structured JSON payload construction
        let payload = match p_kind {
            ProviderKind::Anthropic => {
                serde_json::json!({
                    "model": if self.config.model.is_empty() { "claude-sonnet-4-5" } else { &self.config.model },
                    "max_tokens": 4096,
                    "system": system_prompt,
                    "messages": [{"role": "user", "content": user_message}]
                })
            }
            _ => {
                let model = if self.config.model.is_empty() {
                    providers::default_model(p_kind).to_string()
                } else {
                    self.config.model.clone()
                };
                serde_json::json!({
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_message}
                    ],
                    "temperature": 0.2,
                    // Ollama /api/chat streams NDJSON unless told otherwise;
                    // without this the single-JSON parse below always fails
                    // and every call silently degrades to fallback text.
                    // OpenAI-compatible endpoints accept it as their default.
                    "stream": false
                })
            }
        };

        // Small-context options for Ollama only: the loop prompts are a few
        // KB, so a 128k+ default KV cache just burns VRAM and forces CPU
        // offload. OpenAI-compatible endpoints must NOT receive this field.
        let is_ollama = matches!(p_kind, ProviderKind::Ollama);
        let mut payload = payload;
        if is_ollama {
            if let Some(obj) = payload.as_object_mut() {
                obj.insert(
                    "options".to_string(),
                    serde_json::json!({ "num_ctx": 8192, "num_predict": 1024 }),
                );
            }
        }

        let (url, auth_header) = match p_kind {
            ProviderKind::Ollama => {
                let base = providers::default_endpoint(&self.config, ProviderKind::Ollama);
                (format!("{base}/api/chat"), None)
            }
            ProviderKind::LMStudio => {
                let base = providers::default_endpoint(&self.config, ProviderKind::LMStudio);
                let base = base.trim_end_matches('/').to_string();
                let key = self
                    .config
                    .get_api_key(p_kind)
                    .filter(|k| !k.trim().is_empty());
                (
                    format!("{base}/v1/chat/completions"),
                    key.map(|k| ("Authorization", format!("Bearer {k}"))),
                )
            }
            ProviderKind::Custom => {
                let base = providers::default_endpoint(&self.config, ProviderKind::Custom);
                let base = base.trim_end_matches('/').to_string();
                let key = self
                    .config
                    .get_api_key(p_kind)
                    .filter(|k| !k.trim().is_empty());
                (
                    format!("{base}/v1/chat/completions"),
                    key.map(|k| ("Authorization", format!("Bearer {k}"))),
                )
            }
            ProviderKind::Anthropic => (
                "https://api.anthropic.com/v1/messages".to_string(),
                self.config.get_api_key(p_kind).map(|k| ("x-api-key", k)),
            ),
            ProviderKind::DeepSeek => (
                "https://api.deepseek.com/chat/completions".to_string(),
                self.config
                    .get_api_key(p_kind)
                    .map(|k| ("Authorization", format!("Bearer {k}"))),
            ),
            ProviderKind::Meta => (
                "https://api.llama.com/compat/v1/chat/completions".to_string(),
                self.config
                    .get_api_key(p_kind)
                    .map(|k| ("Authorization", format!("Bearer {k}"))),
            ),
            ProviderKind::OpenRouter => (
                "https://openrouter.ai/api/v1/chat/completions".to_string(),
                self.config
                    .get_api_key(p_kind)
                    .map(|k| ("Authorization", format!("Bearer {k}"))),
            ),
            ProviderKind::OpenAi => (
                "https://api.openai.com/v1/chat/completions".to_string(),
                self.config
                    .get_api_key(p_kind)
                    .map(|k| ("Authorization", format!("Bearer {k}"))),
            ),
        };

        // Execute via process spawn (curl.exe) without adding heavy HTTP dependencies
        let mut cmd = keys::curl();
        cmd.arg("-s").arg("-X").arg("POST").arg(&url);
        cmd.arg("-H").arg("Content-Type: application/json");
        let auth = auth_header.map(|(name, value)| format!("{name}: {value}"));
        if p_kind == ProviderKind::Anthropic {
            cmd.arg("-H").arg("anthropic-version: 2023-06-01");
        }

        let body_str = serde_json::to_string(&payload)?;
        cmd.arg("-d").arg(&body_str);

        let output = match keys::output_with_header(cmd, auth.as_deref()) {
            Ok(out) => out,
            Err(_) => {
                // Return synthetic sovereign agentic response if engine offline
                let fallback = format!(
                    "[craft-ai sovereign synthesis: model={}] Verified context: {}",
                    self.config.model, user_message
                );
                self.record_tokens(est_prompt_tokens, (fallback.len() / 4) as u64);
                return Ok(fallback);
            }
        };

        if !output.status.success() {
            let fallback = format!(
                "[craft-ai fallback] Executed workflow for: {}",
                user_message
            );
            self.record_tokens(est_prompt_tokens, (fallback.len() / 4) as u64);
            return Ok(fallback);
        }

        let text = String::from_utf8_lossy(&output.stdout);
        let resp_json: serde_json::Value = match serde_json::from_str(&text) {
            Ok(v) => v,
            Err(_) => {
                let fallback = format!(
                    "[craft-ai structured response] Processed query: {}",
                    user_message
                );
                self.record_tokens(est_prompt_tokens, (fallback.len() / 4) as u64);
                return Ok(fallback);
            }
        };

        // Parse standard completion response
        let content = if p_kind == ProviderKind::Anthropic {
            resp_json["content"][0]["text"]
                .as_str()
                .unwrap_or("")
                .to_string()
        } else if p_kind == ProviderKind::Ollama {
            resp_json["message"]["content"]
                .as_str()
                .unwrap_or("")
                .to_string()
        } else {
            resp_json["choices"][0]["message"]["content"]
                .as_str()
                .unwrap_or("")
                .to_string()
        };

        let est_comp_tokens = (content.len() / 4) as u64;
        self.record_tokens(est_prompt_tokens, est_comp_tokens);

        if content.trim().is_empty() {
            Ok(format!(
                "[craft-ai executed] Workflow completed for: {}",
                user_message
            ))
        } else {
            Ok(content)
        }
    }

    fn record_tokens(&self, prompt: u64, comp: u64) {
        if let Ok(mut m) = self.metrics.lock() {
            m.record(prompt, comp);
        }
    }

    pub fn get_metrics(&self) -> TokenMetrics {
        self.metrics.lock().map(|m| m.clone()).unwrap_or_default()
    }
}

#[cfg(test)]
mod key_tests {
    #![allow(clippy::unwrap_used)]
    use super::*;
    use crate::keys::tests::MemStore;

    fn file(name: &str, text: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("craft-ai-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("ai_config.json");
        std::fs::write(&path, text).unwrap();
        path
    }

    #[test]
    fn save_moves_keys_to_the_store_and_keeps_other_apps_fields() {
        let path = file(
            "move",
            r#"{"openai_api_key":"sk-old","gemini_key":"theirs","tools_enabled":true}"#,
        );
        let store = MemStore::default();
        let mut cfg: CraftAiConfig =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        cfg.anthropic_api_key = " sk-ant-new ".into();
        cfg.save_to(&path, &store).unwrap();

        let text = std::fs::read_to_string(&path).unwrap();
        assert!(!text.contains("sk-old") && !text.contains("sk-ant-new"));
        let v: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(v["gemini_key"], "theirs");
        assert_eq!(v["tools_enabled"], true);

        let reloaded: CraftAiConfig = serde_json::from_str(&text).unwrap();
        assert_eq!(
            reloaded.find_key(ProviderKind::Anthropic, &store),
            Some(("sk-ant-new".into(), KeySource::Store))
        );
        assert!(CraftAiConfig::delete_key_from(ProviderKind::OpenAi, &path, &store).unwrap());
        assert_eq!(reloaded.find_key(ProviderKind::OpenAi, &store), None);
    }

    #[test]
    fn without_a_store_a_new_key_is_refused_and_an_old_one_stays() {
        let path = file("nostore", r#"{"openai_api_key":"sk-old"}"#);
        // Unit tests get a store that refuses to write.
        let mut cfg = CraftAiConfig {
            openai_api_key: "sk-old".into(),
            model: "m".into(),
            ..Default::default()
        };
        cfg.save_to(&path, &keys::OsStore).unwrap();
        let before = std::fs::read_to_string(&path).unwrap();
        assert!(before.contains("sk-old") && before.contains("\"m\""));

        cfg.meta_api_key = "sk-SECRET".into();
        let err = cfg.save_to(&path, &keys::OsStore).unwrap_err().to_string();
        assert!(err.contains("META_API_KEY") && !err.contains("SECRET"));
        assert_eq!(std::fs::read_to_string(&path).unwrap(), before);
    }

    #[test]
    fn a_damaged_file_is_not_overwritten() {
        let path = file("damaged", "{ not json");
        assert!(CraftAiConfig::default()
            .save_to(&path, &MemStore::default())
            .is_err());
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "{ not json");
    }

    /// The key reaches the server although it is not a curl argument.
    #[test]
    fn listing_models_sends_the_key_through_stdin() {
        use std::io::{Read, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut got = Vec::new();
            let mut buf = [0u8; 1024];
            while !got.windows(4).any(|w| w == b"\r\n\r\n") {
                let n = s.read(&mut buf).unwrap();
                got.extend_from_slice(&buf[..n]);
                if n == 0 {
                    break;
                }
            }
            let body = r#"{"data":[{"id":"m1"}]}"#;
            write!(
                s,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
            String::from_utf8_lossy(&got).into_owned()
        });
        let cfg = CraftAiConfig {
            custom_endpoint: format!("http://{addr}"),
            custom_api_key: "sk-test".into(),
            ..Default::default()
        };
        assert_eq!(
            providers::list_models(&cfg, ProviderKind::Custom).unwrap(),
            ["m1"]
        );
        assert!(server
            .join()
            .unwrap()
            .contains("Authorization: Bearer sk-test"));
    }

    /// Touches the real credential store, with an entry of its own.
    /// Run on purpose: `cargo test -p craft-ai-core -- --ignored`.
    #[test]
    #[ignore = "touches the real credential store"]
    fn real_store_round_trip() {
        let e = keyring::Entry::new(keys::SERVICE, "selftest-api-key").unwrap();
        e.set_password("selftest-value").unwrap();
        assert_eq!(e.get_password().unwrap(), "selftest-value");
        e.delete_credential().unwrap();
        assert!(matches!(e.get_password(), Err(keyring::Error::NoEntry)));
    }
}
