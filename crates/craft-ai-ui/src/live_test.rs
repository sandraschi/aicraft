//! Live completion probe & API key storage helpers for `craft-ai-ui`.
//!
//! Uses file-backed `curl` transport (`--data-binary @body -H @hdr`) with RAII
//! temp-file cleanup so API keys never appear in process arguments and long
//! prompts never hit Windows command-line limits (`CRAFT_LLM_PROVIDER_STANDARD.md` §3/§8).

use craft_ai_core::providers::{
    default_endpoint, provider_id, provider_needs_key, resolve_provider,
};
use craft_ai_core::{CraftAiConfig, ProviderKind};
use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempFileGuard {
    path: PathBuf,
}

impl TempFileGuard {
    fn write_temp(prefix: &str, bytes: &[u8]) -> Result<Self, String> {
        let base = std::env::temp_dir().join("craft-ai-ui-tmp");
        std::fs::create_dir_all(&base)
            .map_err(|e| format!("failed to create temp dir: {e}"))?;
        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = base.join(format!("{prefix}-{pid}-{nanos}-{seq}.tmp"));
        std::fs::write(&path, bytes)
            .map_err(|e| format!("failed to write temp file: {e}"))?;
        Ok(Self { path })
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Store a non-empty API key into the appropriate slot of `CraftAiConfig`.
pub fn store_api_key(
    config: &mut CraftAiConfig,
    provider: &str,
    api_key: &str,
) -> Result<String, String> {
    let kind = resolve_provider(provider)
        .ok_or_else(|| format!("unknown provider '{provider}'"))?;
    match kind {
        ProviderKind::Ollama | ProviderKind::LMStudio => {
            Err(format!("{} needs no API key", provider_id(kind)))
        }
        ProviderKind::OpenAi => {
            config.openai_api_key = api_key.to_string();
            Ok("openai".to_string())
        }
        ProviderKind::Anthropic => {
            config.anthropic_api_key = api_key.to_string();
            Ok("anthropic".to_string())
        }
        ProviderKind::DeepSeek => {
            config.deepseek_api_key = api_key.to_string();
            Ok("deepseek".to_string())
        }
        ProviderKind::Meta => {
            config.meta_api_key = api_key.to_string();
            Ok("meta".to_string())
        }
        ProviderKind::OpenRouter => {
            config.openrouter_api_key = api_key.to_string();
            Ok("openrouter".to_string())
        }
        ProviderKind::Custom => {
            config.custom_api_key = api_key.to_string();
            Ok("custom".to_string())
        }
    }
}

/// Resolve completion URL and optional auth header for a provider.
pub fn completion_endpoint(
    config: &CraftAiConfig,
    kind: ProviderKind,
) -> Result<(String, Option<(String, String)>), String> {
    let base = if !config.endpoint_override.trim().is_empty() {
        config.endpoint_override.trim().to_string()
    } else {
        default_endpoint(config, kind)
    };
    let trimmed = base.trim_end_matches('/');
    if trimmed.is_empty() {
        return Err(format!(
            "no endpoint configured for {}",
            provider_id(kind)
        ));
    }

    let key = config
        .get_api_key(kind)
        .filter(|k| !k.trim().is_empty());
    if provider_needs_key(kind) && key.is_none() {
        return Err(format!(
            "no API key configured for {} -- set one in LLM Settings",
            provider_id(kind)
        ));
    }

    match kind {
        ProviderKind::Ollama => Ok((format!("{trimmed}/api/chat"), None)),
        ProviderKind::Anthropic => {
            let url = if trimmed.ends_with("/v1") {
                format!("{trimmed}/messages")
            } else {
                format!("{trimmed}/v1/messages")
            };
            let auth = key.map(|k| ("x-api-key".to_string(), k));
            Ok((url, auth))
        }
        ProviderKind::LMStudio
        | ProviderKind::OpenAi
        | ProviderKind::DeepSeek
        | ProviderKind::Meta
        | ProviderKind::OpenRouter
        | ProviderKind::Custom => {
            let url = if trimmed.ends_with("/v1") || trimmed.ends_with("/compat/v1") {
                format!("{trimmed}/chat/completions")
            } else {
                format!("{trimmed}/v1/chat/completions")
            };
            let auth = key.map(|k| ("Authorization".to_string(), format!("Bearer {k}")));
            Ok((url, auth))
        }
    }
}

/// Build provider-specific chat completion JSON payload (`CRAFT_LLM_PROVIDER_STANDARD.md` §3).
pub fn build_completion_payload(
    kind: ProviderKind,
    model: &str,
    system_prompt: &str,
    messages: &[(String, String)],
) -> Value {
    match kind {
        ProviderKind::Ollama => {
            let mut msgs = Vec::with_capacity(messages.len() + 1);
            if !system_prompt.is_empty() {
                msgs.push(json!({ "role": "system", "content": system_prompt }));
            }
            for (role, content) in messages {
                msgs.push(json!({ "role": role, "content": content }));
            }
            json!({
                "model": model,
                "messages": msgs,
                "stream": false,
                "think": false,
                "options": {
                    "num_ctx": 8192,
                    "num_predict": 512
                }
            })
        }
        ProviderKind::Anthropic => {
            let msgs: Vec<Value> = messages
                .iter()
                .map(|(role, content)| json!({ "role": role, "content": content }))
                .collect();
            json!({
                "model": model,
                "max_tokens": 512,
                "system": system_prompt,
                "messages": msgs
            })
        }
        ProviderKind::LMStudio
        | ProviderKind::OpenAi
        | ProviderKind::DeepSeek
        | ProviderKind::Meta
        | ProviderKind::OpenRouter
        | ProviderKind::Custom => {
            let mut msgs = Vec::with_capacity(messages.len() + 1);
            if !system_prompt.is_empty() {
                msgs.push(json!({ "role": "system", "content": system_prompt }));
            }
            for (role, content) in messages {
                msgs.push(json!({ "role": role, "content": content }));
            }
            json!({
                "model": model,
                "messages": msgs,
                "stream": false
            })
        }
    }
}

/// Parse provider reply text; never invents fallback text on error.
pub fn parse_completion_response(kind: ProviderKind, body: &str) -> Result<String, String> {
    let v: Value = serde_json::from_str(body)
        .map_err(|e| format!("invalid JSON from {}: {e}", provider_id(kind)))?;
    let text = match kind {
        ProviderKind::Ollama => v
            .get("message")
            .and_then(|m| m.get("content"))
            .and_then(Value::as_str)
            .map(str::to_string),
        ProviderKind::Anthropic => v
            .get("content")
            .and_then(Value::as_array)
            .and_then(|arr| {
                arr.iter()
                    .find_map(|block| block.get("text").and_then(Value::as_str))
            })
            .map(str::to_string),
        ProviderKind::LMStudio
        | ProviderKind::OpenAi
        | ProviderKind::DeepSeek
        | ProviderKind::Meta
        | ProviderKind::OpenRouter
        | ProviderKind::Custom => v
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .and_then(|c| c.get("message"))
            .and_then(|m| m.get("content"))
            .and_then(Value::as_str)
            .map(str::to_string),
    };
    match text {
        Some(t) if !t.trim().is_empty() => Ok(t),
        _ => Err(format!("empty reply from {}", provider_id(kind))),
    }
}

/// Run a live completion against the configured provider via file-backed `curl`.
/// Enforces Rule 5 (live validation) and Rule 6 (send-time guard, no fallback).
pub fn complete_live(
    config: &CraftAiConfig,
    system_prompt: &str,
    messages: &[(String, String)],
) -> Result<(String, u128), String> {
    let kind = resolve_provider(&config.provider).ok_or_else(|| {
        format!(
            "unknown provider '{}' -- pick a valid provider in LLM Settings",
            config.provider
        )
    })?;
    let model = config.model.trim();
    if model.is_empty() {
        return Err("no model selected -- pick one in LLM Settings".to_string());
    }

    let (url, auth_header) = completion_endpoint(config, kind)?;
    let payload = build_completion_payload(kind, model, system_prompt, messages);
    let body_bytes =
        serde_json::to_vec(&payload).map_err(|e| format!("failed to encode request: {e}"))?;

    let body_file = TempFileGuard::write_temp("body", &body_bytes)?;
    let mut header_lines = String::from("Content-Type: application/json\n");
    if let Some((h_name, h_val)) = auth_header {
        header_lines.push_str(&format!("{h_name}: {h_val}\n"));
    }
    if kind == ProviderKind::Anthropic {
        header_lines.push_str("anthropic-version: 2023-06-01\n");
    }
    let header_file = TempFileGuard::write_temp("hdr", header_lines.as_bytes())?;

    let started = Instant::now();
    let curl_bin = if cfg!(windows) { "curl.exe" } else { "curl" };
    let output = std::process::Command::new(curl_bin)
        .arg("-sS")
        .arg("--connect-timeout")
        .arg("5")
        .arg("--max-time")
        .arg("90")
        .arg("-X")
        .arg("POST")
        .arg(&url)
        .arg("-H")
        .arg(format!("@{}", header_file.path.display()))
        .arg("--data-binary")
        .arg(format!("@{}", body_file.path.display()))
        .arg("-w")
        .arg("\n%{http_code}")
        .output()
        .map_err(|e| format!("failed to spawn {curl_bin}: {e}"))?;

    let elapsed_ms = started.elapsed().as_millis();
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        let detail = if stderr.is_empty() {
            format!("curl exited with status {}", output.status)
        } else {
            stderr
        };
        return Err(format!("request to {} failed: {detail}", provider_id(kind)));
    }

    let raw_out = String::from_utf8_lossy(&output.stdout);
    let (body_part, code_str) = match raw_out.rsplit_once('\n') {
        Some((b, c)) => (b, c.trim()),
        None => ("", raw_out.trim()),
    };
    let status_code: u16 = code_str.parse().unwrap_or(0);
    if !(200..300).contains(&status_code) {
        let preview: String = body_part.chars().take(240).collect();
        return Err(format!(
            "HTTP {status_code} from {}: {preview}",
            provider_id(kind)
        ));
    }

    let text = parse_completion_response(kind, body_part)?;
    Ok((text, elapsed_ms))
}
