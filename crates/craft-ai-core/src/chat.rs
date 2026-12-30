//! Multi-turn chat with tool calls (CRAFT_SKILLS_AND_CHAT_STANDARD section 5).
//!
//! Rules this module keeps, unlike the older [`crate::CraftAiClient::complete`]:
//! - **Errors are errors.** Unreachable server, HTTP error, unparsable or empty
//!   reply each return `Err`; no text is ever invented.
//! - **No model, no call.** An empty model is refused with a pointer to Settings
//!   (LLM provider standard section 5 rule 6); there is no fallback model.
//! - **Nothing secret or long on the command line.** The request body goes to curl
//!   as `--data-binary @file`, the headers (with the API key) as `-H @file`. Both
//!   files live in a per-user temp folder and are deleted on every path.
//! - **Cancellable.** [`Cancel`] kills the curl child within one poll (50 ms).
//! - Three wire families: OpenAI-compatible (OpenAI, LM Studio, DeepSeek, Meta,
//!   OpenRouter, custom), Anthropic Messages, Ollama `/api/chat` (`stream:false`,
//!   `think:false`, `options.num_ctx`).

use crate::{providers, AiError, CraftAiConfig, ProviderKind};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Tool name for `Role::Tool` messages (Ollama wants it).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_name: Option<String>,
}

impl ChatMessage {
    pub fn system(text: impl Into<String>) -> Self {
        Self::plain(Role::System, text)
    }
    pub fn user(text: impl Into<String>) -> Self {
        Self::plain(Role::User, text)
    }
    pub fn assistant(text: impl Into<String>) -> Self {
        Self::plain(Role::Assistant, text)
    }
    pub fn assistant_calls(text: impl Into<String>, calls: Vec<ToolCall>) -> Self {
        ChatMessage {
            tool_calls: calls,
            ..Self::plain(Role::Assistant, text)
        }
    }
    pub fn tool_result(call: &ToolCall, result: impl Into<String>) -> Self {
        ChatMessage {
            tool_call_id: Some(call.id.clone()),
            tool_name: Some(call.name.clone()),
            ..Self::plain(Role::Tool, result)
        }
    }
    fn plain(role: Role, text: impl Into<String>) -> Self {
        ChatMessage {
            role,
            content: text.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
            tool_name: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
    /// Read-only tools may run without asking; everything else needs a confirm.
    pub read_only: bool,
}

impl ToolSpec {
    /// From an MCP tool object (`name`, `description`, `inputSchema`,
    /// `annotations.readOnlyHint`). A tool without the hint is NOT read-only.
    pub fn from_mcp(t: &Value) -> Option<ToolSpec> {
        Some(ToolSpec {
            name: t.get("name")?.as_str()?.to_string(),
            description: t
                .get("description")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            input_schema: t
                .get("inputSchema")
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}})),
            read_only: t
                .pointer("/annotations/readOnlyHint")
                .and_then(Value::as_bool)
                .unwrap_or(false),
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChatRequest {
    pub messages: Vec<ChatMessage>,
    pub tools: Vec<ToolSpec>,
    pub max_tokens: u32,
    /// Ollama context; chat uses 16384 (standard section 3.2). Ignored elsewhere.
    pub num_ctx: Option<u32>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ChatReply {
    Text(String),
    /// The model asked for tools; `text` is any prose it sent alongside.
    ToolCalls {
        text: String,
        calls: Vec<ToolCall>,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct ChatOutcome {
    pub reply: ChatReply,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
}

/// Cancel flag shared between the UI and the worker thread.
#[derive(Debug, Clone, Default)]
pub struct Cancel(Arc<AtomicBool>);

impl Cancel {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn cancel(&self) {
        self.0.store(true, Ordering::SeqCst);
    }
    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }
}

/// The three wire formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    OpenAi,
    Anthropic,
    Ollama,
}

pub fn family(kind: ProviderKind) -> Family {
    match kind {
        ProviderKind::Anthropic => Family::Anthropic,
        ProviderKind::Ollama => Family::Ollama,
        _ => Family::OpenAi,
    }
}

/// Is the provider on this machine (no app data leaves it)?
pub fn is_local(config: &CraftAiConfig) -> bool {
    let kind = providers::resolve_provider(&config.provider).unwrap_or(ProviderKind::Ollama);
    match kind {
        ProviderKind::Ollama | ProviderKind::LMStudio => true,
        ProviderKind::Custom => {
            let ep = providers::default_endpoint(config, kind);
            ep.contains("127.0.0.1") || ep.contains("localhost") || ep.contains("[::1]")
        }
        _ => false,
    }
}

/// `provider/model` for history actors and the chat header, e.g. `ollama/gemma4:12b`.
pub fn label(config: &CraftAiConfig) -> String {
    let kind = providers::resolve_provider(&config.provider).unwrap_or(ProviderKind::Ollama);
    format!("{}/{}", providers::provider_id(kind), config.model.trim())
}

/// Request body for one family. Pure; unit-tested on recorded shapes.
pub fn build_body(family: Family, model: &str, req: &ChatRequest) -> Value {
    match family {
        Family::OpenAi => {
            let messages: Vec<Value> = req.messages.iter().map(openai_message).collect();
            let mut body = json!({
                "model": model,
                "messages": messages,
                "max_tokens": req.max_tokens,
                "stream": false,
            });
            if !req.tools.is_empty() {
                body["tools"] = Value::Array(
                    req.tools
                        .iter()
                        .map(|t| {
                            json!({"type": "function", "function": {
                                "name": t.name, "description": t.description,
                                "parameters": t.input_schema}})
                        })
                        .collect(),
                );
            }
            body
        }
        Family::Ollama => {
            let messages: Vec<Value> = req.messages.iter().map(ollama_message).collect();
            let mut body = json!({
                "model": model,
                "messages": messages,
                "stream": false,
                "think": false,
                "options": {"num_ctx": req.num_ctx.unwrap_or(16384), "num_predict": req.max_tokens},
            });
            if !req.tools.is_empty() {
                body["tools"] = Value::Array(
                    req.tools
                        .iter()
                        .map(|t| {
                            json!({"type": "function", "function": {
                                "name": t.name, "description": t.description,
                                "parameters": t.input_schema}})
                        })
                        .collect(),
                );
            }
            body
        }
        Family::Anthropic => {
            let system: Vec<&str> = req
                .messages
                .iter()
                .filter(|m| m.role == Role::System)
                .map(|m| m.content.as_str())
                .collect();
            let mut messages: Vec<Value> = Vec::new();
            for m in req.messages.iter().filter(|m| m.role != Role::System) {
                let (role, content) = anthropic_message(m);
                // Consecutive tool results belong in one user turn.
                if let Some(last) = messages.last_mut() {
                    if last["role"] == role && m.role == Role::Tool {
                        if let (Some(arr), Value::Array(more)) =
                            (last["content"].as_array_mut(), content.clone())
                        {
                            arr.extend(more);
                            continue;
                        }
                    }
                }
                messages.push(json!({"role": role, "content": content}));
            }
            let mut body = json!({
                "model": model,
                "max_tokens": req.max_tokens,
                "messages": messages,
            });
            if !system.is_empty() {
                body["system"] = Value::String(system.join("\n\n"));
            }
            if !req.tools.is_empty() {
                body["tools"] = Value::Array(
                    req.tools
                        .iter()
                        .map(|t| {
                            json!({"name": t.name, "description": t.description,
                                   "input_schema": t.input_schema})
                        })
                        .collect(),
                );
            }
            body
        }
    }
}

fn role_str(r: Role) -> &'static str {
    match r {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}

fn openai_message(m: &ChatMessage) -> Value {
    let mut v = json!({"role": role_str(m.role), "content": m.content});
    if !m.tool_calls.is_empty() {
        v["tool_calls"] = Value::Array(
            m.tool_calls
                .iter()
                .map(|c| {
                    json!({"id": c.id, "type": "function", "function": {
                        "name": c.name, "arguments": c.arguments.to_string()}})
                })
                .collect(),
        );
    }
    if let Some(id) = &m.tool_call_id {
        v["tool_call_id"] = Value::String(id.clone());
    }
    v
}

fn ollama_message(m: &ChatMessage) -> Value {
    let mut v = json!({"role": role_str(m.role), "content": m.content});
    if !m.tool_calls.is_empty() {
        v["tool_calls"] = Value::Array(
            m.tool_calls
                .iter()
                .map(|c| json!({"function": {"name": c.name, "arguments": c.arguments}}))
                .collect(),
        );
    }
    if let Some(name) = &m.tool_name {
        v["tool_name"] = Value::String(name.clone());
    }
    v
}

fn anthropic_message(m: &ChatMessage) -> (&'static str, Value) {
    match m.role {
        Role::Tool => (
            "user",
            json!([{"type": "tool_result",
                    "tool_use_id": m.tool_call_id.clone().unwrap_or_default(),
                    "content": m.content}]),
        ),
        Role::Assistant if !m.tool_calls.is_empty() => {
            let mut blocks = Vec::new();
            if !m.content.trim().is_empty() {
                blocks.push(json!({"type": "text", "text": m.content}));
            }
            for c in &m.tool_calls {
                blocks.push(json!({"type": "tool_use", "id": c.id, "name": c.name,
                                   "input": c.arguments}));
            }
            ("assistant", Value::Array(blocks))
        }
        Role::Assistant => ("assistant", Value::String(m.content.clone())),
        _ => ("user", Value::String(m.content.clone())),
    }
}

/// Parse one reply body. Pure; unit-tested on recorded replies. An empty reply
/// (no text, no tool calls) is an error, never a made-up answer.
pub fn parse_reply(family: Family, body: &str) -> Result<ChatOutcome, AiError> {
    let v: Value = serde_json::from_str(body)?;
    if let Some(err) = v.get("error") {
        let msg = err
            .get("message")
            .and_then(Value::as_str)
            .map(str::to_string)
            .unwrap_or_else(|| err.to_string());
        return Err(AiError::Api(msg));
    }
    let (text, calls, pt, ct) = match family {
        Family::OpenAi => {
            let msg = v
                .pointer("/choices/0/message")
                .ok_or_else(|| AiError::Api("reply has no choices[0].message".into()))?;
            let text = msg
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let calls = msg
                .get("tool_calls")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .enumerate()
                        .filter_map(|(i, c)| {
                            let f = c.get("function")?;
                            let raw = f.get("arguments");
                            let arguments = match raw {
                                Some(Value::String(s)) => {
                                    serde_json::from_str(s).unwrap_or(json!({}))
                                }
                                Some(other) => other.clone(),
                                None => json!({}),
                            };
                            Some(ToolCall {
                                id: c
                                    .get("id")
                                    .and_then(Value::as_str)
                                    .map(str::to_string)
                                    .unwrap_or_else(|| format!("call_{i}")),
                                name: f.get("name")?.as_str()?.to_string(),
                                arguments,
                            })
                        })
                        .collect()
                })
                .unwrap_or_default();
            (
                text,
                calls,
                v.pointer("/usage/prompt_tokens").and_then(Value::as_u64),
                v.pointer("/usage/completion_tokens")
                    .and_then(Value::as_u64),
            )
        }
        Family::Ollama => {
            let msg = v
                .get("message")
                .ok_or_else(|| AiError::Api("reply has no message".into()))?;
            let text = msg
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let calls = msg
                .get("tool_calls")
                .and_then(Value::as_array)
                .map(|a| {
                    a.iter()
                        .enumerate()
                        .filter_map(|(i, c)| {
                            let f = c.get("function")?;
                            Some(ToolCall {
                                id: format!("call_{i}"),
                                name: f.get("name")?.as_str()?.to_string(),
                                arguments: f.get("arguments").cloned().unwrap_or(json!({})),
                            })
                        })
                        .collect()
                })
                .unwrap_or_default();
            (
                text,
                calls,
                v.get("prompt_eval_count").and_then(Value::as_u64),
                v.get("eval_count").and_then(Value::as_u64),
            )
        }
        Family::Anthropic => {
            let blocks = v
                .get("content")
                .and_then(Value::as_array)
                .ok_or_else(|| AiError::Api("reply has no content blocks".into()))?;
            let mut text = String::new();
            let mut calls = Vec::new();
            for b in blocks {
                match b.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        text.push_str(b.get("text").and_then(Value::as_str).unwrap_or(""))
                    }
                    Some("tool_use") => {
                        if let (Some(id), Some(name)) = (
                            b.get("id").and_then(Value::as_str),
                            b.get("name").and_then(Value::as_str),
                        ) {
                            calls.push(ToolCall {
                                id: id.to_string(),
                                name: name.to_string(),
                                arguments: b.get("input").cloned().unwrap_or(json!({})),
                            });
                        }
                    }
                    _ => {}
                }
            }
            (
                text,
                calls,
                v.pointer("/usage/input_tokens").and_then(Value::as_u64),
                v.pointer("/usage/output_tokens").and_then(Value::as_u64),
            )
        }
    };
    let text = strip_think(&text);
    let reply = if !calls.is_empty() {
        ChatReply::ToolCalls { text, calls }
    } else if text.trim().is_empty() {
        return Err(AiError::EmptyResponse);
    } else {
        ChatReply::Text(text)
    };
    Ok(ChatOutcome {
        reply,
        prompt_tokens: pt,
        completion_tokens: ct,
    })
}

/// Drop a leading `<think>...</think>` block some local models still emit.
fn strip_think(text: &str) -> String {
    let t = text.trim_start();
    if let Some(rest) = t.strip_prefix("<think>") {
        if let Some(end) = rest.find("</think>") {
            return rest[end + "</think>".len()..].trim_start().to_string();
        }
    }
    text.to_string()
}

/// URL and headers for the configured provider. Fails on a cloud provider
/// without a key, and on an empty model.
pub fn endpoint(config: &CraftAiConfig) -> Result<(Family, String, Vec<String>, String), AiError> {
    let model = config.model.trim().to_string();
    if model.is_empty() {
        return Err(AiError::Config(
            "no model selected: pick one in Settings (LLM & Chat)".into(),
        ));
    }
    let kind = providers::resolve_provider(&config.provider)
        .ok_or_else(|| AiError::Config(format!("unknown provider {:?}", config.provider)))?;
    let fam = family(kind);
    let base = providers::default_endpoint(config, kind)
        .trim_end_matches('/')
        .to_string();
    let key = config.get_api_key(kind).filter(|k| !k.trim().is_empty());
    if providers::provider_needs_key(kind) && key.is_none() {
        return Err(AiError::Config(format!(
            "{} needs an API key: add it in Settings",
            providers::provider_label(kind)
        )));
    }
    let mut headers = vec!["Content-Type: application/json".to_string()];
    let url = match fam {
        Family::Ollama => format!("{base}/api/chat"),
        Family::Anthropic => {
            if let Some(k) = &key {
                headers.push(format!("x-api-key: {k}"));
            }
            headers.push("anthropic-version: 2023-06-01".into());
            format!("{base}/v1/messages")
        }
        Family::OpenAi => {
            if let Some(k) = &key {
                headers.push(format!("Authorization: Bearer {k}"));
            }
            // Bases that already end in a version path (OpenRouter, Meta) and
            // DeepSeek (no /v1 on its chat route) take /chat/completions directly.
            if base.ends_with("/v1") || kind == ProviderKind::DeepSeek {
                format!("{base}/chat/completions")
            } else {
                format!("{base}/v1/chat/completions")
            }
        }
    };
    Ok((fam, url, headers, model))
}

/// curl arguments. Body and headers are file references only, so neither the
/// request nor the key shows up in the process list or hits the 32,767
/// character command-line limit.
pub fn curl_args(url: &str, body_file: &Path, header_file: &Path, max_secs: u32) -> Vec<String> {
    vec![
        "-sS".into(),
        "--connect-timeout".into(),
        "5".into(),
        "--max-time".into(),
        max_secs.to_string(),
        "-X".into(),
        "POST".into(),
        "-H".into(),
        format!("@{}", header_file.display()),
        "--data-binary".into(),
        format!("@{}", body_file.display()),
        "-w".into(),
        "\n%{http_code}".into(),
        url.into(),
    ]
}

/// Deletes the request files on every path (success, error, cancel).
struct TempFiles(Vec<PathBuf>);

impl Drop for TempFiles {
    fn drop(&mut self) {
        for p in &self.0 {
            let _ = std::fs::remove_file(p);
        }
    }
}

fn temp_dir() -> PathBuf {
    let base = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    base.join("craft-ai").join("tmp")
}

static SEQ: AtomicU64 = AtomicU64::new(0);

/// One chat round: send the history (and tools), get text or tool calls back.
/// Blocking; run it on a worker thread. Never returns invented text.
pub fn chat(
    config: &CraftAiConfig,
    req: &ChatRequest,
    cancel: &Cancel,
) -> Result<ChatOutcome, AiError> {
    let (fam, url, headers, model) = endpoint(config)?;
    let body = build_body(fam, &model, req);
    let dir = temp_dir();
    std::fs::create_dir_all(&dir).map_err(|e| AiError::Process(format!("temp folder: {e}")))?;
    let stem = format!(
        "chat-{}-{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::SeqCst)
    );
    let body_file = dir.join(format!("{stem}.json"));
    let header_file = dir.join(format!("{stem}.headers"));
    let _guard = TempFiles(vec![body_file.clone(), header_file.clone()]);
    std::fs::write(&body_file, serde_json::to_vec(&body)?)
        .map_err(|e| AiError::Process(format!("request file: {e}")))?;
    std::fs::write(&header_file, headers.join("\n"))
        .map_err(|e| AiError::Process(format!("header file: {e}")))?;

    let curl = if cfg!(windows) { "curl.exe" } else { "curl" };
    let mut child = crate::process::quiet_command(curl)
        .args(curl_args(&url, &body_file, &header_file, 180))
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|e| AiError::Process(format!("cannot start curl: {e}")))?;
    let started = Instant::now();
    loop {
        if cancel.is_cancelled() {
            let _ = child.kill();
            let _ = child.wait();
            return Err(AiError::Process("cancelled".into()));
        }
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) => std::thread::sleep(Duration::from_millis(50)),
            Err(e) => return Err(AiError::Process(e.to_string())),
        }
        if started.elapsed() > Duration::from_secs(200) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(AiError::Process("no reply within 200 s".into()));
        }
    }
    let out = child
        .wait_with_output()
        .map_err(|e| AiError::Process(e.to_string()))?;
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(AiError::Process(format!(
            "curl failed (server unreachable?): {}",
            err.trim()
        )));
    }
    let (body_text, code) = match stdout.rsplit_once('\n') {
        Some((b, c)) => (b.to_string(), c.trim().parse::<u16>().unwrap_or(0)),
        None => (stdout.clone(), 0),
    };
    if !(200..300).contains(&code) {
        let excerpt: String = body_text.chars().take(400).collect();
        return Err(AiError::Api(format!("HTTP {code}: {excerpt}")));
    }
    parse_reply(fam, &body_text)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic, clippy::expect_used)]
mod tests {
    use super::*;

    fn tool() -> ToolSpec {
        ToolSpec {
            name: "task_get".into(),
            description: "Read one issue".into(),
            input_schema: json!({"type": "object", "properties": {"key": {"type": "string"}}}),
            read_only: true,
        }
    }

    fn history() -> ChatRequest {
        let call = ToolCall {
            id: "call_7".into(),
            name: "task_get".into(),
            arguments: json!({"key": "BC-5"}),
        };
        ChatRequest {
            messages: vec![
                ChatMessage::system("You help with TaskCraft."),
                ChatMessage::user("Why is BC-5 blocked?"),
                ChatMessage::assistant_calls("", vec![call.clone()]),
                ChatMessage::tool_result(&call, r#"{"blocked_by":["BC-4"]}"#),
            ],
            tools: vec![tool()],
            max_tokens: 1024,
            num_ctx: Some(16384),
        }
    }

    #[test]
    fn openai_body_carries_tools_and_the_tool_round() {
        let b = build_body(Family::OpenAi, "gpt-x", &history());
        assert_eq!(b["stream"], json!(false));
        assert!(
            b.get("options").is_none(),
            "OpenAI endpoints get no options field"
        );
        assert_eq!(b["tools"][0]["function"]["name"], json!("task_get"));
        assert_eq!(b["messages"][2]["tool_calls"][0]["id"], json!("call_7"));
        assert_eq!(
            b["messages"][2]["tool_calls"][0]["function"]["arguments"],
            json!(r#"{"key":"BC-5"}"#),
            "OpenAI wants arguments as a JSON string"
        );
        assert_eq!(b["messages"][3]["role"], json!("tool"));
        assert_eq!(b["messages"][3]["tool_call_id"], json!("call_7"));
    }

    #[test]
    fn ollama_body_has_stream_think_and_context() {
        let b = build_body(Family::Ollama, "gemma4:12b", &history());
        assert_eq!(b["stream"], json!(false));
        assert_eq!(b["think"], json!(false));
        assert_eq!(b["options"]["num_ctx"], json!(16384));
        assert_eq!(
            b["messages"][2]["tool_calls"][0]["function"]["arguments"],
            json!({"key": "BC-5"}),
            "Ollama wants arguments as an object"
        );
        assert_eq!(b["messages"][3]["tool_name"], json!("task_get"));
    }

    #[test]
    fn anthropic_body_moves_system_out_and_tool_results_into_user_blocks() {
        let b = build_body(Family::Anthropic, "claude-x", &history());
        assert_eq!(b["system"], json!("You help with TaskCraft."));
        assert_eq!(b["messages"][0]["role"], json!("user"));
        assert_eq!(b["messages"][1]["content"][0]["type"], json!("tool_use"));
        assert_eq!(
            b["messages"][1]["content"][0]["input"],
            json!({"key": "BC-5"})
        );
        assert_eq!(b["messages"][2]["content"][0]["type"], json!("tool_result"));
        assert_eq!(
            b["messages"][2]["content"][0]["tool_use_id"],
            json!("call_7")
        );
        assert_eq!(b["tools"][0]["input_schema"]["type"], json!("object"));
    }

    #[test]
    fn replies_parse_per_family() {
        let oa = r#"{"choices":[{"message":{"content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"task_get","arguments":"{\"key\":\"BC-5\"}"}}]}}],"usage":{"prompt_tokens":120,"completion_tokens":9}}"#;
        let o = parse_reply(Family::OpenAi, oa).unwrap();
        assert_eq!(o.prompt_tokens, Some(120));
        match o.reply {
            ChatReply::ToolCalls { calls, .. } => {
                assert_eq!(calls[0].name, "task_get");
                assert_eq!(calls[0].arguments, json!({"key": "BC-5"}));
            }
            other => panic!("{other:?}"),
        }
        let ol = r#"{"message":{"role":"assistant","content":"<think>x</think>BC-5 waits for BC-4."},"prompt_eval_count":50,"eval_count":7}"#;
        assert_eq!(
            parse_reply(Family::Ollama, ol).unwrap().reply,
            ChatReply::Text("BC-5 waits for BC-4.".into())
        );
        let an = r#"{"content":[{"type":"text","text":"Checking."},{"type":"tool_use","id":"tu1","name":"task_get","input":{"key":"BC-5"}}],"usage":{"input_tokens":80,"output_tokens":12}}"#;
        match parse_reply(Family::Anthropic, an).unwrap().reply {
            ChatReply::ToolCalls { text, calls } => {
                assert_eq!(text, "Checking.");
                assert_eq!(calls[0].id, "tu1");
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn errors_are_errors_never_text() {
        assert!(matches!(
            parse_reply(Family::Ollama, r#"{"message":{"content":"  "}}"#),
            Err(AiError::EmptyResponse)
        ));
        assert!(matches!(
            parse_reply(Family::OpenAi, r#"{"error":{"message":"model not found"}}"#),
            Err(AiError::Api(m)) if m.contains("model not found")
        ));
        assert!(parse_reply(Family::OpenAi, "<html>502</html>").is_err());
        let cfg = CraftAiConfig {
            provider: "ollama".into(),
            model: "".into(),
            ..CraftAiConfig::default()
        };
        let e = chat(&cfg, &history(), &Cancel::new()).unwrap_err();
        assert!(e.to_string().contains("Settings"), "{e}");
    }

    #[test]
    fn cloud_without_key_is_refused_before_any_call() {
        let cfg = CraftAiConfig {
            provider: "openai".into(),
            model: "gpt-x".into(),
            openai_api_key: String::new(),
            ..CraftAiConfig::default()
        };
        if std::env::var("OPENAI_API_KEY").is_err() {
            let e = endpoint(&cfg).unwrap_err();
            assert!(e.to_string().contains("API key"), "{e}");
        }
    }

    #[test]
    fn key_and_body_never_reach_the_command_line() {
        let cfg = CraftAiConfig {
            provider: "anthropic".into(),
            model: "claude-x".into(),
            anthropic_api_key: "sk-ant-SECRET".into(),
            ..CraftAiConfig::default()
        };
        let (_, url, headers, _) = endpoint(&cfg).unwrap();
        assert!(headers.iter().any(|h| h.contains("sk-ant-SECRET")));
        let big = "x".repeat(60_000);
        let args = curl_args(&url, Path::new("C:/t/b.json"), Path::new("C:/t/h.txt"), 180);
        let joined = args.join(" ");
        assert!(!joined.contains("SECRET"));
        assert!(!joined.contains(&big));
        assert!(joined.len() < 400, "{joined}");
        assert!(args.contains(&"@C:/t/b.json".to_string()) || joined.contains("@C:"));
    }

    #[test]
    fn mcp_tools_become_specs_and_unflagged_tools_are_writers() {
        let t = json!({"name": "x_get", "description": "d",
                       "inputSchema": {"type": "object"},
                       "annotations": {"readOnlyHint": true}});
        assert!(ToolSpec::from_mcp(&t).unwrap().read_only);
        let w = json!({"name": "x_set", "inputSchema": {"type": "object"}});
        assert!(!ToolSpec::from_mcp(&w).unwrap().read_only);
    }

    /// Live check against local servers: `CRAFT_AI_LIVE=1 cargo test -p craft-ai-core live -- --ignored`.
    #[test]
    #[ignore]
    fn live_tool_call_round_trip() {
        if std::env::var("CRAFT_AI_LIVE").is_err() {
            return;
        }
        let ask = |provider: &str, model: &str| {
            let cfg = CraftAiConfig {
                provider: provider.into(),
                model: model.into(),
                ..CraftAiConfig::default()
            };
            let mut req = ChatRequest {
                messages: vec![
                    ChatMessage::system("Answer from tool results only. Use the tool."),
                    ChatMessage::user("Why is issue BC-5 blocked?"),
                ],
                tools: vec![tool()],
                max_tokens: 400,
                num_ctx: Some(8192),
            };
            let first = chat(&cfg, &req, &Cancel::new()).unwrap();
            let ChatReply::ToolCalls { calls, .. } = first.reply else {
                panic!("{provider}: expected a tool call, got {:?}", first.reply);
            };
            assert_eq!(calls[0].name, "task_get");
            req.messages
                .push(ChatMessage::assistant_calls("", calls.clone()));
            req.messages.push(ChatMessage::tool_result(
                &calls[0],
                r#"{"key":"BC-5","blocked_by":["BC-4","BC-6"]}"#,
            ));
            let second = chat(&cfg, &req, &Cancel::new()).unwrap();
            let ChatReply::Text(t) = second.reply else {
                panic!("{provider}: expected text");
            };
            assert!(t.contains("BC-4") && t.contains("BC-6"), "{provider}: {t}");
            eprintln!("{provider}/{model}: {t}");
        };
        ask("ollama", "gemma4:12b");
        ask("lmstudio", "google/gemma-4-e4b");
    }

    #[test]
    fn locality_and_label() {
        let local = CraftAiConfig {
            provider: "ollama".into(),
            model: "gemma4:12b".into(),
            ..CraftAiConfig::default()
        };
        assert!(is_local(&local));
        assert_eq!(label(&local), "ollama/gemma4:12b");
        let cloud = CraftAiConfig {
            provider: "openai".into(),
            ..local
        };
        assert!(!is_local(&cloud));
    }
}
