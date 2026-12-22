//! In-app chat dock (CRAFT_SKILLS_AND_CHAT_STANDARD section 3).
//!
//! An app implements [`ChatHost`]; the panel does the rest: preprompt assembly
//! (header, skills, tool catalogue, live status, selection, user extra, each
//! capped), the tool loop (read-only tools run directly, every other tool waits
//! for an "Allow once" / "Deny" card, at most six rounds per message), the cloud
//! banner and first-send confirm, transcripts, and the egui dock.
//!
//! The network call runs on a worker thread through [`Transport`] (default:
//! [`craft_ai_core::chat::chat`]), so the UI never waits on it and tests can
//! script the model.

use craft_ai_core::chat::{
    self as aichat, Cancel, ChatMessage, ChatOutcome, ChatReply, ChatRequest, ToolCall, ToolSpec,
};
use craft_ai_core::{AiError, CraftAiConfig};
use serde_json::{json, Value};
use std::sync::mpsc::{self, Receiver};
use std::sync::Arc;

/// What an app gives the chat.
pub trait ChatHost {
    /// Display name, e.g. "HelmCraft".
    fn app_name(&self) -> String;
    /// Folder name under %LOCALAPPDATA% for transcripts, e.g. "helmcraft".
    fn app_id(&self) -> String;
    /// Bundled skills as (name, markdown). Default: none.
    fn skills(&self) -> Vec<(String, String)> {
        Vec::new()
    }
    fn tools(&self) -> Vec<ToolSpec>;
    /// Live status (part 4 of the preprompt), e.g. the app's status tool.
    fn status(&mut self) -> Value;
    /// What the user has open (part 5). Default: nothing.
    fn selection(&mut self) -> Option<Value> {
        None
    }
    /// Run one tool. `actor` is `chat:<provider>/<model>` for the history.
    fn call_tool(&mut self, name: &str, args: &Value, actor: &str) -> Result<Value, String>;
    /// May this one call run without asking? Default: the tool's own flag.
    /// A tool with several actions ("list" reads, "generate" spends) decides
    /// from the arguments; when in doubt return false.
    fn call_is_read_only(&self, spec: &ToolSpec, _args: &Value) -> bool {
        spec.read_only
    }
    /// What the confirm card says about this call, e.g. that it costs money.
    /// Default: the generic "This tool changes data".
    fn confirm_note(&self, _name: &str, _args: &Value) -> Option<String> {
        None
    }
    /// The same work as [`ChatHost::call_tool`] as a job for a worker thread,
    /// so a slow tool does not freeze the window. Default `None`: the call runs
    /// through `call_tool` on the UI thread.
    fn tool_job(&mut self, _name: &str, _args: &Value, _actor: &str) -> Option<ToolJob> {
        None
    }
}

/// A tool call that may leave the UI thread, see [`ChatHost::tool_job`].
pub type ToolJob = Box<dyn FnOnce() -> Result<Value, String> + Send>;

pub type Transport = Arc<
    dyn Fn(&CraftAiConfig, &ChatRequest, &Cancel) -> Result<ChatOutcome, AiError> + Send + Sync,
>;

/// At most this many tool rounds per user message; then the model must answer.
pub const MAX_ROUNDS: u8 = 6;
const CAP_SKILLS: usize = 40_000;
const CAP_TOOLS: usize = 4_000;
const CAP_STATUS: usize = 4_000;
const CAP_SELECTION: usize = 4_000;
const CAP_EXTRA: usize = 2_000;
const CAP_RESULT: usize = 8_000;
/// Chat context on Ollama (standard section 3.2).
pub const NUM_CTX: u32 = 16_384;

/// One row of the preprompt, shown in "View prompt".
#[derive(Debug, Clone, PartialEq)]
pub struct PromptPart {
    pub title: &'static str,
    pub text: String,
    pub truncated: bool,
}

impl PromptPart {
    pub fn tokens(&self) -> usize {
        self.text.len() / 4
    }
}

/// What the chat window shows.
#[derive(Debug, Clone, PartialEq)]
pub enum Entry {
    User(String),
    Assistant(String),
    Tool {
        name: String,
        args: Value,
        result: String,
        ok: bool,
        how: &'static str,
    },
    Error {
        text: String,
        settings: bool,
    },
    Info(String),
}

fn cap(text: String, max: usize) -> (String, bool) {
    if text.len() <= max {
        return (text, false);
    }
    let mut end = max;
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    (format!("{}\n[... truncated ...]", &text[..end]), true)
}

/// First sentence of a tool description, at most 200 bytes. The catalogue is
/// "name + one line" (standard section 3.2); the full text and the schema go
/// through the provider's tool field.
fn one_line(text: &str) -> String {
    let line = text.lines().next().unwrap_or("").trim();
    let line = line.find(". ").and_then(|i| line.get(..=i)).unwrap_or(line);
    let mut end = line.len().min(200);
    while !line.is_char_boundary(end) {
        end -= 1;
    }
    let short = line.get(..end).unwrap_or("");
    if end < line.len() {
        format!("{short}...")
    } else {
        short.to_string()
    }
}

/// Assemble the preprompt in the standard's order, each part capped.
pub fn assemble_prompt(host: &mut dyn ChatHost, extra: &str, tools_on: bool) -> Vec<PromptPart> {
    let today = chrono::Local::now().format("%Y-%m-%d");
    let header = format!(
        "You are the assistant inside {app}. Today is {today}.\n\
         - Answer from the context below and from tool results.\n\
         - Say when you do not know.\n\
         - Never invent tool names, keys, ids or numbers.\n\
         - Name the tool result you relied on.\n\
         - Changing data requires calling a tool; the user confirms every change.",
        app = host.app_name()
    );
    let mut parts = vec![PromptPart {
        title: "Header",
        text: header,
        truncated: false,
    }];
    let skills: String = host
        .skills()
        .iter()
        .map(|(n, t)| format!("## Skill: {n}\n\n{t}"))
        .collect::<Vec<_>>()
        .join("\n\n");
    if !skills.is_empty() {
        let (text, truncated) = cap(skills, CAP_SKILLS);
        parts.push(PromptPart {
            title: "Skills",
            text,
            truncated,
        });
    }
    if tools_on {
        let list: String = host
            .tools()
            .iter()
            .map(|t| {
                format!(
                    "- {}{}: {}",
                    t.name,
                    if t.read_only { "" } else { " (changes data)" },
                    one_line(&t.description)
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        if !list.is_empty() {
            let (text, truncated) = cap(format!("Tools:\n{list}"), CAP_TOOLS);
            parts.push(PromptPart {
                title: "Tool catalogue",
                text,
                truncated,
            });
        }
    }
    let status = serde_json::to_string(&host.status()).unwrap_or_default();
    let (text, truncated) = cap(format!("Live status (JSON): {status}"), CAP_STATUS);
    parts.push(PromptPart {
        title: "Live status",
        text,
        truncated,
    });
    if let Some(sel) = host.selection() {
        let s = serde_json::to_string(&sel).unwrap_or_default();
        let (text, truncated) = cap(format!("Open in the window (JSON): {s}"), CAP_SELECTION);
        parts.push(PromptPart {
            title: "Selection",
            text,
            truncated,
        });
    }
    if !extra.trim().is_empty() {
        let (text, truncated) = cap(extra.trim().to_string(), CAP_EXTRA);
        parts.push(PromptPart {
            title: "User instructions",
            text,
            truncated,
        });
    }
    parts
}

/// Result channel, the call, and how it was approved ("auto", "allowed").
type RunningTool = (Receiver<Result<Value, String>>, ToolCall, &'static str);

pub struct ChatPanel {
    pub open: bool,
    /// The provider pill or an error's Settings button was clicked; the host
    /// opens its LLM settings page and clears this.
    pub settings_requested: bool,
    pub tools_on: bool,
    pub save_transcripts: bool,
    pub user_extra: String,
    pub lang_de: bool,
    input: String,
    entries: Vec<Entry>,
    history: Vec<ChatMessage>,
    prompt: Vec<PromptPart>,
    specs: Vec<ToolSpec>,
    worker: Option<(Receiver<Result<ChatOutcome, String>>, Cancel)>,
    /// A tool running on a worker thread, see [`ChatHost::tool_job`].
    running: Option<RunningTool>,
    queue: Vec<ToolCall>,
    confirm: Option<ToolCall>,
    rounds: u8,
    cloud_ok: bool,
    cloud_pending: Option<String>,
    last_user: Option<String>,
    config: CraftAiConfig,
    transport: Transport,
    show_prompt: bool,
    last_tokens: usize,
}

impl Default for ChatPanel {
    fn default() -> Self {
        Self::new()
    }
}

impl ChatPanel {
    pub fn new() -> Self {
        let t: Transport = Arc::new(aichat::chat);
        Self::with_transport(t)
    }

    pub fn with_transport(transport: Transport) -> Self {
        ChatPanel {
            open: false,
            settings_requested: false,
            tools_on: true,
            save_transcripts: true,
            user_extra: String::new(),
            lang_de: false,
            input: String::new(),
            entries: Vec::new(),
            history: Vec::new(),
            prompt: Vec::new(),
            specs: Vec::new(),
            worker: None,
            running: None,
            queue: Vec::new(),
            confirm: None,
            rounds: 0,
            cloud_ok: false,
            cloud_pending: None,
            last_user: None,
            config: CraftAiConfig::load(),
            transport,
            show_prompt: false,
            last_tokens: 0,
        }
    }

    /// Use this config instead of `~/.craft/ai_config.json` (tests, embedding).
    pub fn set_config(&mut self, config: CraftAiConfig) {
        self.config = config;
    }

    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    pub fn busy(&self) -> bool {
        self.worker.is_some() || self.running.is_some()
    }

    /// Name of the tool running on a worker thread, if any.
    pub fn running_tool(&self) -> Option<&str> {
        self.running.as_ref().map(|(_, c, _)| c.name.as_str())
    }

    pub fn awaiting_confirm(&self) -> Option<&ToolCall> {
        self.confirm.as_ref()
    }

    pub fn awaiting_cloud_confirm(&self) -> bool {
        self.cloud_pending.is_some()
    }

    pub fn prompt_parts(&self) -> &[PromptPart] {
        &self.prompt
    }

    fn t<'a>(&self, de: &'a str, en: &'a str) -> &'a str {
        if self.lang_de {
            de
        } else {
            en
        }
    }

    fn actor(&self) -> String {
        format!("chat:{}", aichat::label(&self.config))
    }

    /// Send one user message. Re-reads the LLM config (Settings may have changed
    /// it); refuses without a model; asks once before the first cloud send.
    pub fn send(&mut self, host: &mut dyn ChatHost, text: &str) {
        let text = text.trim().to_string();
        if text.is_empty() || self.busy() || self.confirm.is_some() {
            return;
        }
        // File is truth (LLM provider standard 5.1): pick up Settings changes.
        if self.config_from_file() {
            self.config = CraftAiConfig::load();
        }
        if let Err(e) = aichat::endpoint(&self.config) {
            self.entries.push(Entry::Error {
                text: e.to_string(),
                settings: true,
            });
            return;
        }
        if !aichat::is_local(&self.config) && !self.cloud_ok {
            self.cloud_pending = Some(text);
            return;
        }
        self.start(host, text);
    }

    /// Tests set the config directly; the app reads the shared file.
    fn config_from_file(&self) -> bool {
        !cfg!(test)
    }

    /// The user agreed that this chat may send app data to the cloud provider.
    pub fn confirm_cloud(&mut self, host: &mut dyn ChatHost) {
        self.cloud_ok = true;
        if let Some(text) = self.cloud_pending.take() {
            self.start(host, text);
        }
    }

    pub fn decline_cloud(&mut self) {
        self.cloud_pending = None;
    }

    fn start(&mut self, host: &mut dyn ChatHost, text: String) {
        self.entries.push(Entry::User(text.clone()));
        self.transcript(host, "user", &text, None);
        self.history.push(ChatMessage::user(text.clone()));
        self.last_user = Some(text);
        self.rounds = 0;
        self.specs = if self.tools_on {
            host.tools()
        } else {
            Vec::new()
        };
        self.prompt = assemble_prompt(host, &self.user_extra, self.tools_on);
        self.spawn(false);
    }

    fn spawn(&mut self, final_round: bool) {
        let system: String = self
            .prompt
            .iter()
            .map(|p| p.text.as_str())
            .collect::<Vec<_>>()
            .join("\n\n");
        let mut messages = vec![ChatMessage::system(system)];
        messages.extend(self.history.iter().cloned());
        if final_round {
            messages.push(ChatMessage::user(
                "Tool limit reached. Answer now from the results above.",
            ));
        }
        let req = ChatRequest {
            messages,
            tools: if final_round {
                Vec::new()
            } else {
                self.specs.clone()
            },
            max_tokens: 1024,
            num_ctx: Some(NUM_CTX),
        };
        self.last_tokens = req
            .messages
            .iter()
            .map(|m| m.content.len() / 4)
            .sum::<usize>();
        let (tx, rx) = mpsc::channel();
        let cancel = Cancel::new();
        let c2 = cancel.clone();
        let cfg = self.config.clone();
        let transport = self.transport.clone();
        std::thread::spawn(move || {
            let r = transport(&cfg, &req, &c2).map_err(|e| e.to_string());
            let _ = tx.send(r);
        });
        self.worker = Some((rx, cancel));
    }

    /// Pick up a finished model call. Call every frame (the dock does).
    pub fn poll(&mut self, host: &mut dyn ChatHost) {
        if let Some((rx, _, _)) = &self.running {
            match rx.try_recv() {
                Ok(r) => self.tool_done(host, r),
                Err(mpsc::TryRecvError::Disconnected) => {
                    self.tool_done(host, Err("the tool stopped without a result".into()));
                }
                Err(mpsc::TryRecvError::Empty) => {}
            }
            return;
        }
        let Some((rx, _)) = &self.worker else {
            return;
        };
        let Ok(result) = rx.try_recv() else {
            return;
        };
        self.worker = None;
        self.handle(host, result);
    }

    /// Wait for the running call (tests and headless use).
    pub fn wait(&mut self, host: &mut dyn ChatHost) {
        loop {
            if let Some((rx, _, _)) = &self.running {
                let r = rx
                    .recv()
                    .unwrap_or_else(|_| Err("the tool stopped without a result".into()));
                self.tool_done(host, r);
                continue;
            }
            let Some((rx, _)) = &self.worker else {
                break;
            };
            match rx.recv_timeout(std::time::Duration::from_secs(30)) {
                Ok(r) => {
                    self.worker = None;
                    self.handle(host, r);
                }
                Err(_) => {
                    self.worker = None;
                    self.entries.push(Entry::Error {
                        text: "no reply".into(),
                        settings: false,
                    });
                }
            }
        }
    }

    fn handle(&mut self, host: &mut dyn ChatHost, result: Result<ChatOutcome, String>) {
        match result {
            Ok(out) => match out.reply {
                ChatReply::Text(text) => {
                    self.transcript(host, "assistant", &text, None);
                    self.history.push(ChatMessage::assistant(text.clone()));
                    self.entries.push(Entry::Assistant(text));
                }
                ChatReply::ToolCalls { text, calls } => {
                    if !text.trim().is_empty() {
                        self.entries.push(Entry::Assistant(text.clone()));
                    }
                    self.history
                        .push(ChatMessage::assistant_calls(text, calls.clone()));
                    self.queue = calls;
                    self.run_queue(host);
                }
            },
            Err(e) => self.entries.push(Entry::Error {
                settings: e.contains("Settings") || e.contains("API key"),
                text: e,
            }),
        }
    }

    fn run_queue(&mut self, host: &mut dyn ChatHost) {
        while !self.queue.is_empty() {
            let call = self.queue[0].clone();
            let spec = self.specs.iter().find(|s| s.name == call.name).cloned();
            match spec {
                None => {
                    self.queue.remove(0);
                    self.finish_call(
                        host,
                        &call,
                        Err(format!("unknown tool {}", call.name)),
                        "refused",
                    );
                }
                Some(s) if host.call_is_read_only(&s, &call.arguments) => {
                    self.queue.remove(0);
                    if self.run_call(host, call, "auto") {
                        return;
                    }
                }
                Some(_) => {
                    self.confirm = Some(call);
                    return;
                }
            }
        }
        self.rounds += 1;
        self.spawn(self.rounds >= MAX_ROUNDS);
    }

    /// Run one approved call. True when it went to a worker thread; the queue
    /// then continues from [`ChatPanel::poll`].
    fn run_call(&mut self, host: &mut dyn ChatHost, call: ToolCall, how: &'static str) -> bool {
        let actor = self.actor();
        if let Some(job) = host.tool_job(&call.name, &call.arguments, &actor) {
            let (tx, rx) = mpsc::channel();
            std::thread::spawn(move || {
                let _ = tx.send(job());
            });
            self.running = Some((rx, call, how));
            return true;
        }
        let r = host.call_tool(&call.name, &call.arguments, &actor);
        self.finish_call(host, &call, r, how);
        false
    }

    fn tool_done(&mut self, host: &mut dyn ChatHost, r: Result<Value, String>) {
        if let Some((_, call, how)) = self.running.take() {
            self.finish_call(host, &call, r, how);
            self.run_queue(host);
        }
    }

    fn finish_call(
        &mut self,
        host: &mut dyn ChatHost,
        call: &ToolCall,
        r: Result<Value, String>,
        how: &'static str,
    ) {
        let (ok, text) = match r {
            Ok(v) => (true, serde_json::to_string(&v).unwrap_or_default()),
            Err(e) => (false, json!({ "error": e }).to_string()),
        };
        let (text, _) = cap(text, CAP_RESULT);
        self.transcript(host, "tool", &text, Some(&call.name));
        self.history
            .push(ChatMessage::tool_result(call, text.clone()));
        self.entries.push(Entry::Tool {
            name: call.name.clone(),
            args: call.arguments.clone(),
            result: text,
            ok,
            how,
        });
    }

    /// "Allow once" on the confirm card.
    pub fn allow(&mut self, host: &mut dyn ChatHost) {
        if let Some(call) = self.confirm.take() {
            self.queue.retain(|c| c.id != call.id);
            if !self.run_call(host, call, "allowed") {
                self.run_queue(host);
            }
        }
    }

    /// "Deny" on the confirm card: nothing runs, the model is told so.
    pub fn deny(&mut self, host: &mut dyn ChatHost) {
        if let Some(call) = self.confirm.take() {
            self.queue.retain(|c| c.id != call.id);
            self.finish_call(
                host,
                &call,
                Err("the user denied this call".into()),
                "denied",
            );
            self.run_queue(host);
        }
    }

    /// Esc / Cancel: stop the running call (kills curl), drop pending tools. A
    /// tool already running on a worker thread cannot be stopped; the chat stops
    /// waiting for it and says so.
    pub fn cancel(&mut self) {
        if let Some((_, c)) = self.worker.take() {
            c.cancel();
            self.entries
                .push(Entry::Info(self.t("Abgebrochen.", "Cancelled.").into()));
        }
        // Every call the model made needs a result in the history: the OpenAI and
        // Anthropic APIs refuse the next message when one is missing.
        if let Some((_, call, _)) = self.running.take() {
            self.entries.push(Entry::Info(format!(
                "{} {}",
                call.name,
                self.t(
                    "läuft im Hintergrund zu Ende; das Ergebnis wird nicht mehr verwendet.",
                    "keeps running in the background; its result is no longer used."
                )
            )));
            self.history.push(ChatMessage::tool_result(
                &call,
                json!({ "error": "the user stopped waiting; the tool may still finish" })
                    .to_string(),
            ));
        }
        // The call on the confirm card is still at the head of the queue.
        self.confirm = None;
        for call in std::mem::take(&mut self.queue) {
            self.history.push(ChatMessage::tool_result(
                &call,
                json!({ "error": "cancelled by the user, not run" }).to_string(),
            ));
        }
    }

    pub fn clear(&mut self) {
        self.cancel();
        self.entries.clear();
        self.history.clear();
        self.prompt.clear();
        self.last_user = None;
    }

    fn retry(&mut self, host: &mut dyn ChatHost) {
        if let Some(text) = self.last_user.clone() {
            // Drop the failed turn so the model sees it once.
            if let Some(pos) = self
                .history
                .iter()
                .rposition(|m| m.role == aichat::Role::User && m.content == text)
            {
                self.history.truncate(pos);
            }
            self.send(host, &text);
        }
    }

    fn transcript(&self, host: &dyn ChatHost, role: &str, text: &str, tool: Option<&str>) {
        if !self.save_transcripts || cfg!(test) {
            return;
        }
        let Some(base) = std::env::var_os("LOCALAPPDATA").map(std::path::PathBuf::from) else {
            return;
        };
        let dir = base.join(host.app_id()).join("chat");
        if std::fs::create_dir_all(&dir).is_err() {
            return;
        }
        let now = chrono::Local::now();
        let line = json!({
            "ts": now.to_rfc3339(),
            "role": role,
            "tool": tool,
            "model": aichat::label(&self.config),
            "text": text,
        });
        let path = dir.join(format!("{}.jsonl", now.format("%Y-%m-%d")));
        if let Ok(mut f) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
        {
            use std::io::Write;
            let _ = writeln!(f, "{line}");
        }
    }

    /// Draw the dock as a right panel with the standard's width guardrail.
    /// Call from the app's frame before its central panel.
    pub fn dock(&mut self, ui: &mut egui::Ui, host: &mut dyn ChatHost) {
        if !self.open {
            return;
        }
        egui::Panel::right("craft_chat_dock")
            .default_size(360.0)
            .min_size(280.0)
            .max_size(480.0)
            .resizable(true)
            .show(ui, |ui| {
                ui.style_mut().wrap_mode = Some(egui::TextWrapMode::Wrap);
                self.ui(ui, host);
            });
    }

    /// The chat contents (header, banner, messages, cards, input).
    pub fn ui(&mut self, ui: &mut egui::Ui, host: &mut dyn ChatHost) {
        self.poll(host);
        if self.busy() {
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_millis(100));
        }
        let weak = ui.visuals().weak_text_color();
        let err = ui.visuals().error_fg_color;
        let warn = ui.visuals().warn_fg_color;

        // Header: provider pill, meter, prompt, tools, clear.
        ui.horizontal_wrapped(|ui| {
            let model = self.config.model.trim();
            let pill = if model.is_empty() {
                self.t("kein Modell - Einstellungen", "no model - Settings")
                    .to_string()
            } else {
                aichat::label(&self.config)
            };
            if ui
                .button(pill)
                .on_hover_text(self.t("LLM-Einstellungen öffnen", "Open LLM settings"))
                .clicked()
            {
                self.settings_requested = true;
            }
            ui.label(
                egui::RichText::new(format!("~{} / {} tok", self.last_tokens, NUM_CTX)).color(weak),
            );
        });
        ui.horizontal_wrapped(|ui| {
            if ui.button(self.t("Prompt ansehen", "View prompt")).clicked() {
                self.show_prompt = !self.show_prompt;
            }
            let tools_label = self.t("Werkzeuge", "Tools");
            ui.checkbox(&mut self.tools_on, tools_label);
            if ui.button(self.t("Leeren", "Clear")).clicked() {
                self.clear();
            }
        });
        if !aichat::is_local(&self.config) {
            ui.label(
                egui::RichText::new(format!(
                    "{} {}",
                    self.t(
                        "Dieser Chat sendet App-Daten an",
                        "This chat sends app data to"
                    ),
                    self.config.provider
                ))
                .color(warn)
                .strong(),
            );
        }
        ui.separator();

        let input_h = 92.0;
        let list_h = (ui.available_height() - input_h).max(80.0);
        let mut retry = false;
        let mut open_settings = false;
        egui::ScrollArea::vertical()
            .max_height(list_h)
            .auto_shrink([false, false])
            .stick_to_bottom(true)
            .show(ui, |ui| {
                if self.entries.is_empty() {
                    ui.label(
                        egui::RichText::new(self.t(
                            "Fragen Sie nach den Daten dieser App. Änderungen laufen nur nach Ihrer Bestätigung.",
                            "Ask about this app's data. Changes only run after you confirm them.",
                        ))
                        .color(weak),
                    );
                }
                for (i, e) in self.entries.iter().enumerate() {
                    match e {
                        Entry::User(t) => {
                            ui.label(egui::RichText::new(self.t("Sie", "You")).strong());
                            ui.label(t);
                        }
                        Entry::Assistant(t) => {
                            ui.label(egui::RichText::new(host_name_cache(&self.config)).strong());
                            text_with_code(ui, t);
                        }
                        Entry::Tool { name, args, result, ok, how } => {
                            let head = format!("{} {name} ({how})", if *ok { "tool" } else { "tool failed" });
                            egui::CollapsingHeader::new(egui::RichText::new(head).monospace())
                                .id_salt(("chat_tool", i))
                                .show(ui, |ui| {
                                    ui.label(egui::RichText::new(args.to_string()).monospace().color(weak));
                                    ui.label(egui::RichText::new(result).monospace());
                                });
                        }
                        Entry::Error { text, settings } => {
                            ui.label(egui::RichText::new(text).color(err));
                            ui.horizontal(|ui| {
                                if ui.button(self.t("Wiederholen", "Retry")).clicked() {
                                    retry = true;
                                }
                                if *settings && ui.button(self.t("Einstellungen", "Settings")).clicked() {
                                    open_settings = true;
                                }
                            });
                        }
                        Entry::Info(t) => {
                            ui.label(egui::RichText::new(t).color(weak).italics());
                        }
                    }
                    ui.add_space(6.0);
                }
                if self.busy() {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        let text = match self.running_tool() {
                            Some(tool) => format!("{tool}: {}", self.t("läuft... (Esc wartet nicht länger)", "running... (Esc stops waiting)")),
                            None => self.t("denkt nach... (Esc bricht ab)", "thinking... (Esc cancels)").to_string(),
                        };
                        ui.label(egui::RichText::new(text).color(weak));
                    });
                }
            });
        if open_settings {
            self.settings_requested = true;
        }
        if retry {
            self.retry(host);
        }

        // Confirm cards.
        if let Some(call) = self.confirm.clone() {
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.label(
                    egui::RichText::new(format!("{} {}?", self.t("Ausführen:", "Run"), call.name))
                        .strong()
                        .color(warn),
                );
                ui.label(egui::RichText::new(call.arguments.to_string()).monospace());
                match host.confirm_note(&call.name, &call.arguments) {
                    Some(note) => ui.label(egui::RichText::new(note).strong().color(warn)),
                    None => ui.label(
                        egui::RichText::new(
                            self.t("Dieses Werkzeug ändert Daten.", "This tool changes data."),
                        )
                        .color(weak),
                    ),
                };
                ui.horizontal(|ui| {
                    if ui.button(self.t("Einmal erlauben", "Allow once")).clicked() {
                        self.allow(host);
                    }
                    if ui.button(self.t("Ablehnen", "Deny")).clicked() {
                        self.deny(host);
                    }
                });
            });
        }
        if self.cloud_pending.is_some() {
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.label(
                    egui::RichText::new(format!(
                        "{} {}?",
                        self.t(
                            "App-Daten an den Cloud-Anbieter senden:",
                            "Send app data to the cloud provider"
                        ),
                        self.config.provider
                    ))
                    .strong()
                    .color(warn),
                );
                ui.horizontal(|ui| {
                    if ui.button(self.t("Senden", "Send")).clicked() {
                        self.confirm_cloud(host);
                    }
                    if ui.button(self.t("Abbrechen", "Cancel")).clicked() {
                        self.decline_cloud();
                    }
                });
            });
        }

        // Input: Send on the right, the text box takes the rest.
        let mut send = false;
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Max), |ui| {
            let can = !self.busy() && self.confirm.is_none();
            if ui
                .add_enabled(can, egui::Button::new(self.t("Senden", "Send")))
                .clicked()
            {
                send = true;
            }
            let hint = self.t(
                "Frage stellen (Enter sendet, Shift+Enter neue Zeile)",
                "Ask (Enter sends, Shift+Enter new line)",
            );
            let resp = ui.add(
                egui::TextEdit::multiline(&mut self.input)
                    .desired_rows(2)
                    .desired_width(ui.available_width())
                    .hint_text(hint),
            );
            if resp.has_focus() {
                let enter = ui.input(|i| i.key_pressed(egui::Key::Enter) && !i.modifiers.shift);
                if enter {
                    send = true;
                    // The Enter already went into the text; drop it.
                    if self.input.ends_with('\n') {
                        self.input.pop();
                    }
                }
            }
        });
        if ui.input(|i| i.key_pressed(egui::Key::Escape)) && self.busy() {
            self.cancel();
        }
        if send {
            let text = std::mem::take(&mut self.input);
            self.send(host, &text);
        }

        if self.show_prompt {
            let mut open = true;
            let parts = self.prompt.clone();
            egui::Window::new(self.t("Gesendeter Prompt", "Prompt sent"))
                .open(&mut open)
                .default_size([560.0, 480.0])
                .show(ui.ctx(), |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        if parts.is_empty() {
                            ui.label("-");
                        }
                        for p in &parts {
                            ui.label(
                                egui::RichText::new(format!(
                                    "{}  ~{} tok{}",
                                    p.title,
                                    p.tokens(),
                                    if p.truncated { "  (truncated)" } else { "" }
                                ))
                                .strong(),
                            );
                            ui.label(egui::RichText::new(&p.text).monospace());
                            ui.separator();
                        }
                    });
                });
            self.show_prompt = open;
        }
    }
}

fn host_name_cache(cfg: &CraftAiConfig) -> String {
    aichat::label(cfg)
}

/// Plain text with fenced code blocks in monospace (standard section 3.7, v1).
fn text_with_code(ui: &mut egui::Ui, text: &str) {
    let mut in_code = false;
    let mut buf = String::new();
    let flush = |ui: &mut egui::Ui, buf: &mut String, code: bool| {
        if buf.trim().is_empty() {
            buf.clear();
            return;
        }
        if code {
            egui::Frame::group(ui.style()).show(ui, |ui| {
                ui.label(egui::RichText::new(buf.trim_end()).monospace());
                if ui.small_button("Copy").clicked() {
                    ui.ctx().copy_text(buf.trim_end().to_string());
                }
            });
        } else {
            ui.label(buf.trim());
        }
        buf.clear();
    };
    for line in text.lines() {
        if line.trim_start().starts_with("```") {
            flush(ui, &mut buf, in_code);
            in_code = !in_code;
            continue;
        }
        buf.push_str(line);
        buf.push('\n');
    }
    flush(ui, &mut buf, in_code);
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::panic, clippy::expect_used)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    struct Host {
        calls: Vec<(String, String)>,
    }

    impl ChatHost for Host {
        fn app_name(&self) -> String {
            "TaskCraft".into()
        }
        fn app_id(&self) -> String {
            "taskcraft-test".into()
        }
        fn skills(&self) -> Vec<(String, String)> {
            vec![(
                "workflow".into(),
                "Issues move To do -> Doing -> Done.".into(),
            )]
        }
        fn tools(&self) -> Vec<ToolSpec> {
            vec![
                ToolSpec {
                    name: "task_get".into(),
                    description: "Read one issue".into(),
                    input_schema: json!({"type": "object"}),
                    read_only: true,
                },
                ToolSpec {
                    name: "task_move".into(),
                    description: "Move an issue".into(),
                    input_schema: json!({"type": "object"}),
                    read_only: false,
                },
            ]
        }
        fn status(&mut self) -> Value {
            json!({"open": 12})
        }
        fn call_tool(&mut self, name: &str, _args: &Value, actor: &str) -> Result<Value, String> {
            self.calls.push((name.into(), actor.into()));
            Ok(json!({"ok": true, "key": "BC-5", "blocked_by": ["BC-4", "BC-6"]}))
        }
    }

    /// A model that answers from a script, one reply per call.
    fn scripted(replies: Vec<ChatReply>) -> (Transport, Arc<Mutex<Vec<ChatRequest>>>) {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let seen2 = seen.clone();
        let queue = Arc::new(Mutex::new(replies));
        let t: Transport = Arc::new(move |_cfg, req, _c| {
            seen2.lock().unwrap().push(req.clone());
            let mut q = queue.lock().unwrap();
            if q.is_empty() {
                return Err(AiError::EmptyResponse);
            }
            Ok(ChatOutcome {
                reply: q.remove(0),
                prompt_tokens: None,
                completion_tokens: None,
            })
        });
        (t, seen)
    }

    fn local() -> CraftAiConfig {
        CraftAiConfig {
            provider: "ollama".into(),
            model: "gemma4:12b".into(),
            ..CraftAiConfig::default()
        }
    }

    fn call(name: &str) -> ToolCall {
        ToolCall {
            id: format!("id_{name}"),
            name: name.into(),
            arguments: json!({"key": "BC-5"}),
        }
    }

    #[test]
    fn read_only_tool_runs_directly_and_the_answer_follows() {
        let (t, seen) = scripted(vec![
            ChatReply::ToolCalls {
                text: String::new(),
                calls: vec![call("task_get")],
            },
            ChatReply::Text("BC-5 waits for BC-4 and BC-6.".into()),
        ]);
        let mut p = ChatPanel::with_transport(t);
        p.set_config(local());
        let mut h = Host { calls: Vec::new() };
        p.send(&mut h, "Why is BC-5 blocked?");
        p.wait(&mut h);
        assert_eq!(
            h.calls,
            vec![("task_get".into(), "chat:ollama/gemma4:12b".into())]
        );
        assert!(matches!(p.entries().last(), Some(Entry::Assistant(t)) if t.contains("BC-4")));
        let reqs = seen.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        assert!(reqs[0].messages[0].content.contains("Skill: workflow"));
        assert!(reqs[0].messages[0]
            .content
            .contains("task_move (changes data)"));
        assert_eq!(reqs[1].messages.last().unwrap().role, aichat::Role::Tool);
    }

    #[test]
    fn writing_tool_waits_for_allow_and_deny_changes_nothing() {
        let (t, _) = scripted(vec![
            ChatReply::ToolCalls {
                text: String::new(),
                calls: vec![call("task_move")],
            },
            ChatReply::Text("Moved.".into()),
            ChatReply::ToolCalls {
                text: String::new(),
                calls: vec![call("task_move")],
            },
            ChatReply::Text("Not moved.".into()),
        ]);
        let mut p = ChatPanel::with_transport(t);
        p.set_config(local());
        let mut h = Host { calls: Vec::new() };
        p.send(&mut h, "Move BC-5 to done");
        p.wait(&mut h);
        assert_eq!(
            p.awaiting_confirm().map(|c| c.name.as_str()),
            Some("task_move")
        );
        assert!(h.calls.is_empty(), "nothing runs before Allow");
        p.allow(&mut h);
        p.wait(&mut h);
        assert_eq!(h.calls.len(), 1);
        p.send(&mut h, "Move it back");
        p.wait(&mut h);
        p.deny(&mut h);
        p.wait(&mut h);
        assert_eq!(h.calls.len(), 1, "Deny runs nothing");
        assert!(p
            .entries()
            .iter()
            .any(|e| matches!(e, Entry::Tool { how: "denied", .. })));
    }

    /// One tool with a reading and a writing action, run on a worker thread.
    struct ActionHost;

    impl ChatHost for ActionHost {
        fn app_name(&self) -> String {
            "SplatCraft".into()
        }
        fn app_id(&self) -> String {
            "splatcraft-test".into()
        }
        fn tools(&self) -> Vec<ToolSpec> {
            vec![ToolSpec {
                name: "worlds".into(),
                description: "Worlds. A second sentence with details.".into(),
                input_schema: json!({"type": "object"}),
                read_only: false,
            }]
        }
        fn status(&mut self) -> Value {
            json!({})
        }
        fn call_tool(&mut self, _: &str, _: &Value, _: &str) -> Result<Value, String> {
            Err("must run as a job".into())
        }
        fn call_is_read_only(&self, _spec: &ToolSpec, args: &Value) -> bool {
            args["action"] == "list"
        }
        fn tool_job(&mut self, _: &str, args: &Value, _: &str) -> Option<ToolJob> {
            let args = args.clone();
            let ui = std::thread::current().id();
            Some(Box::new(move || {
                Ok(json!({"args": args, "off_ui_thread": std::thread::current().id() != ui}))
            }))
        }
    }

    fn action(id: &str, action: &str) -> ToolCall {
        ToolCall {
            id: id.into(),
            name: "worlds".into(),
            arguments: json!({ "action": action }),
        }
    }

    #[test]
    fn the_arguments_decide_what_needs_a_confirm_and_jobs_leave_the_ui_thread() {
        let (t, seen) = scripted(vec![
            ChatReply::ToolCalls {
                text: String::new(),
                calls: vec![action("a", "list"), action("b", "generate")],
            },
            ChatReply::Text("done".into()),
        ]);
        let mut p = ChatPanel::with_transport(t);
        p.set_config(local());
        let mut h = ActionHost;
        p.send(&mut h, "go");
        p.wait(&mut h);
        assert_eq!(
            p.awaiting_confirm().map(|c| c.id.as_str()),
            Some("b"),
            "list ran by itself, generate waits"
        );
        assert!(p.entries().iter().any(
            |e| matches!(e, Entry::Tool { how: "auto", ok: true, result, .. } if result.contains("\"off_ui_thread\":true"))
        ));
        p.allow(&mut h);
        p.wait(&mut h);
        assert!(p.entries().iter().any(|e| matches!(
            e,
            Entry::Tool {
                how: "allowed",
                ok: true,
                ..
            }
        )));
        let system = seen.lock().unwrap()[0].messages[0].content.clone();
        assert!(system.contains("- worlds (changes data): Worlds."));
        assert!(!system.contains("second sentence"));
    }

    #[test]
    fn cancel_leaves_no_tool_call_without_a_result() {
        let (t, seen) = scripted(vec![
            ChatReply::ToolCalls {
                text: String::new(),
                calls: vec![action("a", "generate"), action("b", "generate")],
            },
            ChatReply::Text("ok".into()),
        ]);
        let mut p = ChatPanel::with_transport(t);
        p.set_config(local());
        let mut h = ActionHost;
        p.send(&mut h, "go");
        p.wait(&mut h);
        assert!(p.awaiting_confirm().is_some());
        p.cancel();
        p.send(&mut h, "never mind");
        p.wait(&mut h);
        let reqs = seen.lock().unwrap();
        let messages = &reqs.last().unwrap().messages;
        for id in ["a", "b"] {
            assert_eq!(
                messages
                    .iter()
                    .filter(|m| m.tool_call_id.as_deref() == Some(id))
                    .count(),
                1,
                "call {id} has exactly one result"
            );
        }
    }

    #[test]
    fn tool_rounds_stop_at_six_then_the_model_must_answer() {
        let mut replies: Vec<ChatReply> = (0..MAX_ROUNDS)
            .map(|_| ChatReply::ToolCalls {
                text: String::new(),
                calls: vec![call("task_get")],
            })
            .collect();
        replies.push(ChatReply::Text("Done looking.".into()));
        let (t, seen) = scripted(replies);
        let mut p = ChatPanel::with_transport(t);
        p.set_config(local());
        let mut h = Host { calls: Vec::new() };
        p.send(&mut h, "loop");
        p.wait(&mut h);
        let reqs = seen.lock().unwrap();
        assert_eq!(reqs.len(), MAX_ROUNDS as usize + 1);
        assert!(
            reqs.last().unwrap().tools.is_empty(),
            "last round has no tools"
        );
    }

    #[test]
    fn no_model_is_an_error_with_settings_and_cloud_needs_one_confirm() {
        let (t, seen) = scripted(vec![ChatReply::Text("hi".into())]);
        let mut p = ChatPanel::with_transport(t);
        p.set_config(CraftAiConfig {
            model: String::new(),
            ..local()
        });
        let mut h = Host { calls: Vec::new() };
        p.send(&mut h, "hello");
        assert!(matches!(
            p.entries().last(),
            Some(Entry::Error { settings: true, .. })
        ));
        assert!(seen.lock().unwrap().is_empty());
        p.set_config(CraftAiConfig {
            provider: "openai".into(),
            model: "gpt-x".into(),
            openai_api_key: "sk-test".into(),
            ..local()
        });
        p.send(&mut h, "hello");
        assert!(p.awaiting_cloud_confirm());
        assert!(
            seen.lock().unwrap().is_empty(),
            "nothing leaves before the confirm"
        );
        p.confirm_cloud(&mut h);
        p.wait(&mut h);
        assert_eq!(seen.lock().unwrap().len(), 1);
    }

    #[test]
    fn prompt_parts_are_capped_and_tools_off_drops_the_catalogue() {
        let mut h = Host { calls: Vec::new() };
        let parts = assemble_prompt(&mut h, &"x".repeat(5_000), false);
        assert!(parts.iter().all(|p| p.title != "Tool catalogue"));
        let extra = parts
            .iter()
            .find(|p| p.title == "User instructions")
            .unwrap();
        assert!(extra.truncated);
        assert!(extra.text.len() < 2_100);
        assert_eq!(parts[0].title, "Header");
    }
}
