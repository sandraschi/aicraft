//! Shared egui LLM Settings & Telemetry panel (`CRAFT_LLM_PROVIDER_STANDARD.md` §5).
//!
//! Drop-in widget for every Craft desktop app:
//! - Config truth lives in `~/.craft/ai_config.json` (`CraftAiConfig`).
//! - Never auto-picks a model when empty or on provider switch.
//! - Save persists config and switches Ollama VRAM (evict others + warm pick).
//! - Blocking network/VRAM calls run on background threads via `mpsc`,
//!   polled non-blockingly every frame so the UI never freezes.
//! - High-contrast palette for both light and dark modes.

pub mod chat_panel;
pub mod live_test;

pub use chat_panel::{ChatHost, ChatPanel, Entry as ChatEntry, PromptPart, ToolJob};

pub use craft_ai_core;
pub use live_test::{complete_live, store_api_key};

use craft_ai_core::{self as ai, CraftAiConfig, ProviderKind};
use egui::{Color32, RichText};
use std::sync::mpsc::{self, Receiver};

pub enum LlmWorkerMsg {
    ModelsListed(Result<Vec<String>, String>),
    Saved(Result<String, String>),
    TestDone(Result<(String, u128), String>),
    Telemetry {
        vram: Option<(u64, u64)>,
        residents: Vec<ai::ResidentInfo>,
    },
    Evicted(String),
    KeyRemoved(Result<String, String>),
}

/// Where each provider's key comes from (`None`: no key). Never the key.
fn key_sources() -> Vec<(ProviderKind, Option<ai::KeySource>)> {
    let cfg = CraftAiConfig::load();
    ai::keys::KEYED
        .into_iter()
        .map(|k| (k, cfg.key_source(k)))
        .collect()
}

/// Shared egui state for the fleet-standard LLM Settings & Telemetry panel.
pub struct LlmSettingsPanel {
    pub app_slug: String,
    pub provider_pick: String,
    pub model_edit: String,
    pub endpoint_edit: String,
    pub key_openai: String,
    pub key_anthropic: String,
    pub key_deepseek: String,
    pub key_meta: String,
    pub key_openrouter: String,
    pub key_custom: String,
    pub models_cache: Vec<String>,
    pub vram: Option<(u64, u64)>,
    pub residents: Vec<ai::ResidentInfo>,
    pub status_line: String,
    pub status_is_error: bool,
    pub busy_label: Option<String>,
    /// Asked once per load and change, not per frame: the store can be slow.
    key_sources: Vec<(ProviderKind, Option<ai::KeySource>)>,
    rx: Option<Receiver<LlmWorkerMsg>>,
}

/// Alias for callers migrating from per-app `LlmSettingsState`.
pub type LlmSettingsState = LlmSettingsPanel;

impl Default for LlmSettingsPanel {
    fn default() -> Self {
        Self::new("craft")
    }
}

impl LlmSettingsPanel {
    pub fn new(app_slug: impl Into<String>) -> Self {
        let cfg = CraftAiConfig::load();
        let canonical_provider = ai::providers::resolve_provider(&cfg.provider)
            .map(|k| ai::providers::provider_id(k).to_string())
            .unwrap_or_else(|| cfg.provider.clone());
        Self {
            app_slug: app_slug.into(),
            provider_pick: canonical_provider,
            model_edit: cfg.model,
            endpoint_edit: cfg.endpoint_override,
            key_openai: String::new(),
            key_anthropic: String::new(),
            key_deepseek: String::new(),
            key_meta: String::new(),
            key_openrouter: String::new(),
            key_custom: String::new(),
            models_cache: Vec::new(),
            vram: None,
            residents: Vec::new(),
            status_line: String::new(),
            status_is_error: false,
            busy_label: None,
            key_sources: key_sources(),
            rx: None,
        }
    }

    /// Re-read `~/.craft/ai_config.json` into the editable fields (Rule 1).
    pub fn reload_from_file(&mut self) {
        let cfg = CraftAiConfig::load();
        self.provider_pick = ai::providers::resolve_provider(&cfg.provider)
            .map(|k| ai::providers::provider_id(k).to_string())
            .unwrap_or_else(|| cfg.provider.clone());
        self.model_edit = cfg.model;
        self.endpoint_edit = cfg.endpoint_override;
        self.key_sources = key_sources();
        self.status_line = "Reloaded ~/.craft/ai_config.json".to_string();
        self.status_is_error = false;
    }

    /// Switch provider cleanly - clears model and discovered cache (Rule 2: never auto-pick).
    pub fn select_provider(&mut self, next_provider: String) {
        if self.provider_pick != next_provider {
            self.provider_pick = next_provider;
            self.model_edit.clear();
            self.models_cache.clear();
        }
    }

    fn spawn<F>(&mut self, label: &str, f: F)
    where
        F: FnOnce() -> LlmWorkerMsg + Send + 'static,
    {
        if self.busy_label.is_some() {
            return;
        }
        let (tx, rx) = mpsc::channel();
        self.rx = Some(rx);
        self.busy_label = Some(label.to_string());
        self.status_line = format!("{label}...");
        self.status_is_error = false;
        std::thread::spawn(move || {
            let _ = tx.send(f());
        });
    }

    pub fn poll(&mut self, ctx: &egui::Context) {
        if self.busy_label.is_some() {
            ctx.request_repaint();
        }
        let Some(rx) = self.rx.as_ref() else {
            return;
        };
        if let Ok(msg) = rx.try_recv() {
            self.rx = None;
            self.busy_label = None;
            match msg {
                LlmWorkerMsg::ModelsListed(Ok(models)) => {
                    let count = models.len();
                    self.models_cache = models;
                    self.status_line = format!("{count} models available (click one to select)");
                    self.status_is_error = false;
                }
                LlmWorkerMsg::ModelsListed(Err(e)) => {
                    self.models_cache.clear();
                    self.status_line = format!("Model list failed: {e}");
                    self.status_is_error = true;
                }
                LlmWorkerMsg::Saved(Ok(summary)) => {
                    self.key_openai.clear();
                    self.key_anthropic.clear();
                    self.key_deepseek.clear();
                    self.key_meta.clear();
                    self.key_openrouter.clear();
                    self.key_custom.clear();
                    self.key_sources = key_sources();
                    self.status_line = summary;
                    self.status_is_error = false;
                }
                LlmWorkerMsg::Saved(Err(e)) => {
                    self.status_line = format!("Save failed: {e}");
                    self.status_is_error = true;
                }
                LlmWorkerMsg::TestDone(Ok((reply, ms))) => {
                    let short: String = reply.chars().take(160).collect();
                    self.status_line = format!("OK ({ms} ms): {short}");
                    self.status_is_error = false;
                }
                LlmWorkerMsg::TestDone(Err(e)) => {
                    self.status_line = format!("Test failed: {e}");
                    self.status_is_error = true;
                }
                LlmWorkerMsg::Telemetry { vram, residents } => {
                    self.vram = vram;
                    self.residents = residents;
                    self.status_line = "VRAM telemetry refreshed".to_string();
                    self.status_is_error = false;
                }
                LlmWorkerMsg::KeyRemoved(result) => {
                    self.key_sources = key_sources();
                    self.status_is_error = result.is_err();
                    self.status_line = match result {
                        Ok(summary) => summary,
                        Err(e) => format!("Key not removed: {e}"),
                    };
                }
                LlmWorkerMsg::Evicted(summary) => {
                    self.residents.clear();
                    self.status_line = summary;
                    self.status_is_error = false;
                }
            }
        }
    }

    /// Render the full LLM Settings & Telemetry panel using the current egui theme.
    pub fn show(&mut self, ui: &mut egui::Ui) {
        let dark_mode = ui.visuals().dark_mode;
        self.render(ui, dark_mode);
    }

    /// Render with an explicit dark/light mode flag (compatible with `regexcraft`).
    pub fn render(&mut self, ui: &mut egui::Ui, dark_mode: bool) {
        self.poll(ui.ctx());

        let accent_ok = if dark_mode {
            Color32::from_rgb(74, 222, 128)
        } else {
            Color32::from_rgb(21, 128, 61)
        };
        let accent_err = if dark_mode {
            Color32::from_rgb(248, 113, 113)
        } else {
            Color32::from_rgb(185, 28, 28)
        };
        let muted = if dark_mode {
            Color32::from_rgb(148, 163, 184)
        } else {
            Color32::from_rgb(71, 85, 105)
        };

        let file_cfg = CraftAiConfig::load();
        let file_kind = ai::providers::resolve_provider(&file_cfg.provider);
        let active_model_label = if file_cfg.model.trim().is_empty() {
            "(none selected)".to_string()
        } else {
            file_cfg.model.clone()
        };

        ui.heading("LLM Setup & Telemetry");
        ui.label(
            RichText::new(
                "Shared fleet configuration (~/.craft/ai_config.json). Local Ollama / LM Studio or cloud BYOK.",
            )
            .color(muted),
        );
        ui.add_space(4.0);

        ui.horizontal(|ui| {
            ui.label(RichText::new("Active file config:").strong());
            ui.monospace(format!("{} / {}", file_cfg.provider, active_model_label));
            if ui.button("Reload file").clicked() {
                self.reload_from_file();
            }
        });
        if file_kind.is_none() {
            ui.colored_label(
                accent_err,
                "Unknown provider in ~/.craft/ai_config.json -- pick a valid provider below.",
            );
        }

        ui.separator();

        // Provider selector
        ui.horizontal(|ui| {
            let caption = ui.label("Provider:");
            let mut next = self.provider_pick.clone();
            egui::ComboBox::from_id_salt(format!("{}_llm_provider", self.app_slug))
                .selected_text(
                    ai::providers::resolve_provider(&self.provider_pick)
                        .map(ai::providers::provider_label)
                        .unwrap_or("(pick one)"),
                )
                .show_ui(ui, |ui| {
                    for id in ai::providers::PROVIDER_IDS {
                        let label = ai::providers::resolve_provider(id)
                            .map(ai::providers::provider_label)
                            .unwrap_or(*id);
                        ui.selectable_value(&mut next, (*id).to_string(), label);
                    }
                })
                .response
                .labelled_by(caption.id);
            self.select_provider(next);
        });

        let picked_kind = ai::providers::resolve_provider(&self.provider_pick);
        let default_ep = picked_kind
            .map(|k| ai::providers::default_endpoint(&file_cfg, k))
            .unwrap_or_default();

        ui.horizontal(|ui| {
            let caption = ui.label("Endpoint override:");
            ui.text_edit_singleline(&mut self.endpoint_edit)
                .labelled_by(caption.id)
                .on_hover_text(format!(
                    "Leave empty to use default ({})",
                    if default_ep.is_empty() {
                        "(none)"
                    } else {
                        &default_ep
                    }
                ));
        });
        let effective_ep = if self.endpoint_edit.trim().is_empty() {
            default_ep
        } else {
            self.endpoint_edit.trim().to_string()
        };
        ui.label(RichText::new(format!("Effective endpoint: {effective_ep}")).color(muted));

        // Model field + live discovery
        let busy = self.busy_label.is_some();
        ui.horizontal(|ui| {
            let caption = ui.label("Model:");
            ui.text_edit_singleline(&mut self.model_edit)
                .labelled_by(caption.id);
            if ui
                .add_enabled(!busy, egui::Button::new("Refresh models"))
                .clicked()
            {
                let provider = self.provider_pick.clone();
                let endpoint = self.endpoint_edit.trim().to_string();
                self.spawn("Listing models", move || {
                    let mut cfg = CraftAiConfig::load();
                    cfg.provider = provider.clone();
                    if !endpoint.is_empty() {
                        cfg.endpoint_override = endpoint;
                    }
                    let Some(k) = ai::providers::resolve_provider(&provider) else {
                        return LlmWorkerMsg::ModelsListed(Err(format!(
                            "unknown provider '{provider}'"
                        )));
                    };
                    match ai::providers::list_models(&cfg, k) {
                        Ok(models) => LlmWorkerMsg::ModelsListed(Ok(models)),
                        Err(e) => LlmWorkerMsg::ModelsListed(Err(e.to_string())),
                    }
                });
            }
        });

        if !self.models_cache.is_empty() {
            ui.label(
                RichText::new(format!(
                    "Discovered models ({} -- click to pick):",
                    self.models_cache.len()
                ))
                .color(muted),
            );
            egui::ScrollArea::vertical()
                .id_salt(format!("{}_llm_models_scroll", self.app_slug))
                .max_height(130.0)
                .show(ui, |ui| {
                    for m in self.models_cache.clone() {
                        let selected = self.model_edit == m;
                        if ui.selectable_label(selected, &m).clicked() {
                            self.model_edit = m;
                        }
                    }
                });
        }

        ui.separator();

        // Write-only API key slots
        ui.label(
            RichText::new("Cloud / Custom API keys (leave empty to keep stored key):").strong(),
        );
        ui.label(
            RichText::new(
                "Kept in the system's credential store (Windows Credential Manager, macOS Keychain, Secret Service on Linux) for all craft apps. An environment variable such as OPENAI_API_KEY is used first.",
            )
            .color(muted),
        );
        let sources = self.key_sources.clone();
        if sources
            .iter()
            .any(|(_, s)| *s == Some(ai::KeySource::Config))
        {
            ui.colored_label(
                accent_err,
                "ai_config.json still holds a key as plain text, from an older version. Save selection moves it to the credential store.",
            );
        }
        let mut remove = None;
        for (slot, kind, field) in [
            ("openai", ProviderKind::OpenAi, &mut self.key_openai),
            (
                "anthropic",
                ProviderKind::Anthropic,
                &mut self.key_anthropic,
            ),
            ("deepseek", ProviderKind::DeepSeek, &mut self.key_deepseek),
            ("meta", ProviderKind::Meta, &mut self.key_meta),
            (
                "openrouter",
                ProviderKind::OpenRouter,
                &mut self.key_openrouter,
            ),
            ("custom", ProviderKind::Custom, &mut self.key_custom),
        ] {
            let source = sources
                .iter()
                .find(|(k, _)| *k == kind)
                .and_then(|(_, s)| *s);
            ui.horizontal(|ui| {
                let (badge, color) = match source {
                    Some(ai::KeySource::Store) => ("[set]", accent_ok),
                    Some(ai::KeySource::Env) => ("[set by environment]", accent_ok),
                    Some(ai::KeySource::Config) => ("[plain text]", accent_err),
                    None => ("[not set]", muted),
                };
                let caption = ui.label(format!("{slot}:"));
                ui.label(RichText::new(badge).color(color));
                ui.add(egui::TextEdit::singleline(field).password(true))
                    .labelled_by(caption.id);
                let removable =
                    matches!(source, Some(ai::KeySource::Store | ai::KeySource::Config));
                if removable
                    && ui
                        .add_enabled(!busy, egui::Button::new(format!("Remove {slot} key")))
                        .clicked()
                {
                    remove = Some(kind);
                }
            });
        }
        if let Some(kind) = remove {
            self.spawn("Removing key", move || {
                LlmWorkerMsg::KeyRemoved(
                    CraftAiConfig::delete_api_key(kind)
                        .map(|_| format!("Removed the {} key", ai::provider_id(kind)))
                        .map_err(|e| e.to_string()),
                )
            });
        }

        ui.separator();

        // Action row: Save + Test
        ui.horizontal(|ui| {
            if ui
                .add_enabled(!busy, egui::Button::new("Save selection"))
                .on_hover_text(
                    "Writes ~/.craft/ai_config.json and switches Ollama VRAM (evicts other resident models and warms the pick).",
                )
                .clicked()
            {
                let provider = self.provider_pick.clone();
                let model = self.model_edit.trim().to_string();
                let endpoint = self.endpoint_edit.trim().to_string();
                let keys = [
                    ("openai", self.key_openai.trim().to_string()),
                    ("anthropic", self.key_anthropic.trim().to_string()),
                    ("deepseek", self.key_deepseek.trim().to_string()),
                    ("meta", self.key_meta.trim().to_string()),
                    ("openrouter", self.key_openrouter.trim().to_string()),
                    ("custom", self.key_custom.trim().to_string()),
                ];
                self.spawn("Saving LLM config", move || {
                    let Some(kind) = ai::providers::resolve_provider(&provider) else {
                        return LlmWorkerMsg::Saved(Err(format!("unknown provider '{provider}'")));
                    };
                    if model.is_empty() {
                        return LlmWorkerMsg::Saved(Err(
                            "empty model -- pick a model before saving".to_string(),
                        ));
                    }
                    let mut cfg = CraftAiConfig::load();
                    cfg.provider = ai::providers::provider_id(kind).to_string();
                    cfg.model = model.clone();
                    cfg.endpoint_override = endpoint;
                    for (slot, val) in keys {
                        if !val.is_empty() {
                            let _ = store_api_key(&mut cfg, slot, &val);
                        }
                    }
                    if let Err(e) = cfg.save() {
                        return LlmWorkerMsg::Saved(Err(e.to_string()));
                    }
                    if kind == ProviderKind::Ollama {
                        let sw = ai::providers::switch_ollama_model(&cfg, &model);
                        LlmWorkerMsg::Saved(Ok(format!(
                            "Saved {}/{} (VRAM: evicted {}, warmed={})",
                            cfg.provider,
                            cfg.model,
                            sw.evicted.len(),
                            sw.warmed
                        )))
                    } else {
                        LlmWorkerMsg::Saved(Ok(format!("Saved {}/{}", cfg.provider, cfg.model)))
                    }
                });
            }

            if ui
                .add_enabled(!busy, egui::Button::new("Test connection"))
                .on_hover_text("Runs a live short completion against the saved configuration.")
                .clicked()
            {
                self.spawn("Testing connection", move || {
                    let cfg = CraftAiConfig::load();
                    let msgs = vec![("user".to_string(), "Reply with exactly: OK".to_string())];
                    match complete_live(
                        &cfg,
                        "You are a connectivity probe. Reply briefly.",
                        &msgs,
                    ) {
                        Ok(res) => LlmWorkerMsg::TestDone(Ok(res)),
                        Err(e) => LlmWorkerMsg::TestDone(Err(e)),
                    }
                });
            }
        });

        if !self.status_line.is_empty() {
            let color = if self.status_is_error {
                accent_err
            } else {
                accent_ok
            };
            ui.colored_label(color, &self.status_line);
        }

        ui.separator();

        // VRAM & Ollama residents
        ui.heading("Ollama VRAM & Residents");
        ui.horizontal(|ui| {
            if ui
                .add_enabled(!busy, egui::Button::new("Refresh VRAM"))
                .clicked()
            {
                self.spawn("Querying VRAM", move || {
                    let cfg = CraftAiConfig::load();
                    let vram = ai::providers::gpu_vram();
                    let residents = ai::providers::ollama_residents(&cfg);
                    LlmWorkerMsg::Telemetry { vram, residents }
                });
            }
            if ui
                .add_enabled(!busy, egui::Button::new("Evict all Ollama models"))
                .clicked()
            {
                self.spawn("Evicting Ollama models", move || {
                    let cfg = CraftAiConfig::load();
                    let rep = ai::providers::switch_ollama_model(&cfg, "");
                    LlmWorkerMsg::Evicted(format!(
                        "Evicted {} resident model(s)",
                        rep.evicted.len()
                    ))
                });
            }
        });
        if let Some((used, total)) = self.vram {
            ui.label(format!("GPU VRAM: {used} MB / {total} MB"));
        } else {
            ui.label(
                RichText::new("GPU VRAM: click Refresh VRAM to query nvidia-smi").color(muted),
            );
        }
        if self.residents.is_empty() {
            ui.label(RichText::new("Ollama residents: none reported").color(muted));
        } else {
            for r in &self.residents {
                ui.monospace(format!("{} ({} MB VRAM)", r.name, r.size_vram_mb));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::live_test::{build_completion_payload, parse_completion_response};

    #[test]
    fn provider_switch_clears_model_and_cache() {
        let mut panel = LlmSettingsPanel::new("testapp");
        panel.provider_pick = "ollama".to_string();
        panel.model_edit = "gemma4:12b".to_string();
        panel.models_cache = vec!["gemma4:12b".to_string()];

        panel.select_provider("openai".to_string());
        assert_eq!(panel.provider_pick, "openai");
        assert!(panel.model_edit.is_empty());
        assert!(panel.models_cache.is_empty());
    }

    #[test]
    fn store_api_key_handles_local_and_cloud() {
        let mut cfg = CraftAiConfig::default();
        assert!(store_api_key(&mut cfg, "ollama", "abc").is_err());
        assert!(store_api_key(&mut cfg, "lmstudio", "abc").is_err());
        assert!(store_api_key(&mut cfg, "unknown", "abc").is_err());

        assert_eq!(
            store_api_key(&mut cfg, "openai", "sk-1").ok().as_deref(),
            Some("openai")
        );
        assert_eq!(cfg.openai_api_key, "sk-1");
        assert_eq!(
            store_api_key(&mut cfg, "anthropic", "ak-1").ok().as_deref(),
            Some("anthropic")
        );
        assert_eq!(cfg.anthropic_api_key, "ak-1");
        assert_eq!(
            store_api_key(&mut cfg, "custom", "ck-1").ok().as_deref(),
            Some("custom")
        );
        assert_eq!(cfg.custom_api_key, "ck-1");
    }

    #[test]
    fn complete_live_refuses_empty_model_and_unknown_provider() {
        let mut cfg = CraftAiConfig {
            provider: "ollama".to_string(),
            model: "   ".to_string(),
            ..CraftAiConfig::default()
        };
        let err = complete_live(&cfg, "sys", &[("user".to_string(), "hi".to_string())]);
        assert!(err.is_err());

        cfg.provider = "nonexistent".to_string();
        cfg.model = "m".to_string();
        let err2 = complete_live(&cfg, "sys", &[("user".to_string(), "hi".to_string())]);
        assert!(err2.is_err());
    }

    #[test]
    fn payload_rules_for_ollama_and_openai() {
        let msgs = vec![("user".to_string(), "ping".to_string())];
        let ollama = build_completion_payload(ProviderKind::Ollama, "gemma4:12b", "sys", &msgs);
        assert_eq!(ollama["stream"], false);
        assert_eq!(ollama["think"], false);
        assert!(ollama.get("options").is_some());

        let openai = build_completion_payload(ProviderKind::OpenAi, "gpt-4o", "sys", &msgs);
        assert_eq!(openai["stream"], false);
        assert!(openai.get("options").is_none());

        let anth = build_completion_payload(ProviderKind::Anthropic, "claude", "sys", &msgs);
        assert_eq!(anth["system"], "sys");
    }

    #[test]
    fn response_parser_handles_all_families_and_errors() {
        assert_eq!(
            parse_completion_response(ProviderKind::Ollama, r#"{"message":{"content":"OK"}}"#)
                .ok()
                .as_deref(),
            Some("OK")
        );
        assert_eq!(
            parse_completion_response(
                ProviderKind::OpenAi,
                r#"{"choices":[{"message":{"content":"Hi"}}]}"#
            )
            .ok()
            .as_deref(),
            Some("Hi")
        );
        assert_eq!(
            parse_completion_response(
                ProviderKind::Anthropic,
                r#"{"content":[{"type":"text","text":"Hello"}]}"#
            )
            .ok()
            .as_deref(),
            Some("Hello")
        );
        assert!(
            parse_completion_response(ProviderKind::Ollama, r#"{"message":{"content":""}}"#)
                .is_err()
        );
        assert!(parse_completion_response(ProviderKind::OpenAi, "not json").is_err());
    }
}
