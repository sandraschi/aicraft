//! API keys: where they live and how they reach curl.
//!
//! Keys are kept in the system's credential store (Windows Credential Manager,
//! macOS Keychain, Secret Service on Linux) under the service `craft-ai`, one
//! entry per provider (`openai-api-key`, ...), shared by every craft app like
//! the config file is. `~/.craft/ai_config.json` no longer receives them.
//!
//! Lookup order: a key in the loaded config (set in memory, or left in an older
//! file as plain text), then the provider's environment variable, then the
//! store. [`crate::CraftAiConfig::save`] moves keys it finds in the config into
//! the store.

use crate::{AiError, ProviderKind};
use std::io::Write;
use std::process::{Command, Output, Stdio};

/// Credential store service name, the same for every craft app.
pub const SERVICE: &str = "craft-ai";

/// Providers that can have a key.
pub const KEYED: [ProviderKind; 6] = [
    ProviderKind::OpenAi,
    ProviderKind::Anthropic,
    ProviderKind::DeepSeek,
    ProviderKind::Meta,
    ProviderKind::OpenRouter,
    ProviderKind::Custom,
];

/// Where a key comes from. Never carries the value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeySource {
    /// In the loaded config: plain text in `ai_config.json`, or set in memory.
    Config,
    /// The provider's environment variable.
    Env,
    /// The system's credential store.
    Store,
}

/// Environment variable for a provider's key.
#[must_use]
pub fn env_var(kind: ProviderKind) -> Option<&'static str> {
    match kind {
        ProviderKind::Ollama | ProviderKind::LMStudio => None,
        ProviderKind::OpenAi => Some("OPENAI_API_KEY"),
        ProviderKind::Anthropic => Some("ANTHROPIC_API_KEY"),
        ProviderKind::DeepSeek => Some("DEEPSEEK_API_KEY"),
        ProviderKind::Meta => Some("META_API_KEY"),
        ProviderKind::OpenRouter => Some("OPENROUTER_API_KEY"),
        ProviderKind::Custom => Some("CUSTOM_API_KEY"),
    }
}

/// Credential store entry for a provider.
pub(crate) fn entry(kind: ProviderKind) -> String {
    format!("{}-api-key", crate::provider_id(kind))
}

pub(crate) trait KeyStore {
    fn get(&self, entry: &str) -> Result<Option<String>, String>;
    fn set(&self, entry: &str, value: &str) -> Result<(), String>;
    /// True when something was removed.
    fn delete(&self, entry: &str) -> Result<bool, String>;
}

/// The system's store. Unit tests of this crate never touch it.
pub(crate) struct OsStore;

#[cfg(not(any(test, target_arch = "wasm32")))]
impl KeyStore for OsStore {
    fn get(&self, entry: &str) -> Result<Option<String>, String> {
        let e = keyring::Entry::new(SERVICE, entry).map_err(|e| e.to_string())?;
        match e.get_password() {
            Ok(v) => Ok(Some(v)),
            Err(keyring::Error::NoEntry) => Ok(None),
            Err(e) => Err(e.to_string()),
        }
    }

    fn set(&self, entry: &str, value: &str) -> Result<(), String> {
        keyring::Entry::new(SERVICE, entry)
            .and_then(|e| e.set_password(value))
            .map_err(|e| e.to_string())
    }

    fn delete(&self, entry: &str) -> Result<bool, String> {
        let e = keyring::Entry::new(SERVICE, entry).map_err(|e| e.to_string())?;
        match e.delete_credential() {
            Ok(()) => Ok(true),
            Err(keyring::Error::NoEntry) => Ok(false),
            Err(e) => Err(e.to_string()),
        }
    }
}

#[cfg(any(test, target_arch = "wasm32"))]
impl KeyStore for OsStore {
    fn get(&self, _: &str) -> Result<Option<String>, String> {
        Ok(None)
    }
    fn set(&self, _: &str, _: &str) -> Result<(), String> {
        Err("no credential store here".into())
    }
    fn delete(&self, _: &str) -> Result<bool, String> {
        Ok(false)
    }
}

/// Trimmed key, or why it cannot be one. The message never contains the value.
pub(crate) fn clean(key: &str) -> Result<&str, AiError> {
    let key = key.trim();
    if key.len() > 4096 || key.chars().any(char::is_control) {
        return Err(AiError::Config(
            "the API key is too long or contains a line break (a pasting mistake?)".into(),
        ));
    }
    Ok(key)
}

pub(crate) fn curl() -> Command {
    crate::process::quiet_command(if cfg!(windows) { "curl.exe" } else { "curl" })
}

/// Runs curl with one secret header. curl reads it from its standard input, so
/// the key is not on the command line, where every process could see it.
pub(crate) fn output_with_header(
    mut cmd: Command,
    header: Option<&str>,
) -> std::io::Result<Output> {
    let Some(header) = header else {
        return cmd.output();
    };
    let mut child = cmd
        .arg("-H")
        .arg("@-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    if let Some(mut stdin) = child.stdin.take() {
        // A curl that exits early closes the pipe; its exit code tells more.
        let _ = writeln!(stdin, "{header}");
    }
    child.wait_with_output()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::sync::Mutex;

    #[derive(Default)]
    pub(crate) struct MemStore(pub(crate) Mutex<HashMap<String, String>>);

    impl KeyStore for MemStore {
        fn get(&self, entry: &str) -> Result<Option<String>, String> {
            Ok(self
                .0
                .lock()
                .map_err(|e| e.to_string())?
                .get(entry)
                .cloned())
        }
        fn set(&self, entry: &str, value: &str) -> Result<(), String> {
            let mut map = self.0.lock().map_err(|e| e.to_string())?;
            map.insert(entry.into(), value.into());
            Ok(())
        }
        fn delete(&self, entry: &str) -> Result<bool, String> {
            Ok(self
                .0
                .lock()
                .map_err(|e| e.to_string())?
                .remove(entry)
                .is_some())
        }
    }
}
