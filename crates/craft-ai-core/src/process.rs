//! Starting console programs (curl, nvidia-smi) from window apps.

use std::process::Command;

/// A command that opens no console window. A window app has no console of its
/// own, so Windows would show a black one for every console program it starts.
#[must_use]
pub fn quiet_command(program: &str) -> Command {
    #[allow(unused_mut)] // changed on Windows only
    let mut cmd = Command::new(program);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    cmd
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::path::Path;

    /// Every program is started through `quiet_command`, in both shared crates.
    #[test]
    fn no_other_code_starts_a_program() {
        let needle = concat!("Command", "::new(");
        let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let mut seen = 0;
        for dir in ["craft-ai-core/src", "craft-ai-ui/src"] {
            for entry in std::fs::read_dir(crates.join(dir)).unwrap() {
                let path = entry.unwrap().path();
                if path.extension().is_none_or(|e| e != "rs") || path.ends_with("process.rs") {
                    continue;
                }
                seen += 1;
                let text = std::fs::read_to_string(&path).unwrap();
                assert!(
                    !text.contains(needle),
                    "{} starts a program",
                    path.display()
                );
            }
        }
        assert!(seen > 5, "only {seen} files looked at");
    }
}
