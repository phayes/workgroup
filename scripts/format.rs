#!/usr/bin/env rust-script
//! Applies a consistent style to the `.wesl` shader source files in `shaders/`
//! using the wgslfmt formatter.
//! Run `rust-script scripts/format.rs [--check]` from the repository, or use
//! the path to this script when running from another directory.
//!
//! - Without `--check`, the script saves formatting changes to the original files.
//! - With `--check`, it leaves files unchanged and reports an error listing any
//!   files that need formatting.
//!
//! Formatting uses wgslfmt's default style and preserves comment text. If any
//! file has invalid WESL syntax or syntax the formatter cannot handle, the
//! script reports an error before saving any changes.
//!
//! ```cargo
//! [package]
//! edition = "2024"
//!
//! [dependencies]
//! # Fetch the parser and formatter from the same wgsl-analyzer revision
//! # so repeated runs use the same formatting rules.
//! parser = { git = "https://github.com/wgsl-analyzer/wgsl-analyzer", rev = "80733ae34d7b972a45a185df68ca9c2adf5bda5b" }
//! wgsl-formatter = { git = "https://github.com/wgsl-analyzer/wgsl-analyzer", rev = "80733ae34d7b972a45a185df68ca9c2adf5bda5b" }
//! ```

use std::{
    error::Error,
    fs,
    path::{Path, PathBuf},
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn main() -> Result<()> {
    let mut check = false;
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--check" => check = true,
            other => return Err(format!("unknown argument `{other}`; expected --check").into()),
        }
    }

    // Find shaders relative to this script, wherever the command was run.
    let scripts = std::env::var("RUST_SCRIPT_BASE_PATH")
        .map_err(|_| "RUST_SCRIPT_BASE_PATH is not set; run this file with rust-script")?;
    let root = Path::new(&scripts)
        .parent()
        .ok_or("script directory has no parent directory")?
        .to_owned();
    let shaders = root.join("shaders");

    // Collect the proposed changes before saving them.
    let mut changed = Vec::new();
    for path in wesl_files(&shaders)? {
        let source = fs::read_to_string(&path)?;
        let formatted =
            format_wesl(&source).map_err(|error| format!("{}: {error}", path.display()))?;
        if formatted != source {
            changed.push((path, formatted));
        }
    }

    // Show paths relative to the repository in check results and save messages.
    let relative = |path: &Path| path.strip_prefix(&root).unwrap_or(path).display().to_string();
    if check {
        if changed.is_empty() {
            println!("All WESL files in shaders/ are formatted.");
            return Ok(());
        }
        let list = changed.iter().map(|(path, _)| format!("  {}", relative(path))).collect::<Vec<_>>();
        return Err(format!(
            "these WESL files are not formatted; run `rust-script scripts/format.rs`:\n{}",
            list.join("\n")
        )
        .into());
    }
    for (path, formatted) in &changed {
        fs::write(path, formatted)?;
        println!("Formatted {}", relative(path));
    }
    if changed.is_empty() {
        println!("All WESL files in shaders/ are already formatted.");
    }
    Ok(())
}

/// Finds `.wesl` files in this directory and its subdirectories, including
/// shader tests. Returns paths in sorted order and skips files and directories
/// whose names start with a dot.
fn wesl_files(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut files = Vec::new();
    let mut pending = vec![dir.to_owned()];
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(&dir)? {
            let entry = entry?;
            let path = entry.path();
            if entry.file_name().to_string_lossy().starts_with('.') {
                continue;
            }
            if entry.file_type()?.is_dir() {
                pending.push(path);
            } else if path.extension().is_some_and(|ext| ext == "wesl") {
                files.push(path);
            }
        }
    }
    files.sort();
    Ok(files)
}

/// Formats one shader source string. Syntax errors include the line number
/// of the first problem so the author can find it.
fn format_wesl(source: &str) -> Result<String> {
    // Recognize WESL features such as imports, public declarations, and
    // conditional code marked with `@if`.
    let parsed = parser::parse_entrypoint_with_capabilities(
        source,
        parser::ParseEntryPoint::File,
        parser::Edition::Wesl2025Unstable,
        parser::Capabilities::default(),
    );
    if let Some(error) = parsed.errors().first() {
        let start = usize::from(error.range.start());
        let line = source[..start].matches('\n').count() + 1;
        return Err(format!("line {line}: {}", error.message).into());
    }

    wgsl_formatter::format_node(&parsed.syntax(), &wgsl_formatter::FormattingOptions::default())
        .map_err(|error| format!("wgslfmt could not format the file: {error}").into())
}

#[cfg(test)]
mod tests {
    use super::format_wesl;

    #[test]
    fn formatting_keeps_wesl_syntax_and_is_idempotent() {
        let source = "//! Module docs.\nimport workgroup::context::WORKGROUP_SIZE;\n\n\n\n\
            /// Doc line.\n@must_use\n\
            public  fn square(value: f32) -> f32 {\n        return value*value;\n}\n\n\
            @if(subgroups)\npublic override EXAMPLE_SIZE: u32;\n";
        let once = format_wesl(source).unwrap();
        assert_eq!(format_wesl(&once).unwrap(), once);
        for kept in [
            "//! Module docs.\n",
            "/// Doc line.\n",
            "public fn square(value: f32) -> f32 {\n    return value * value;\n}",
            "@if(subgroups)\npublic override EXAMPLE_SIZE: u32;",
        ] {
            assert!(once.contains(kept), "missing {kept:?} in:\n{once}");
        }
    }

    #[test]
    fn formatting_rejects_invalid_wesl() {
        let error = format_wesl("fn ok() {}\n\nfn broken( {\n").unwrap_err();
        assert!(error.to_string().starts_with("line 3:"), "{error}");
    }
}
