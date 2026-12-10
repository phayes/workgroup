#!/usr/bin/env rust-script
//! Prepares `workgroup` releases for crates.io (Rust) and npm (JavaScript).
//! Run `rust-script scripts/publish.rs [cargo] [npm] [--publish] [--allow-dirty]`
//! or use `rust-script scripts/publish.rs --stage-only` to build npm files locally.
//! Run from the repository, or
//! replace `scripts/publish.rs` with its path when running from another directory.
//!
//! - Choose `cargo` or `npm` to prepare one package, or omit both to prepare both.
//! - By default, the script builds packages and checks publishing with
//!   `--dry-run`, without uploading anything.
//! - Add `--publish` to upload the release. Each version can be published only
//!   once per registry, so choose a new version before releasing an update.
//! - Add `--allow-dirty` to try packaging changes that have not been committed
//!   to Git. This option is available only for dry runs.
//! - Use `--stage-only` to prepare `target/npm-package/stage/` without creating
//!   an archive or checking publication. This allows uncommitted changes and
//!   cannot be combined with `cargo` or `--publish`.
//!
//! The npm package includes shader bundles and JavaScript helpers with TypeScript
//! declarations for configuring workgroups and using WebGPU.
//!
//! Before building packages, the script checks shader formatting. If the check
//! fails, run `rust-script scripts/format.rs` and resolve any errors before
//! trying again. All selected packages must build before any upload starts.
//! When publishing to both registries, npm is uploaded first. If one upload
//! succeeds and the other fails, rerun with only `cargo` or `npm` for the
//! registry that still needs the release.
//!
//! The npm build requires Node.js 22 or later, available as `node` in your
//! terminal, and network access so `npx` can fetch the packaging tool and
//! `npm ci` can install the locked dependencies in `ts/`, including the TypeScript
//! compiler. This replaces any existing `ts/node_modules/` installation. Files
//! prepared for npm are in `target/npm-package/stage/`; the installable archive
//! is `target/npm-package/workgroup-<version>.tgz`. Before uploading, sign in to
//! the selected registries with `cargo login` and/or `npm login`.
//!
//! ```cargo
//! [package]
//! edition = "2024"
//!
//! [dependencies]
//! serde_json = "1"
//! toml = "0.9"
//! ```

use std::{
    error::Error,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Version of the tool used to turn shader modules into JavaScript bundles for npm.
const WESL_PACKAGER: &str = "wesl-packager@0.7.30";

/// Minimum Node.js major version required by the npm packaging tool.
const MIN_NODE_MAJOR: u32 = 22;

/// License texts included so npm users can read the terms for using the library.
const LICENSE_FILES: [&str; 2] = ["LICENSE-MIT", "LICENSE-APACHE"];

/// Headings of sections omitted from the README shipped with the JavaScript
/// package on npm. The repository's README is unchanged.
const NPM_README_REMOVED_SECTIONS: [&str; 1] = ["## AI Usage Policy"];

/// Shader files to leave out of the npm build. `wesl.toml` must list the same
/// exclusions so the Rust and JavaScript releases agree on which modules to ship.
const EXPECTED_EXCLUDES: [&str; 1] = ["**/*.test.wesl"];

/// Package-relative directory for the compiled JavaScript helpers and TypeScript declarations.
const HOST_DIR: &str = "dist/host";

/// Package subpath for WebGPU helpers, without the `./` prefix.
/// Exposes imports such as `import { ExhaustionReports } from "workgroup/webgpu"`.
const WEBGPU_EXPORT: &str = "webgpu";

fn main() -> Result<()> {
    let options = Options::parse(std::env::args().skip(1))?;

    // Find the repository relative to this script so it can run from any directory.
    let scripts = std::env::var("RUST_SCRIPT_BASE_PATH")
        .map_err(|_| "RUST_SCRIPT_BASE_PATH is not set; run this file with rust-script")?;
    let root = Path::new(&scripts)
        .parent()
        .ok_or("script directory has no parent directory")?
        .to_owned();
    let metadata = Metadata::load(&root)?;

    // Require committed files unless this is a dry run that allows local changes.
    if !options.allow_dirty && !options.stage_only {
        require_clean_tree(&root)?;
    }

    // Check the spacing required when adapting shaders for the npm package.
    run(
        Command::new("rust-script")
            .arg(root.join("scripts/format.rs"))
            .arg("--check"),
        "shader format check",
    )?;

    // Stop after preparing the npm files; do not archive or publish them.
    if options.stage_only {
        let stage = npm_stage(&root, &metadata)?;
        println!("\nStaged the npm package for workgroup {} in {}.", metadata.version, stage.display());
        return Ok(());
    }

    // Prepare all requested packages before starting the publishing steps.
    if options.cargo {
        cargo_package(&root, &options)?;
    }
    let archive = if options.npm {
        Some(npm_package(&root, &metadata)?)
    } else {
        None
    };

    // Run the publishing steps, using a dry run unless uploads were requested.
    if let Some(archive) = &archive {
        let mut command = Command::new("npm");
        command.arg("publish").arg(archive);
        if !options.publish {
            command.arg("--dry-run");
        }
        run(&mut command, "npm publish")?;
    }
    if options.cargo {
        let mut command = cargo_command(&root, "publish", &options);
        if !options.publish {
            command.arg("--dry-run");
        }
        run(&mut command, "cargo publish")?;
    }

    let registries = match (options.cargo, options.npm) {
        (true, true) => "crates.io and npm",
        (true, false) => "crates.io",
        _ => "npm",
    };
    if options.publish {
        println!("\nPublished workgroup {} to {registries}.", metadata.version);
    } else {
        println!(
            "\nDry run passed for workgroup {} on {registries}. Rerun with --publish to upload.",
            metadata.version
        );
    }
    Ok(())
}

/// Command-line release options. The default is a dry run for both registries.
/// `--stage-only` selects npm files only and forbids `cargo` and `--publish`.
/// `--allow-dirty` cannot be combined with `--publish`.
struct Options {
    /// Prepare the Rust package for crates.io.
    cargo: bool,
    /// Prepare the JavaScript package for npm.
    npm: bool,
    /// Upload the release instead of checking it with a dry run.
    publish: bool,
    /// Include local changes that have not been committed to Git.
    allow_dirty: bool,
    /// Prepare npm files only, allowing uncommitted changes and skipping publication checks.
    stage_only: bool,
}

impl Options {
    fn parse(args: impl Iterator<Item = String>) -> Result<Self> {
        let mut options = Self {
            cargo: false,
            npm: false,
            publish: false,
            allow_dirty: false,
            stage_only: false,
        };
        for arg in args {
            match arg.as_str() {
                "cargo" => options.cargo = true,
                "npm" => options.npm = true,
                "--publish" => options.publish = true,
                "--allow-dirty" => options.allow_dirty = true,
                "--stage-only" => options.stage_only = true,
                other => {
                    return Err(format!(
                        "unknown argument `{other}`; expected cargo, npm, --publish, \
                         --allow-dirty, or --stage-only"
                    )
                    .into());
                }
            }
        }
        if options.stage_only {
            if options.cargo || options.publish {
                return Err("--stage-only builds the npm files only; it cannot be combined \
                            with cargo or --publish"
                    .into());
            }
            options.npm = true;
        }
        if !options.cargo && !options.npm {
            options.cargo = true;
            options.npm = true;
        }
        if options.publish && options.allow_dirty {
            return Err("--allow-dirty cannot be combined with --publish; commit first".into());
        }
        Ok(options)
    }
}

/// Release details shared by the Rust and JavaScript packages. Package details
/// come from `Cargo.toml`; the shader language edition comes from `wesl.toml`.
struct Metadata {
    /// Shared package name, also used by shaders when importing library modules.
    name: String,
    /// Release version shown in both registries.
    version: String,
    /// Short summary of what the library provides.
    description: String,
    /// License identifier describing the terms under which the library is offered.
    license: String,
    /// Source repository URL, used for source code and issue links on npm.
    repository: String,
    /// Project website for users seeking more information.
    homepage: String,
    /// Search terms that help users find the package.
    keywords: Vec<String>,
    /// Shader language edition used to interpret the WESL source files.
    edition: String,
}

impl Metadata {
    /// Loads release details and checks that required fields are present and
    /// shader exclusions match [`EXPECTED_EXCLUDES`].
    fn load(root: &Path) -> Result<Self> {
        // Use the Rust package description as the source for npm release details.
        let cargo = read_toml(&root.join("Cargo.toml"))?;
        let package = cargo
            .get("package")
            .and_then(toml::Value::as_table)
            .ok_or("Cargo.toml has no [package] table")?;
        let field = |key: &str| -> Result<String> {
            package
                .get(key)
                .and_then(toml::Value::as_str)
                .map(str::to_owned)
                .ok_or_else(|| format!("Cargo.toml has no package.{key}").into())
        };
        let keywords = package
            .get("keywords")
            .and_then(toml::Value::as_array)
            .ok_or("Cargo.toml has no package.keywords")?
            .iter()
            .map(|keyword| keyword.as_str().map(str::to_owned))
            .collect::<Option<Vec<_>>>()
            .ok_or("Cargo.toml package.keywords must be strings")?;

        // Check the shader settings before preparing the JavaScript package.
        let wesl = read_toml(&root.join("wesl.toml"))?;
        let edition = wesl
            .get("edition")
            .and_then(toml::Value::as_str)
            .ok_or("wesl.toml has no edition")?
            .to_owned();
        let excludes = wesl
            .get("exclude")
            .and_then(toml::Value::as_array)
            .map(|list| list.iter().filter_map(toml::Value::as_str).collect::<Vec<_>>())
            .unwrap_or_default();
        if excludes != EXPECTED_EXCLUDES {
            return Err(format!(
                "wesl.toml excludes {excludes:?}, but this script only knows how to stage \
                 {EXPECTED_EXCLUDES:?}; update the script's module selection"
            )
            .into());
        }

        Ok(Self {
            name: field("name")?,
            version: field("version")?,
            description: field("description")?,
            license: field("license")?,
            repository: field("repository")?,
            homepage: field("homepage")?,
            keywords,
            edition,
        })
    }
}

fn read_toml(path: &Path) -> Result<toml::Table> {
    let text =
        fs::read_to_string(path).map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    toml::from_str(&text).map_err(|error| format!("cannot parse {}: {error}", path.display()).into())
}

/// Requires a Git working tree with no uncommitted changes or untracked files,
/// so the release can be traced back to committed source.
fn require_clean_tree(root: &Path) -> Result<()> {
    let output = Command::new("git")
        .args(["status", "--porcelain"])
        .current_dir(root)
        .output()
        .map_err(|error| format!("cannot run git: {error}"))?;
    if !output.status.success() {
        return Err("git status failed".into());
    }
    if !output.stdout.is_empty() {
        return Err(format!(
            "the working tree has uncommitted changes; commit them or pass --allow-dirty \
             for a dry run:\n{}",
            String::from_utf8_lossy(&output.stdout)
        )
        .into());
    }
    Ok(())
}

/// Runs a packaging or publishing step and names it in any failure message.
fn run(command: &mut Command, what: &str) -> Result<()> {
    println!("\n==> {what}");
    let status = command
        .status()
        .map_err(|error| format!("cannot run {what}: {error}"))?;
    if !status.success() {
        return Err(format!("{what} failed ({status})").into());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// crates.io

/// Prepares a Cargo command for this repository using the dependency versions
/// in its lockfile. Applies the chosen policy for uncommitted changes.
fn cargo_command(root: &Path, subcommand: &str, options: &Options) -> Command {
    let mut command = Command::new("cargo");
    command
        .arg(subcommand)
        .arg("--locked")
        .arg("--manifest-path")
        .arg(root.join("Cargo.toml"));
    if options.allow_dirty {
        command.arg("--allow-dirty");
    }
    command
}

/// Creates the Rust package archive and checks that its contents compile,
/// helping catch files missing from the release.
fn cargo_package(root: &Path, options: &Options) -> Result<()> {
    run(&mut cargo_command(root, "package", options), "cargo package")
}

// ---------------------------------------------------------------------------
// npm

/// Builds the npm package and returns its `.tgz` archive path without publishing it.
fn npm_package(root: &Path, metadata: &Metadata) -> Result<PathBuf> {
    let stage = npm_stage(root, metadata)?;
    let out = stage.parent().ok_or("stage directory has no parent")?;

    // Pack the staged files into an installable npm archive.
    run(
        Command::new("npm")
            .arg("pack")
            .arg("--pack-destination")
            .arg(out)
            .current_dir(&stage),
        "npm pack",
    )?;
    let archive = out.join(format!("{}-{}.tgz", metadata.name, metadata.version));
    if !archive.is_file() {
        return Err(format!("npm pack did not write {}", archive.display()).into());
    }
    Ok(archive)
}

/// Rebuilds `target/npm-package/stage/` and returns its path.
/// Requires Node.js and npm; installs the locked dependencies in `ts/`.
/// Returns an error if packaging or compilation fails, expected outputs are
/// missing, or a shader module conflicts with the `./webgpu` export.
fn npm_stage(root: &Path, metadata: &Metadata) -> Result<PathBuf> {
    require_node()?;
    let stage = root.join("target/npm-package/stage");

    // Replace the previous staged package and copy shaders with visibility
    // markers removed for the JavaScript linker.
    fresh_dir(&stage)?;
    let modules = library_modules(&root.join("shaders"))?;
    for module in &modules {
        let destination = stage.join("shaders").join(module);
        fs::create_dir_all(destination.parent().ok_or("module path has no parent")?)?;
        let source = fs::read_to_string(root.join("shaders").join(module))?;
        fs::write(&destination, strip_visibility(&source))?;
    }

    // Add the package manifest, shader settings, licenses, and npm README.
    for license in LICENSE_FILES {
        fs::copy(root.join(license), stage.join(license))
            .map_err(|error| format!("cannot copy {license}: {error}"))?;
    }
    let readme = fs::read_to_string(root.join("README.md"))?;
    fs::write(
        stage.join("README.md"),
        remove_sections(&readme, &NPM_README_REMOVED_SECTIONS)?,
    )?;
    fs::write(stage.join("package.json"), package_json(metadata)?)?;
    fs::write(
        stage.join("wesl.toml"),
        format!(
            "edition = {}\npackage-manager = \"npm\"\nroot = \"shaders\"\n",
            toml::Value::from(metadata.edition.as_str())
        ),
    )?;

    // Bundle every shader module and verify that each output exists.
    run(
        Command::new("npx")
            .args(["--yes", WESL_PACKAGER, "--multiBundle"])
            .current_dir(&stage),
        "wesl-packager",
    )?;
    let missing = modules
        .iter()
        .map(|module| stage.join("dist").join(module.with_extension("")).join("weslBundle.js"))
        .filter(|bundle| !bundle.is_file())
        .collect::<Vec<_>>();
    if !missing.is_empty() {
        return Err(format!("wesl-packager wrote no bundle for: {missing:?}").into());
    }

    // Reserve `workgroup/webgpu` for the helpers; a shader at this subpath
    // would be inaccessible through the package exports.
    if modules.iter().any(|module| module.with_extension("") == Path::new(WEBGPU_EXPORT)) {
        return Err(format!(
            "shader module `{WEBGPU_EXPORT}` would be hidden by the TypeScript `./{WEBGPU_EXPORT}` export"
        )
        .into());
    }

    // Install locked build dependencies, then emit JavaScript and type
    // declarations into the staged package.
    let ts = root.join("ts");
    run(Command::new("npm").arg("ci").current_dir(&ts), "npm ci (ts)")?;
    run(
        Command::new("npx")
            .args(["tsc", "-p", "tsconfig.json", "--outDir"])
            .arg(stage.join(HOST_DIR))
            .current_dir(&ts),
        "TypeScript build",
    )?;
    let missing = ["index.js", "index.d.ts", "webgpu-index.js", "webgpu-index.d.ts"]
        .map(|file| stage.join(HOST_DIR).join(file))
        .into_iter()
        .filter(|file| !file.is_file())
        .collect::<Vec<_>>();
    if !missing.is_empty() {
        return Err(format!("the TypeScript build wrote no: {missing:?}").into());
    }
    Ok(stage)
}

/// Creates npm's `package.json`, including release details, shipped files,
/// and paths for JavaScript imports and TypeScript type information.
fn package_json(metadata: &Metadata) -> Result<String> {
    let mut files = vec!["dist".to_owned(), "README.md".to_owned()];
    files.extend(LICENSE_FILES.map(str::to_owned));
    let manifest = serde_json::json!({
        "name": metadata.name,
        "version": metadata.version,
        "description": metadata.description,
        "license": metadata.license,
        "repository": {
            "type": "git",
            "url": format!("git+{}.git", metadata.repository),
        },
        "homepage": metadata.homepage,
        "bugs": format!("{}/issues", metadata.repository),
        "keywords": metadata.keywords,
        "type": "module",
        "files": files,
        "exports": {
            ".": {
                "types": format!("./{HOST_DIR}/index.d.ts"),
                "import": format!("./{HOST_DIR}/index.js"),
            },
            format!("./{WEBGPU_EXPORT}"): {
                "types": format!("./{HOST_DIR}/webgpu-index.d.ts"),
                "import": format!("./{HOST_DIR}/webgpu-index.js"),
            },
            "./*": {
                "types": "./dist/weslBundle.d.ts",
                "import": "./dist/*/weslBundle.js",
            },
        },
    });
    Ok(serde_json::to_string_pretty(&manifest)? + "\n")
}

/// Lists shader modules in a stable order, with paths relative to `library`.
/// Skips test shaders and hidden files or directories. Reports an error if
/// there are no modules or an unexpected file appears in the shader directory.
fn library_modules(library: &Path) -> Result<Vec<PathBuf>> {
    let mut modules = Vec::new();
    let mut pending = vec![PathBuf::new()];
    while let Some(relative) = pending.pop() {
        for entry in fs::read_dir(library.join(&relative))? {
            let entry = entry?;
            let name = entry.file_name().to_string_lossy().into_owned();
            let path = relative.join(&name);
            if name.starts_with('.') {
                continue;
            }
            if entry.file_type()?.is_dir() {
                pending.push(path);
            } else if name.ends_with(".test.wesl") {
                continue;
            } else if name.ends_with(".wesl") {
                modules.push(path);
            } else {
                return Err(format!("unexpected non-WESL file: {}", library.join(path).display()).into());
            }
        }
    }
    if modules.is_empty() {
        return Err(format!("no WESL modules in {}", library.display()).into());
    }
    modules.sort();
    Ok(modules)
}

/// Creates an empty build directory, deleting any previous contents at `dir`.
fn fresh_dir(dir: &Path) -> Result<()> {
    if dir.exists() {
        fs::remove_dir_all(dir)?;
    }
    fs::create_dir_all(dir)?;
    Ok(())
}

/// Checks that the Node.js available in the terminal is new enough for the
/// npm build, and reports the required version if it is missing or too old.
fn require_node() -> Result<()> {
    let output = Command::new("node")
        .arg("--version")
        .output()
        .map_err(|_| format!("cannot run `node`; npm packaging needs Node.js {MIN_NODE_MAJOR} or later on PATH"))?;
    let version = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    let major = version
        .trim_start_matches('v')
        .split('.')
        .next()
        .and_then(|major| major.parse::<u32>().ok());
    match major {
        Some(major) if major >= MIN_NODE_MAJOR => Ok(()),
        _ => Err(format!(
            "npm packaging needs Node.js {MIN_NODE_MAJOR} or later for {WESL_PACKAGER}; \
             `node --version` reports `{version}`"
        )
        .into()),
    }
}

/// Removes `public` and `private` from declarations and imports for JavaScript
/// tools that do not support these access markers and treat declarations as public.
/// The input must first be formatted by `scripts/format.rs`: matching requires
/// a single space between an access marker and a declaration or import keyword.
/// Lines beginning with `//` (after indentation) are preserved. Matching text
/// in comments after code or inside `/* ... */` comments may also be removed.
fn strip_visibility(source: &str) -> String {
    const DECLARATIONS: &[&str] = &["fn", "struct", "const", "override", "var", "alias", "import"];
    let mut out = String::with_capacity(source.len());
    for line in source.split_inclusive('\n') {
        if line.trim_start().starts_with("//") {
            out.push_str(line);
            continue;
        }

        // Match whole words so names containing "public" or "private" survive.
        // Copy everything except a visibility keyword before a declaration.
        let mut rest = line;
        let mut at_word_start = true;
        while !rest.is_empty() {
            let keyword = ["public ", "private "]
                .into_iter()
                .find(|keyword| rest.starts_with(keyword));
            if let Some(keyword) = keyword.filter(|_| at_word_start) {
                let after = &rest[keyword.len()..];
                let declares = DECLARATIONS.iter().any(|declaration| {
                    after
                        .strip_prefix(declaration)
                        .is_some_and(|tail| !tail.starts_with(|c: char| c.is_ascii_alphanumeric() || c == '_'))
                });
                if declares {
                    rest = after;
                    continue;
                }
            }
            let c = rest.chars().next().unwrap();
            at_word_start = !(c.is_ascii_alphanumeric() || c == '_');
            out.push(c);
            rest = &rest[c.len_utf8()..];
        }
    }
    out
}

/// Creates a README copy without the requested sections and their subsections.
/// Supply complete heading lines starting with `## ` (a Markdown section heading).
/// Each section ends at the next line starting with `## ` or the end of the text.
/// This also applies to lines inside code examples.
///
/// Returns an error if a requested heading is missing, so renamed sections cannot
/// be accidentally included. Trailing whitespace on heading lines is ignored.
fn remove_sections(markdown: &str, headings: &[&str]) -> Result<String> {
    for heading in headings {
        if !markdown.lines().any(|line| line.trim_end() == *heading) {
            return Err(format!("README.md has no `{heading}` section to remove").into());
        }
    }

    let mut out = String::with_capacity(markdown.len());
    let mut removing = false;
    for line in markdown.split_inclusive('\n') {
        if line.starts_with("## ") {
            removing = headings.contains(&line.trim_end());
        }
        if !removing {
            out.push_str(line);
        }
    }

    // Remove trailing spaces and blank lines, then finish the README with one newline.
    let mut out = out.trim_end().to_owned();
    out.push('\n');
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remove_sections_drops_each_section_up_to_the_next_heading() {
        let readme = "# Title\n\nIntro.\n\n## Keep\n\nKept.\n\n## Drop\n\nGone.\n### Sub\n\nGone too.\n\n\
            ## Also keep\n\nKept too.\n\n## Last\n\nGone at the end.\n";
        let expected = "# Title\n\nIntro.\n\n## Keep\n\nKept.\n\n## Also keep\n\nKept too.\n";
        assert_eq!(remove_sections(readme, &["## Drop", "## Last"]).unwrap(), expected);
    }

    #[test]
    fn remove_sections_rejects_a_missing_heading() {
        let error = remove_sections("# Title\n\n## Other\n", &["## Missing"]).unwrap_err();
        assert!(error.to_string().contains("## Missing"), "{error}");
    }

    #[test]
    fn strip_visibility_removes_keywords_from_declarations_only() {
        let source = "//! A public domain note: public fn in prose stays.\n\
            public import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};\n\
            @if(subgroups)\n\
            public import workgroup::arena::Arena;\n\
            /// Keep public fn here too.\n\
            public struct Pair { republic: u32, public_count: u32 }\n\
            @must_use public fn f(publicity: u32) -> u32 { return publicity; } // public fn\n\
            public const LIMIT = 3u;\n\
            public override SIZE: u32 = 1u;\n\
            public var<workgroup> scratch: array<u32, 4>;\n\
            private alias Index = u32;\n\
            fn public_helper() {}\n";
        let expected = "//! A public domain note: public fn in prose stays.\n\
            import workgroup::context::{WORKGROUP_SIZE, WorkgroupContext};\n\
            @if(subgroups)\n\
            import workgroup::arena::Arena;\n\
            /// Keep public fn here too.\n\
            struct Pair { republic: u32, public_count: u32 }\n\
            @must_use fn f(publicity: u32) -> u32 { return publicity; } // fn\n\
            const LIMIT = 3u;\n\
            override SIZE: u32 = 1u;\n\
            var<workgroup> scratch: array<u32, 4>;\n\
            alias Index = u32;\n\
            fn public_helper() {}\n";
        assert_eq!(strip_visibility(source), expected);
    }

    #[test]
    fn options_default_to_a_dry_run_of_both_registries() {
        let options = Options::parse(std::iter::empty()).unwrap();
        assert!(options.cargo && options.npm && !options.publish && !options.allow_dirty);
    }

    #[test]
    fn options_stage_only_selects_npm_alone() {
        let args = ["--stage-only"].map(str::to_owned);
        let options = Options::parse(args.into_iter()).unwrap();
        assert!(options.stage_only && options.npm && !options.cargo && !options.publish);
    }

    #[test]
    fn options_reject_stage_only_with_cargo_or_publish() {
        for other in ["cargo", "--publish"] {
            let args = ["--stage-only", other].map(str::to_owned);
            let error = Options::parse(args.into_iter()).err().unwrap();
            assert!(error.to_string().contains("--stage-only"), "{error}");
        }
    }

    #[test]
    fn package_json_exports_host_entry_points_and_shader_bundles() {
        let metadata = Metadata {
            name: "workgroup".to_owned(),
            version: "0.0.0".to_owned(),
            description: String::new(),
            license: String::new(),
            repository: String::new(),
            homepage: String::new(),
            keywords: Vec::new(),
            edition: String::new(),
        };
        let manifest: serde_json::Value =
            serde_json::from_str(&package_json(&metadata).unwrap()).unwrap();
        let exports = manifest["exports"].as_object().unwrap();
        assert_eq!(exports["."]["import"], "./dist/host/index.js");
        assert_eq!(exports["./webgpu"]["types"], "./dist/host/webgpu-index.d.ts");
        assert_eq!(exports["./*"]["import"], "./dist/*/weslBundle.js");
    }

    #[test]
    fn options_reject_publishing_a_dirty_tree() {
        let args = ["--publish", "--allow-dirty"].map(str::to_owned);
        let error = Options::parse(args.into_iter()).err().unwrap();
        assert!(error.to_string().contains("--allow-dirty"), "{error}");
    }
}
