//! Verifies that public WESL functions declare the scratch pools they use.
//! Requires the `scratch-check` feature.
//!
//! A library built on `workgroup::scratch` documents each public function's
//! pool use with an `@scratch` tag on the last line of its doc comment:
//!
//! ```wesl
//! /// Sums `value` across the workgroup.
//! /// @scratch bits
//! public fn workgroup_sum(value: u32, ctx: WorkgroupContext) -> u32 { ... }
//! ```
//!
//! `bits` names the ordinary pool (`scratch`) and `atomic` the atomic pool
//! (`atomic_scratch`); a function that uses both lists `bits atomic`, and a
//! function that uses neither has no tag. [`ScratchChecker`] links each module,
//! asks Naga which workgroup variables each public function reaches, directly
//! or through calls, and reports every function whose tag differs. Reaching a
//! pool's allocator state counts as using the pool, so a function that only
//! acquires and releases regions is tagged too.
//!
//! The check proves which pools are reached, not how much capacity a function
//! needs, how long its regions live, or that it synchronizes correctly.

use naga::valid::{Capabilities, ValidationFlags, Validator};
use std::fmt;
use wesl::{
    CompileOptions, Compiler, Mangler, Resolver,
    mangler::EscapeMangler,
    syntax::{GlobalDeclaration, ModulePath, TranslationUnit, Visibility},
};

/// WESL feature combinations each module is analyzed under, so functions
/// behind `@if(...)` are checked too.
const FEATURE_SETS: [[(&str, bool); 2]; 4] = [
    [
        (crate::SUBGROUPS_FEATURE, false),
        (crate::POINTERS_FEATURE, false),
    ],
    [
        (crate::SUBGROUPS_FEATURE, true),
        (crate::POINTERS_FEATURE, false),
    ],
    [
        (crate::SUBGROUPS_FEATURE, false),
        (crate::POINTERS_FEATURE, true),
    ],
    [
        (crate::SUBGROUPS_FEATURE, true),
        (crate::POINTERS_FEATURE, true),
    ],
];

/// One of the two built-in scratch pools in `workgroup::scratch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Pool {
    /// The ordinary pool, `scratch`, tagged `bits`.
    Ordinary,
    /// The atomic pool, `atomic_scratch`, tagged `atomic`.
    Atomic,
}

impl Pool {
    /// The pool's name in an `@scratch` tag.
    pub fn tag(self) -> &'static str {
        match self {
            Self::Ordinary => "bits",
            Self::Atomic => "atomic",
        }
    }

    fn from_tag(tag: &str) -> Option<Self> {
        match tag {
            "bits" => Some(Self::Ordinary),
            "atomic" => Some(Self::Atomic),
            _ => None,
        }
    }

    /// The pool that owns the workgroup variable `name` in `workgroup::scratch`,
    /// counting both the buffer and its allocator state.
    fn of_variable(name: &str) -> Option<Self> {
        match name {
            "scratch" | "scratch_arena" => Some(Self::Ordinary),
            "atomic_scratch" | "atomic_scratch_arena" => Some(Self::Atomic),
            _ => None,
        }
    }
}

/// A public function whose `@scratch` tag differs from the pools it reaches.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mismatch {
    /// The function's name in its module.
    pub function: String,
    /// The pools the function reaches under the first feature set that differs,
    /// sorted.
    pub used: Vec<Pool>,
    /// The pools its tag lists, sorted; empty when it has no tag.
    pub tagged: Vec<Pool>,
}

impl fmt::Display for Mismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names = |pools: &[Pool]| {
            pools
                .iter()
                .map(|pool| pool.tag())
                .collect::<Vec<_>>()
                .join(" ")
        };
        write!(
            f,
            "{} uses scratch pools [{}] but its @scratch tag lists [{}]",
            self.function,
            names(&self.used),
            names(&self.tagged)
        )
    }
}

/// The result of checking one module.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Report {
    /// How many public functions were checked.
    pub checked: usize,
    /// Every public function whose tag is wrong or missing.
    pub mismatches: Vec<Mismatch>,
}

/// Why a module could not be checked.
#[derive(Debug)]
pub enum CheckError {
    /// The resolver could not supply the module's source.
    Resolve(String),
    /// The module's source does not parse as WESL.
    Parse(String),
    /// A function's `@scratch` tag is malformed: empty, repeated, or naming an
    /// unknown or duplicate pool.
    InvalidTag {
        /// The function carrying the tag.
        function: String,
        /// What is wrong with it.
        message: String,
    },
    /// Linking the module failed under one feature combination.
    Link {
        /// The `(feature, enabled)` flags in effect.
        features: Vec<(&'static str, bool)>,
        /// The WESL compiler's diagnostic.
        message: String,
    },
    /// Naga rejected the linked module under one feature combination.
    Validate {
        /// The `(feature, enabled)` flags in effect.
        features: Vec<(&'static str, bool)>,
        /// Naga's diagnostic.
        message: String,
    },
    /// A public function is absent from the linked module under every feature
    /// combination.
    Missing(String),
}

impl fmt::Display for CheckError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Resolve(message) => write!(f, "cannot resolve the module: {message}"),
            Self::Parse(message) => write!(f, "cannot parse the module: {message}"),
            Self::InvalidTag { function, message } => {
                write!(f, "{function}: invalid @scratch tag: {message}")
            }
            Self::Link { features, message } => {
                write!(f, "linking with {features:?} failed: {message}")
            }
            Self::Validate { features, message } => {
                write!(f, "validating with {features:?} failed: {message}")
            }
            Self::Missing(function) => write!(
                f,
                "{function} is missing from the linked module under every feature set"
            ),
        }
    }
}

impl std::error::Error for CheckError {}

/// Checks `@scratch` tags module by module.
///
/// The resolver must resolve the modules to check and the `workgroup` package.
/// Mount your library's sources as the local `package`, as you would when
/// building it, so its `workgroup::...` imports resolve to the `workgroup`
/// package: a `wesl::resolver::Router` can mount a `FileResolver` at `package`,
/// with a `PackageResolver` holding [`crate::workgroup::PACKAGE`] as its
/// fallback. Modules are linked with WESL's default `EscapeMangler`.
///
/// ```no_run
/// use wesl::resolver::{FileResolver, PackageResolver, Router};
/// use workgroup::scratch_check::ScratchChecker;
///
/// let mut packages = PackageResolver::new();
/// packages.add_package(&workgroup::workgroup::PACKAGE);
/// let mut router = Router::new();
/// router.mount_resolver("package".parse()?, FileResolver::new("shaders"));
/// router.mount_fallback_resolver(packages);
///
/// let report = ScratchChecker::new(router).check_module(&"package::sums".parse()?)?;
/// assert!(report.mismatches.is_empty(), "{:?}", report.mismatches);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub struct ScratchChecker<R> {
    resolver: R,
}

impl<R: Resolver> ScratchChecker<R> {
    /// Creates a checker that loads modules through `resolver`.
    pub fn new(resolver: R) -> Self {
        Self { resolver }
    }

    /// Checks every public function of `module` under each combination of the
    /// `subgroups` and `unrestricted_pointer_parameters` WESL features.
    ///
    /// Fails if the module cannot be resolved, parsed, linked or validated, if
    /// a tag is malformed, or if a public function disappears under every
    /// feature combination. Wrong or missing tags are not errors: they are
    /// listed in [`Report::mismatches`].
    pub fn check_module(&self, module: &ModulePath) -> Result<Report, CheckError> {
        // Read each public function's tag from the source.
        let source = self
            .resolver
            .resolve_source(module)
            .map_err(|error| CheckError::Resolve(error.to_string()))?;
        let functions = tagged_functions(&source)?;
        let mut report = Report::default();
        if functions.is_empty() {
            return Ok(report);
        }

        // Link and analyze the module under each feature set; `@if` can remove functions.
        let mut analyses = Vec::new();
        for features in FEATURE_SETS {
            analyses.push(self.analyze(module, &features)?);
        }

        // Compare each function's tag with what it reaches.
        let scratch_module: ModulePath = "workgroup::scratch".parse().expect("valid module path");
        let is_scratch_module = *module == scratch_module;
        for (function, tagged) in functions {
            let mut found = false;
            let mut mismatch = None;
            for (naga_module, info) in &analyses {
                let Some(used) = pools_used(
                    naga_module,
                    info,
                    &function,
                    &scratch_module,
                    is_scratch_module,
                ) else {
                    continue;
                };
                found = true;
                if used != tagged && mismatch.is_none() {
                    mismatch = Some(Mismatch {
                        function: function.clone(),
                        used,
                        tagged: tagged.clone(),
                    });
                }
            }
            if !found {
                return Err(CheckError::Missing(function));
            }
            report.checked += 1;
            report.mismatches.extend(mismatch);
        }
        Ok(report)
    }

    /// Links `module` with `features`, keeping all its declarations, then
    /// validates it with every capability allowed: this checks pool use, not
    /// portability.
    fn analyze(
        &self,
        module: &ModulePath,
        features: &[(&'static str, bool)],
    ) -> Result<(naga::Module, naga::valid::ModuleInfo), CheckError> {
        let mut options = CompileOptions {
            keep_main: true,
            ..Default::default()
        };
        for &(name, enabled) in features {
            options.features.set(name, enabled);
        }
        let compiler = Compiler::new_with_resolver(options, &self.resolver);
        let linked = compiler
            .compile_module(module)
            .map_err(|error| CheckError::Link {
                features: features.to_vec(),
                message: error.to_string(),
            })?;
        let wgsl = linked.syntax.to_string();
        let naga_module =
            naga::front::wgsl::parse_str(&wgsl).map_err(|error| CheckError::Validate {
                features: features.to_vec(),
                message: error.emit_to_string(&wgsl),
            })?;
        let info = Validator::new(ValidationFlags::all(), Capabilities::all())
            .validate(&naga_module)
            .map_err(|error| CheckError::Validate {
                features: features.to_vec(),
                message: error.emit_to_string(&wgsl),
            })?;
        Ok((naga_module, info))
    }
}

/// Returns each public function's name and the sorted pools its `@scratch` tag
/// lists, in source order.
fn tagged_functions(source: &str) -> Result<Vec<(String, Vec<Pool>)>, CheckError> {
    let syntax: TranslationUnit = source
        .parse()
        .map_err(|error| CheckError::Parse(format!("{error}")))?;
    let mut functions = Vec::new();
    let mut previous_end = 0;
    for declaration in &syntax.global_declarations {
        let prefix = &source[previous_end..declaration.span().start];
        previous_end = declaration.span().end;
        let GlobalDeclaration::Function(function) = declaration.node() else {
            continue;
        };
        if function.visibility != Visibility::Public {
            continue;
        }
        let name = function.ident.to_string();
        let pools = parse_tags(&name, &attached_docs(prefix))?;
        functions.push((name, pools));
    }
    Ok(functions)
}

/// Returns the `///` comment block directly above a declaration, given the
/// source text between the previous declaration and this one.
fn attached_docs(prefix: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    for line in prefix.lines().rev() {
        let line = line.trim();
        if line.is_empty() {
            if lines.is_empty() {
                continue;
            }
            break;
        }
        // Attributes such as `@must_use` can sit between the comment and `fn`.
        if line.starts_with('@') && lines.is_empty() {
            continue;
        }
        let Some(text) = line.strip_prefix("///") else {
            break;
        };
        lines.push(text.trim());
    }
    lines.reverse();
    lines
}

/// Parses the `@scratch` tag among `docs`, returning its pools sorted, or none
/// when there is no tag.
fn parse_tags(function: &str, docs: &[&str]) -> Result<Vec<Pool>, CheckError> {
    let invalid = |message: String| CheckError::InvalidTag {
        function: function.to_owned(),
        message,
    };
    let mut tags = docs.iter().filter_map(|line| line.strip_prefix("@scratch"));
    let Some(tag) = tags.next() else {
        return Ok(Vec::new());
    };
    if tags.next().is_some() {
        return Err(invalid("more than one @scratch tag".to_owned()));
    }
    if !tag.is_empty() && !tag.starts_with(' ') {
        return Err(invalid(format!(
            "expected `@scratch POOL...`, found `@scratch{tag}`"
        )));
    }

    let mut pools = Vec::new();
    for name in tag.split_whitespace() {
        let pool = Pool::from_tag(name)
            .ok_or_else(|| invalid(format!("unknown pool {name:?}; expected bits or atomic")))?;
        if pools.contains(&pool) {
            return Err(invalid(format!("duplicate pool {name:?}")));
        }
        pools.push(pool);
    }
    if pools.is_empty() {
        return Err(invalid("at least one pool is required".to_owned()));
    }
    pools.sort_unstable();
    Ok(pools)
}

/// Returns the sorted pools `function` reaches, directly or through calls, or
/// `None` if the linked module has no function with that name.
///
/// Pools are recognized by their mangled names in `workgroup::scratch`, or by
/// their own names when the module being checked is `workgroup::scratch` itself.
fn pools_used(
    module: &naga::Module,
    info: &naga::valid::ModuleInfo,
    function: &str,
    scratch_module: &ModulePath,
    is_scratch_module: bool,
) -> Option<Vec<Pool>> {
    let (handle, _) = module
        .functions
        .iter()
        .find(|(_, f)| f.name.as_deref() == Some(function))?;
    let mut pools: Vec<_> = module
        .global_variables
        .iter()
        .filter(|(global, variable)| {
            variable.space == naga::AddressSpace::WorkGroup && !info[handle][*global].is_empty()
        })
        .filter_map(|(_, variable)| {
            let name = variable.name.as_deref()?;
            let unmangled = match EscapeMangler.unmangle(name) {
                Some((path, item)) if path == *scratch_module => item,
                _ if is_scratch_module => name.to_owned(),
                _ => return None,
            };
            Pool::of_variable(&unmangled)
        })
        .collect();
    pools.sort_unstable();
    pools.dedup();
    Some(pools)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_tags() {
        assert_eq!(
            parse_tags("f", &["Sums.", "@scratch bits"]).unwrap(),
            [Pool::Ordinary]
        );
        assert_eq!(
            parse_tags("f", &["@scratch atomic bits"]).unwrap(),
            [Pool::Ordinary, Pool::Atomic]
        );
        assert_eq!(parse_tags("f", &["No tag."]).unwrap(), []);
        for tag in [
            "@scratch",
            "@scratch unknown",
            "@scratch bits bits",
            "@scratchbits",
            "@scratch bits,atomic",
        ] {
            assert!(
                matches!(parse_tags("f", &[tag]), Err(CheckError::InvalidTag { .. })),
                "{tag}"
            );
        }
        assert!(parse_tags("f", &["@scratch bits", "@scratch atomic"]).is_err());
    }

    #[test]
    fn reads_the_comment_block_above_attributes() {
        let source = "/// Unrelated.\n\n/// Does a thing.\n/// @scratch atomic\n@must_use\npublic fn f() -> u32 { return 0u; }\nfn private_helper() {}\n";
        assert_eq!(
            tagged_functions(source).unwrap(),
            [("f".to_owned(), vec![Pool::Atomic])]
        );
    }

    #[test]
    fn recognizes_pool_variables() {
        assert_eq!(Pool::of_variable("scratch"), Some(Pool::Ordinary));
        assert_eq!(Pool::of_variable("scratch_arena"), Some(Pool::Ordinary));
        assert_eq!(Pool::of_variable("atomic_scratch"), Some(Pool::Atomic));
        assert_eq!(
            Pool::of_variable("atomic_scratch_arena"),
            Some(Pool::Atomic)
        );
        assert_eq!(Pool::of_variable("other"), None);
    }
}
