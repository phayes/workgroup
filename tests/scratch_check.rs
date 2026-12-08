//! Checks `ScratchChecker` against this package's own modules and against small
//! sample libraries with correct, missing and wrong `@scratch` tags.

use std::borrow::Cow;
use wesl::{
    Resolver,
    error::ResolveError,
    resolver::{PackageResolver, Router},
    syntax::ModulePath,
};
use workgroup::scratch_check::{CheckError, Pool, ScratchChecker};

/// Serves one in-memory module, `sample`, under whatever prefix it is mounted.
struct Sample(String);

impl Resolver for Sample {
    fn resolve_source<'a>(&'a self, path: &ModulePath) -> Result<Cow<'a, str>, ResolveError> {
        match path.components.as_slice() {
            [name] if name == "sample" => Ok(Cow::Borrowed(&self.0)),
            _ => Err(ResolveError::ModuleNotFound(
                path.clone(),
                "not in the sample".to_owned(),
            )),
        }
    }
}

/// A checker that resolves `package::sample` to `sample` and `workgroup::...`
/// to this package.
fn checker(sample: &str) -> ScratchChecker<Router> {
    let mut packages = PackageResolver::new();
    packages.add_package(&workgroup::workgroup::PACKAGE);
    let mut router = Router::new();
    router.mount_resolver("package".parse().unwrap(), Sample(sample.to_owned()));
    router.mount_fallback_resolver(packages);
    ScratchChecker::new(router)
}

fn check_sample(sample: &str) -> Result<workgroup::scratch_check::Report, CheckError> {
    checker(sample).check_module(&"package::sample".parse().unwrap())
}

const HEADER: &str = "import workgroup::scratch::{scratch, atomic_scratch, scratch_acquire};\n\
                      import workgroup::context::WorkgroupContext;\n";

#[test]
fn package_modules_match_their_tags() {
    let checker = checker("");
    let mut checked = 0;
    for module in ["context", "arena", "scratch", "dispatch"] {
        let report = checker
            .check_module(&format!("workgroup::{module}").parse().unwrap())
            .unwrap();
        assert!(
            report.mismatches.is_empty(),
            "{module}: {:?}",
            report.mismatches
        );
        checked += report.checked;
    }
    // `scratch` alone has eight public functions, four per pool.
    assert!(checked > 8, "{checked}");
}

#[test]
fn accepts_tags_matching_direct_and_transitive_use() {
    let sample = format!(
        "{HEADER}
        fn store(lane: u32) {{ atomicStore(&atomic_scratch[lane], lane); }}
        /// @scratch bits
        public fn direct(lane: u32) {{ scratch[lane] = lane; workgroupBarrier(); }}
        /// @scratch bits atomic
        public fn through_call(lane: u32) {{ store(lane); scratch[lane] = lane; workgroupBarrier(); }}
        /// Only allocates, which still reaches the ordinary pool's allocator.
        /// @scratch bits
        public fn allocates(ctx: WorkgroupContext) -> u32 {{ return scratch_acquire(4u, ctx); }}
        public fn none() {{ }}"
    );
    let report = check_sample(&sample).unwrap();
    assert_eq!(report.checked, 4);
    assert!(report.mismatches.is_empty(), "{:?}", report.mismatches);
}

#[test]
fn reports_scratch_use_without_a_matching_tag() {
    for (function, used, tagged) in [
        (
            "public fn f(lane: u32) { scratch[lane] = lane; workgroupBarrier(); }",
            vec![Pool::Ordinary],
            vec![],
        ),
        (
            "fn helper(lane: u32) { atomicStore(&atomic_scratch[lane], lane); }
             /// @scratch bits
             public fn f(lane: u32) { helper(lane); scratch[lane] = lane; }",
            vec![Pool::Ordinary, Pool::Atomic],
            vec![Pool::Ordinary],
        ),
    ] {
        let report = check_sample(&format!("{HEADER}{function}")).unwrap();
        assert_eq!(report.mismatches.len(), 1, "{function}");
        let mismatch = &report.mismatches[0];
        assert_eq!(
            (mismatch.function.as_str(), &mismatch.used, &mismatch.tagged),
            ("f", &used, &tagged)
        );
    }
}

#[test]
fn reports_tags_for_pools_the_function_does_not_use() {
    for function in [
        "/// @scratch atomic\npublic fn f() { }",
        "/// @scratch bits\npublic fn f(lane: u32) { atomicStore(&atomic_scratch[lane], lane); }",
        "fn helper(lane: u32) { atomicStore(&atomic_scratch[lane], lane); }
         /// @scratch bits\npublic fn f(lane: u32) { helper(lane); }",
        "/// @scratch bits atomic\npublic fn f(lane: u32) { scratch[lane] = lane; }",
    ] {
        let report = check_sample(&format!("{HEADER}{function}")).unwrap();
        assert_eq!(report.mismatches.len(), 1, "{function}");
        assert_eq!(report.mismatches[0].function, "f");
    }
}

#[test]
fn checks_functions_behind_feature_flags() {
    // Only the subgroup build reaches the pool, so only that build can expose the missing tag.
    let sample = format!(
        "{HEADER}
        public fn f(lane: u32) {{
            @if(subgroups) {{
                scratch[lane] = lane;
            }}
        }}"
    );
    let report = check_sample(&sample).unwrap();
    assert_eq!(report.mismatches.len(), 1, "{:?}", report.mismatches);
    assert_eq!(report.mismatches[0].used, [Pool::Ordinary]);
}

#[test]
fn rejects_malformed_tags() {
    let error = check_sample(&format!(
        "{HEADER}/// @scratch ordinary\npublic fn f() {{ }}"
    ))
    .unwrap_err();
    assert!(
        matches!(error, CheckError::InvalidTag { ref function, .. } if function == "f"),
        "{error}"
    );
}
