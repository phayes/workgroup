//! Bundles the shaders so applications can use them through this crate.

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    println!("cargo:rerun-if-changed=wesl.toml");

    // Use the selection in `wesl.toml` to leave test shaders out of the package.
    wesl::package::PackageBuilder::new("workgroup")
        .scan_toml(".")
        .expect("scan the workgroup shader package")
        .validate()
        .inspect_err(|error| eprintln!("{error}"))
        .expect("validate the workgroup shader modules")
        .build_artifact()
        .expect("emit the workgroup shader package");
}
