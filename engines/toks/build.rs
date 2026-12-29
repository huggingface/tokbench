use std::path::PathBuf;

fn main() {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let vendor = root.join("vendor");
    let libdir = vendor.join("lib");
    let lib = libdir.join("libtoks.a");

    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed={}", lib.display());
    println!("cargo:rerun-if-changed={}", vendor.join("COMMIT").display());
    println!("cargo:rustc-check-cfg=cfg(toks_available)");

    if !lib.exists() {
        println!(
            "cargo:warning=tokbench-toks: {} not found; the engine will report \
             Unsupported. Run `bash engines/toks/scripts/vendor_toks.sh` to build it.",
            lib.display()
        );
        return;
    }

    println!("cargo:rustc-link-search=native={}", libdir.display());
    println!("cargo:rustc-link-lib=static=toks");
    println!("cargo:rustc-cfg=toks_available");

    let read = |file: &str| {
        std::fs::read_to_string(vendor.join(file))
            .map(|s| s.trim().to_string())
            .unwrap_or_default()
    };
    let commit = read("COMMIT");
    let short = commit.get(..12).unwrap_or("unknown");
    println!(
        "cargo:rustc-env=TOKBENCH_TOKS_VERSION={} @ {short}",
        read("VERSION")
    );
}
