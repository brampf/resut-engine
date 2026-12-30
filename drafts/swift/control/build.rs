fn main() {
    cc::Build::new().file("metrics.m").compile("metrics");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rerun-if-changed=metrics.m");
}
