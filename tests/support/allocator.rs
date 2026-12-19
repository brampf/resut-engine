/// Match the daemon's default budget and cache policy before loading weights.
pub fn configure_default_budget() {
    let output = std::process::Command::new("sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let bytes: u64 = std::str::from_utf8(&output.stdout)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    resut_model_mlx::service::configure(bytes / 4 * 3).unwrap();
}
