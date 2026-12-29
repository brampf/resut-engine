//! MLX caches this setting at the first eligible product. Install it once,
//! before main, including in integration tests and standalone model tools.
use std::ffi::{c_char, c_int};

unsafe extern "C" {
    fn setenv(name: *const c_char, value: *const c_char, overwrite: c_int) -> c_int;
}

extern "C" fn require_full_precision() {
    // SAFETY: dyld runs this initializer at executable startup, before
    // Engine or libtest can spawn threads. Both C strings are static.
    // Never mutate the environment from a worker or toggle it per job.
    if unsafe { setenv(c"MLX_ENABLE_TF32".as_ptr(), c"0".as_ptr(), 1) } != 0 {
        std::process::abort();
    }
}

// SAFETY: this Mach-O section is an array of C initializer pointers.
// The initializer uses only libSystem, never Rust runtime state or MLX.
#[used]
#[unsafe(link_section = "__DATA,__mod_init_func")]
static PRECISION: extern "C" fn() = require_full_precision;

#[test]
fn startup_overrides_inherited_tf32_before_the_test_harness() {
    const CHILD: &str = "RESUT_TEST_PRECISION_CHILD";
    assert_eq!(std::env::var("MLX_ENABLE_TF32").as_deref(), Ok("0"));
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "precision::startup_overrides_inherited_tf32_before_the_test_harness",
            ])
            .env(CHILD, "1")
            .env("MLX_ENABLE_TF32", "1")
            .status()
            .unwrap();
        assert!(status.success());
    }
}
