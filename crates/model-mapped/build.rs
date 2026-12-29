fn main() {
    println!("cargo:rerun-if-changed=src/weight_buffer.cc");
    println!("cargo:rerun-if-env-changed=RESUT_MLX_INCLUDE");
    let includes = std::env::var_os("DEP_MLX_INCLUDE").expect("mlx-sys include directories");
    let mut build = cc::Build::new();
    if let Some(pinned) = std::env::var_os("RESUT_MLX_INCLUDE") {
        build.include(pinned);
    }
    build
        .cpp(true)
        .std("c++20")
        .define("MLX_STATIC", None)
        .warnings(false)
        .includes(std::env::split_paths(&includes))
        .file("src/weight_buffer.cc")
        .compile("resut_mlx_weight_buffer");
}
