use std::{env, path::PathBuf};

fn main() {
    println!("cargo:rerun-if-env-changed=ASCEND_HOME_PATH");
    if let Some(home) = env::var_os("ASCEND_HOME_PATH") {
        let lib = PathBuf::from(home).join("lib64");
        println!("cargo:rustc-link-search=native={}", lib.display());
    }
}
