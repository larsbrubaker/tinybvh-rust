// Keep the native app's dependency graph and optimized profile separate from the library.
use std::process::Command;

fn main() -> std::io::Result<()> {
    let mut cargo = Command::new(env!("CARGO"));
    cargo
        .args(["run", "--release", "--manifest-path"])
        .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/demo/app/Cargo.toml"))
        .arg("--target-dir")
        .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/demo/target"))
        .arg("--")
        .args(std::env::args_os().skip(1));
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        Err(cargo.exec())
    }
    #[cfg(not(unix))]
    std::process::exit(cargo.status()?.code().unwrap_or(1))
}
