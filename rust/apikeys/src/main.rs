//! llm-apikeys: the named-API-key service (Rust port of services/api_keys/).
//!
//!   llm-apikeys            serve on $BIND_ADDR (default 127.0.0.1:8002) or the systemd socket
//!   llm-apikeys cli ...    admin CLI (same arguments and output as services/api_keys/cli.py)

mod cli;
mod py;
mod pystatus;
mod pyunicode;
mod server;
mod store;

use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<std::ffi::OsString> = std::env::args_os().collect();
    if args.get(1).is_some_and(|a| a == "cli") {
        return cli::main(&args[2..]);
    }
    if args.len() > 1 {
        eprintln!("usage: llm-apikeys [cli {{list,create,revoke,revoke-user}} ...]");
        return ExitCode::from(2);
    }
    let rt = match tokio::runtime::Builder::new_multi_thread().enable_all().build() {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("llm-apikeys: {e}");
            return ExitCode::FAILURE;
        }
    };
    match rt.block_on(server::run()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("llm-apikeys: {e:#}");
            ExitCode::FAILURE
        }
    }
}
