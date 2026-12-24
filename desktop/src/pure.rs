//! The parts with no window and no child process. `tests/pure.rs` tests them.

use std::io;
use std::net::TcpListener;
use std::path::{Path, PathBuf};

use serde_json::Value;

/// The browser keeps settings for each address with its port, so the same port is tried first.
#[allow(dead_code)] // backend.rs uses it; the "pure" test takes this file alone
pub const PREFERRED_PORT: u16 = 47813;

/// A port that is free now on 127.0.0.1.
pub fn free_port(preferred: u16) -> io::Result<u16> {
    let listener = TcpListener::bind(("127.0.0.1", preferred))
        .or_else(|_| TcpListener::bind(("127.0.0.1", 0)))?;
    Ok(listener.local_addr()?.port())
}

/// APEX_PYTHON when it is set (no fallback: a wrong value must show), else the folder that install.ps1 makes.
pub fn find_python(from_env: Option<&str>, user_home: &Path) -> Option<PathBuf> {
    let path = match from_env.filter(|text| !text.is_empty()) {
        Some(text) => PathBuf::from(text),
        None => user_home
            .join(".apex")
            .join("venv")
            .join("Scripts")
            .join("python.exe"),
    };
    path.is_file().then_some(path)
}

/// What the window may load: the backend that we started, and the waiting page inside the program.
pub fn allowed(scheme: &str, host: Option<&str>, port: Option<u16>, backend: u16) -> bool {
    match (scheme, host) {
        ("http", Some("127.0.0.1")) => backend != 0 && port == Some(backend),
        ("http", Some("tauri.localhost")) => matches!(port, None | Some(80)),
        ("about", None) => true,
        _ => false,
    }
}

/// Addresses that go to the normal browser. Nothing that starts a program or opens a file.
pub fn external(scheme: &str) -> bool {
    matches!(scheme, "http" | "https" | "mailto")
}

/// The sign-in link from `apex auth login-link`, only if it is for our backend.
pub fn login_link(output: &str, port: u16) -> Option<&str> {
    let start = format!("http://127.0.0.1:{port}/login?code=");
    output
        .lines()
        .map(str::trim)
        .find(|line| line.starts_with(&start))
}

/// The agent reads its folder without a question, so the folder must not hold the key of Apex.
/// Both paths must be canonical.
pub fn holds_key(folder: &Path, apex_home: &Path) -> bool {
    apex_home.starts_with(folder)
}

/// (status, "name=value" of the cookie, body) of an HTTP/1.1 reply that ended with the connection.
pub fn parse_reply(raw: &str) -> Option<(u16, Option<String>, &str)> {
    let (head, body) = raw.split_once("\r\n\r\n")?;
    let status = head.split_whitespace().nth(1)?.parse().ok()?;
    let cookie = head.lines().find_map(|line| {
        let (name, value) = line.split_once(':')?;
        if !name.eq_ignore_ascii_case("set-cookie") {
            return None;
        }
        value.split(';').next().map(|pair| pair.trim().to_string())
    });
    Some((status, cookie, body))
}

/// Is there work that must go on when the window is closed? A reply that is not there counts as no.
pub fn busy(agent: &Value, swarm: &Value, schedule: &Value) -> bool {
    let run = agent["state"].as_str().is_some_and(|s| s != "idle");
    let team = matches!(
        swarm["state"].as_str(),
        Some("planning" | "working" | "reviewing")
    );
    let task = schedule["tasks"].as_array().is_some_and(|tasks| {
        tasks.iter().any(|task| {
            task["paused"].as_bool() != Some(true)
                && !matches!(&task["next"], Value::Null | Value::Bool(false))
                && task["next"] != ""
        })
    });
    run || team || task
}
