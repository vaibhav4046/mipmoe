#[path = "../src/pure.rs"]
mod pure;

use std::net::TcpListener;
use std::path::Path;

use pure::*;
use serde_json::json;

#[test]
fn free_port_prefers_and_falls_back() {
    let first = free_port(0).unwrap();
    assert_eq!(free_port(first).unwrap(), first);
    let taken = TcpListener::bind(("127.0.0.1", first)).unwrap();
    assert_ne!(free_port(first).unwrap(), first);
    drop(taken);
}

#[test]
fn python_from_the_environment_or_the_install() {
    let home = std::env::temp_dir().join(format!("apex-desktop-test-{}", std::process::id()));
    assert_eq!(find_python(None, &home), None);
    let scripts = home.join(".apex").join("venv").join("Scripts");
    std::fs::create_dir_all(&scripts).unwrap();
    let python = scripts.join("python.exe");
    std::fs::write(&python, "").unwrap();
    assert_eq!(find_python(None, &home), Some(python.clone()));
    assert_eq!(find_python(Some(""), &home), Some(python.clone()));
    assert_eq!(find_python(Some("no-such-python"), &home), None);
    assert_eq!(
        find_python(python.to_str(), Path::new("nowhere")),
        Some(python.clone())
    );
    std::fs::remove_dir_all(home).unwrap();
}

#[test]
fn only_our_backend_and_waiting_page_load() {
    let ok = |scheme, host, port| allowed(scheme, host, port, 5000);
    assert!(ok("http", Some("127.0.0.1"), Some(5000)));
    assert!(ok("http", Some("tauri.localhost"), None));
    assert!(ok("about", None, None));
    assert!(!ok("http", Some("127.0.0.1"), Some(5001)));
    assert!(!ok("https", Some("127.0.0.1"), Some(5000)));
    assert!(!ok("http", Some("localhost"), Some(5000)));
    assert!(!ok("http", Some("127.0.0.1.example.com"), Some(5000)));
    assert!(!ok("https", Some("example.com"), None));
    assert!(!ok("file", None, None));
    assert!(!allowed("http", Some("127.0.0.1"), Some(0), 0));
    assert!(external("https") && external("mailto"));
    assert!(!external("file") && !external("ms-settings") && !external("javascript"));
}

#[test]
fn login_link_must_name_our_port() {
    let out = "http://127.0.0.1:5000/login?code=abc\r\n";
    assert_eq!(login_link(out, 5000), Some(out.trim()));
    assert_eq!(login_link(out, 500), None);
    assert_eq!(login_link("error: no", 5000), None);
}

#[test]
fn a_folder_that_holds_the_key_is_refused() {
    let key = Path::new("/home/a/.apex");
    assert!(holds_key(Path::new("/home/a"), key));
    assert!(holds_key(key, key));
    assert!(!holds_key(Path::new("/home/a/work"), key));
    assert!(!holds_key(Path::new("/home/a/.ap"), key));
}

#[test]
fn reply_status_cookie_and_body() {
    let raw =
        "HTTP/1.1 303 See Other\r\nSet-Cookie: apex_session_5=v; Path=/; HttpOnly\r\n\r\nbody";
    let (status, cookie, body) = parse_reply(raw).unwrap();
    assert_eq!(
        (status, cookie.as_deref(), body),
        (303, Some("apex_session_5=v"), "body")
    );
    assert!(parse_reply("nothing").is_none());
}

#[test]
fn busy_means_a_run_a_team_or_a_task_that_will_run() {
    let none = json!(null);
    let idle = json!({"state": "idle"});
    let quiet = json!({"tasks": [{"paused": true, "next": "x"}, {"paused": false, "next": null}]});
    assert!(!busy(&idle, &idle, &quiet));
    assert!(!busy(&none, &none, &none));
    assert!(busy(&json!({"state": "stopping"}), &idle, &none));
    assert!(busy(&idle, &json!({"state": "working"}), &none));
    assert!(!busy(&idle, &json!({"state": "done"}), &none));
    assert!(busy(
        &idle,
        &idle,
        &json!({"tasks": [{"paused": false, "next": "09:00"}]})
    ));
}
