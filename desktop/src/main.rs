//! The Apex window: it starts the backend as its child, shows its /app page, and stops it on exit.
//! No Tauri command exists, and no capability gives the page one.
#![windows_subsystem = "windows"]

mod backend;
mod pure;

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU16, Ordering};
use std::sync::{Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::{json, Value};
use tauri::menu::MenuBuilder;
use tauri::tray::{MouseButton, MouseButtonState, TrayIconBuilder, TrayIconEvent};
use tauri::webview::{NewWindowResponse, PageLoadEvent};
use tauri::{
    AppHandle, Manager, RunEvent, Url, WebviewUrl, WebviewWindow, WebviewWindowBuilder, WindowEvent,
};
use tauri_plugin_window_state::StateFlags;

use backend::{Backend, Job};

const WAIT_PAGE: &str = "http://tauri.localhost/index.html";
/// A browser session of the server ends after 12 hours.
const SESSION_RENEW: Duration = Duration::from_secs(11 * 3600);
const NEW_CHAT: &str =
    "fetch('/ui/api/agent/new',{method:'POST'}).finally(()=>location.assign('/app/chat'))";

/// What to do when the next page of the backend has loaded (the sign-in link has ended then).
enum After {
    Home,
    NewChat,
}

struct Shell {
    user_home: PathBuf,
    apex_home: PathBuf,
    folder: Mutex<PathBuf>,
    port: AtomicU16,
    backend: Mutex<Option<Backend>>,
    /// The engine takes a minute or more to load, so a change of folder does not stop it.
    engine: Job,
    engine_starting: AtomicBool,
    starting: Mutex<()>,
    after: Mutex<Option<After>>,
    signed_in: Mutex<Instant>,
    cookie: Mutex<Option<String>>,
    watching: AtomicBool,
}

/// A thread that panicked must not stop Quit and Open folder.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn main() {
    let app = tauri::Builder::default()
        // first, so that a second start ends before it does anything else
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            show(app)
        }))
        .plugin(
            tauri_plugin_window_state::Builder::new()
                // not VISIBLE: a quit from the tray must not make the next start hidden
                .with_state_flags(StateFlags::SIZE | StateFlags::POSITION | StateFlags::MAXIMIZED)
                .build(),
        )
        .setup(|app| {
            let user_home = PathBuf::from(std::env::var_os("USERPROFILE").ok_or("no user folder")?);
            // the same rule as apex_harness/auth.py
            let apex_home = std::env::var_os("APEX_HOME")
                .map(PathBuf::from)
                .unwrap_or_else(|| user_home.clone())
                .join(".apex");
            fs::create_dir_all(&apex_home)?;
            app.manage(Shell {
                folder: Mutex::new(first_folder(&apex_home, &user_home)),
                user_home,
                apex_home,
                port: AtomicU16::new(0),
                backend: Mutex::new(None),
                engine: Job::new()?,
                engine_starting: AtomicBool::new(false),
                starting: Mutex::new(()),
                after: Mutex::new(None),
                signed_in: Mutex::new(Instant::now()),
                cookie: Mutex::new(None),
                watching: AtomicBool::new(false),
            });
            build_window(app.handle())?;
            build_tray(app.handle())?;
            restart(app.handle());
            Ok(())
        })
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                api.prevent_close();
                let _ = window.hide();
                watch(window.app_handle().clone());
            }
        })
        .build(tauri::generate_context!());
    match app {
        Ok(app) => app.run(|app, event| {
            if let RunEvent::Exit = event {
                // closing the jobs ends the children and their children
                let shell = app.state::<Shell>();
                lock(&shell.backend).take();
                shell.engine.terminate();
            }
        }),
        Err(error) => {
            rfd::MessageDialog::new()
                .set_title("Apex")
                .set_description(format!("Apex could not open its window: {error}"))
                .show();
        }
    }
}

fn build_window(app: &AppHandle) -> tauri::Result<()> {
    let (navigation, popup) = (app.clone(), app.clone());
    WebviewWindowBuilder::new(app, "main", WebviewUrl::App("index.html".into()))
        .title("Apex")
        .inner_size(1280.0, 820.0)
        .min_inner_size(720.0, 500.0)
        // the chat page takes dropped files itself
        .disable_drag_drop_handler()
        .on_navigation(move |url| {
            if ours(&navigation, url) {
                return true;
            }
            open_outside(url);
            false
        })
        .on_new_window(move |url, _features| {
            if ours(&popup, &url) {
                let app = popup.clone();
                thread::spawn(move || navigate(&app, url));
            } else {
                open_outside(&url);
            }
            NewWindowResponse::Deny
        })
        .on_page_load(|window, payload| {
            if payload.event() == PageLoadEvent::Finished {
                loaded(&window, payload.url());
            }
        })
        .build()?;
    Ok(())
}

fn ours(app: &AppHandle, url: &Url) -> bool {
    let port = app.state::<Shell>().port.load(Ordering::SeqCst);
    pure::allowed(
        url.scheme(),
        url.host_str(),
        url.port_or_known_default(),
        port,
    )
}

fn open_outside(url: &Url) {
    if pure::external(url.scheme()) {
        backend::open_in_browser(url.as_str());
    }
}

fn loaded(window: &WebviewWindow, url: &Url) {
    if url.host_str() != Some("127.0.0.1") || url.path() == "/login" {
        return;
    }
    let shell = window.state::<Shell>();
    let after = lock(&shell.after).take(); // the lock ends here, before `shell` does
    match after {
        Some(After::Home) if !url.path().starts_with("/app") => {
            let mut home = url.clone();
            home.set_path("/app");
            home.set_query(None);
            let _ = window.navigate(home);
        }
        Some(After::NewChat) => {
            let _ = window.eval(NEW_CHAT);
        }
        _ => {}
    }
}

fn navigate(app: &AppHandle, url: Url) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.navigate(url);
    }
}

/// The waiting page, with a failure text or without one.
fn wait_page(app: &AppHandle, failure: &str) {
    if let Ok(mut url) = Url::parse(WAIT_PAGE) {
        if !failure.is_empty() {
            url.set_fragment(Some(&failure.replace('%', "%25")));
        }
        navigate(app, url);
    }
}

/// Open the backend with a new browser session.
fn sign_in(app: &AppHandle, after: After) {
    let shell = app.state::<Shell>();
    let port = shell.port.load(Ordering::SeqCst);
    match backend::login_url(&shell.user_home, &shell.apex_home, port) {
        Ok(url) => {
            *lock(&shell.after) = Some(after);
            *lock(&shell.signed_in) = Instant::now();
            navigate(app, url);
        }
        Err(failure) => wait_page(app, &failure),
    }
}

/// Stop the backend if it runs, and start it with the folder that is chosen now.
fn restart(app: &AppHandle) {
    let app = app.clone();
    thread::spawn(move || {
        let shell = app.state::<Shell>();
        let _one = lock(&shell.starting);
        lock(&shell.backend).take();
        lock(&shell.cookie).take();
        shell.port.store(0, Ordering::SeqCst);
        wait_page(&app, "");
        let folder = lock(&shell.folder).clone();
        match Backend::start(&shell.user_home, &shell.apex_home, &folder) {
            Ok(mut started) => {
                let port = started.port;
                shell.port.store(port, Ordering::SeqCst);
                let ready = started.wait_ready();
                *lock(&shell.backend) = Some(started);
                match ready {
                    Ok(()) => {
                        sign_in(&app, After::Home);
                        start_engine(&app);
                    }
                    Err(failure) => wait_page(&app, &failure),
                }
            }
            Err(failure) => wait_page(&app, &failure),
        }
    });
}

/// Load the model that setup saved, as `apex start` does. It does nothing if an engine answers already.
fn start_engine(app: &AppHandle) {
    let shell = app.state::<Shell>();
    if shell.engine_starting.swap(true, Ordering::SeqCst) {
        return;
    }
    let app = app.clone();
    thread::spawn(move || {
        let shell = app.state::<Shell>();
        if let Err(failure) = backend::run_engine(&shell.user_home, &shell.apex_home, &shell.engine)
        {
            rfd::MessageDialog::new()
                .set_title("Apex: the model did not start")
                .set_description(failure)
                .show();
        }
        shell.engine_starting.store(false, Ordering::SeqCst);
    });
}

// --- tray -----------------------------------------------------------------------------------------------------------

fn build_tray(app: &AppHandle) -> tauri::Result<()> {
    let menu = MenuBuilder::new(app)
        .text("show", "Show")
        .text("new", "New chat")
        .text("folder", "Open folder")
        .separator()
        .text("quit", "Quit")
        .build()?;
    let mut tray = TrayIconBuilder::with_id("apex")
        .tooltip("Apex")
        .menu(&menu)
        .show_menu_on_left_click(false)
        .on_menu_event(|app, event| match event.id().as_ref() {
            "show" => show(app),
            "new" => new_chat(app),
            "folder" => open_folder(app),
            "quit" => app.exit(0),
            _ => {}
        })
        .on_tray_icon_event(|tray, event| {
            if let TrayIconEvent::Click {
                button: MouseButton::Left,
                button_state: MouseButtonState::Up,
                ..
            } = event
            {
                show(tray.app_handle());
            }
        });
    if let Some(icon) = app.default_window_icon() {
        tray = tray.icon(icon.clone());
    }
    tray.build(app)?;
    Ok(())
}

fn raise(app: &AppHandle) {
    if let Some(window) = app.get_webview_window("main") {
        let _ = window.show();
        let _ = window.unminimize();
        let _ = window.set_focus();
    }
}

fn session_is_old(app: &AppHandle) -> bool {
    let shell = app.state::<Shell>();
    let old = lock(&shell.signed_in).elapsed() > SESSION_RENEW;
    old && shell.port.load(Ordering::SeqCst) != 0
}

fn show(app: &AppHandle) {
    raise(app);
    if session_is_old(app) {
        let app = app.clone();
        thread::spawn(move || sign_in(&app, After::Home));
    }
}

fn new_chat(app: &AppHandle) {
    raise(app);
    if session_is_old(app) {
        let app = app.clone();
        thread::spawn(move || sign_in(&app, After::NewChat));
    } else if let Some(window) = app.get_webview_window("main") {
        // only on a page of the backend, not on the waiting page
        if window
            .url()
            .is_ok_and(|url| url.host_str() == Some("127.0.0.1"))
        {
            let _ = window.eval(NEW_CHAT);
        }
    }
}

/// The native picker. The page cannot choose a folder.
fn open_folder(app: &AppHandle) {
    raise(app);
    let app = app.clone();
    thread::spawn(move || {
        let shell = app.state::<Shell>();
        let current = lock(&shell.folder).clone();
        let mut picker = rfd::FileDialog::new()
            .set_title("The folder that Apex works in")
            .set_directory(&current);
        if let Some(window) = app.get_webview_window("main") {
            picker = picker.set_parent(&window);
        }
        let Some(folder) = picker.pick_folder() else {
            return;
        };
        if !usable(&folder, &shell.apex_home) {
            rfd::MessageDialog::new()
                .set_title("Apex")
                .set_description(
                    "This folder holds the key of Apex itself. Choose a folder that has only your work files.",
                )
                .show();
            return;
        }
        if is_busy(&app) {
            let answer = rfd::MessageDialog::new()
                .set_title("Apex")
                .set_description("Work runs now or is scheduled. A change of folder stops the work that runs. Change the folder?")
                .set_buttons(rfd::MessageButtons::OkCancel)
                .show();
            if answer != rfd::MessageDialogResult::Ok {
                return;
            }
        }
        remember(&shell.apex_home, "folder", json!(folder.to_string_lossy()));
        *lock(&shell.folder) = folder;
        restart(&app);
    });
}

// --- close ----------------------------------------------------------------------------------------------------------

fn is_busy(app: &AppHandle) -> bool {
    let shell = app.state::<Shell>();
    let port = shell.port.load(Ordering::SeqCst);
    // no request when our child is gone: another program could have its port
    if port == 0 || !lock(&shell.backend).as_mut().is_some_and(Backend::alive) {
        return false;
    }
    let ask = |path: &str| -> Value {
        backend::get_json(
            &shell.user_home,
            &shell.apex_home,
            port,
            path,
            &mut lock(&shell.cookie),
        )
    };
    pure::busy(
        &ask("/ui/api/agent"),
        &ask("/ui/api/swarm"),
        &ask("/ui/api/schedule"),
    )
}

/// The window is hidden. Stay in the tray while there is work, then quit.
fn watch(app: AppHandle) {
    if app.state::<Shell>().watching.swap(true, Ordering::SeqCst) {
        return;
    }
    thread::spawn(move || {
        let shell = app.state::<Shell>();
        let hidden = || {
            app.get_webview_window("main")
                .is_some_and(|window| !window.is_visible().unwrap_or(true))
        };
        while hidden() {
            if !is_busy(&app) {
                app.exit(0);
                break;
            }
            if state(&shell.apex_home)["told"] != true {
                remember(&shell.apex_home, "told", json!(true));
                rfd::MessageDialog::new()
                    .set_title("Apex")
                    .set_description(
                        "Apex stays in the tray while work runs or is scheduled. To stop it, choose Quit on the tray icon.",
                    )
                    .show();
            }
            thread::sleep(Duration::from_secs(5));
        }
        shell.watching.store(false, Ordering::SeqCst);
    });
}

// --- the folder and what we remember ---------------------------------------------------------------------------------

fn state(apex_home: &Path) -> Value {
    read_json(&apex_home.join("desktop.json"))
}

fn read_json(path: &Path) -> Value {
    fs::read_to_string(path)
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or_else(|| json!({}))
}

/// Best effort: a full disk must not stop the program.
fn remember(apex_home: &Path, key: &str, value: Value) {
    let mut saved = state(apex_home);
    if !saved.is_object() {
        saved = json!({});
    }
    saved[key] = value;
    let _ = fs::write(apex_home.join("desktop.json"), saved.to_string());
}

fn usable(folder: &Path, apex_home: &Path) -> bool {
    match (folder.canonicalize(), apex_home.canonicalize()) {
        (Ok(folder), Ok(home)) => folder.is_dir() && !pure::holds_key(&folder, &home),
        _ => false,
    }
}

/// The folder from last time, from the environment or from setup; else ~/Apex, as `apex start` does.
fn first_folder(apex_home: &Path, user_home: &Path) -> PathBuf {
    let saved = |file: &str| {
        let value = read_json(&apex_home.join(file));
        value
            .get("folder")
            .and_then(Value::as_str)
            .map(PathBuf::from)
    };
    let named = [
        saved("desktop.json"),
        std::env::var_os("APEX_WORKSPACE").map(PathBuf::from),
        saved("setup.json"),
    ];
    let found = named.into_iter().flatten().find(|f| usable(f, apex_home));
    found.unwrap_or_else(|| {
        let folder = user_home.join("Apex");
        let _ = fs::create_dir_all(&folder);
        folder
    })
}
