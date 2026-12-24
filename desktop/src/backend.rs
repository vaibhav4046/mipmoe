//! Child processes (each in a Windows job, so that their children end with them) and requests to the backend.

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::os::windows::process::CommandExt;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

use serde_json::Value;
use tauri::Url;
use windows_sys::Win32::System::JobObjects::{
    AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
    SetInformationJobObject, TerminateJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
};
use windows_sys::Win32::UI::Shell::ShellExecuteW;
use windows_sys::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;

use crate::pure;

const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const START_TIMEOUT: Duration = Duration::from_secs(120);
const INSTALL: &str = "Apex is not installed for this user. Run install.ps1 from the Apex repository, then start Apex again.\n(For development, set APEX_PYTHON to a python.exe that has apex_harness.)";

/// The engine as `apex start` starts it. These two names are private to apex_harness/setup_wizard.py.
const ENGINE: &str = "\
from apex_harness import setup_wizard as w
try:
    model = w._saved_model()
    if model:
        w._start_engine(*model)
except w.Stop as problem:
    raise SystemExit(str(problem))
";

/// Every process in the job ends when the job closes, also when this program crashes.
pub struct Job(OwnedHandle);

impl Job {
    pub fn new() -> io::Result<Self> {
        // SAFETY: no security attributes and no name; the handle is checked before it is owned.
        let handle = unsafe { CreateJobObjectW(std::ptr::null(), std::ptr::null()) };
        if handle.is_null() {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: a new handle that nothing else owns.
        let job = Self(unsafe { OwnedHandle::from_raw_handle(handle.cast()) });
        let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        // SAFETY: the struct and its size match the information class.
        let ok = unsafe {
            SetInformationJobObject(
                job.0.as_raw_handle().cast(),
                JobObjectExtendedLimitInformation,
                std::ptr::from_ref(&limits).cast(),
                std::mem::size_of_val(&limits) as u32,
            )
        };
        if ok == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(job)
    }

    /// Start a process in this job.
    // ponytail: a child that starts a process before the assignment escapes; Python takes far longer to get there.
    fn spawn(&self, command: &mut Command) -> io::Result<Child> {
        let mut child = command.spawn()?;
        // SAFETY: both handles are open.
        let ok = unsafe {
            AssignProcessToJobObject(self.0.as_raw_handle().cast(), child.as_raw_handle().cast())
        };
        if ok == 0 {
            let error = io::Error::last_os_error();
            let _ = child.kill();
            return Err(error);
        }
        Ok(child)
    }

    pub fn terminate(&self) {
        // SAFETY: the handle is open.
        unsafe { TerminateJobObject(self.0.as_raw_handle().cast(), 0) };
    }
}

/// `python <args>` with no console window. The folder of the program is ~/.apex, not the folder of the user:
/// `-m` imports from the current folder first.
fn python(user_home: &Path, apex_home: &Path) -> Result<Command, String> {
    let from_env = std::env::var("APEX_PYTHON").ok();
    let program = pure::find_python(from_env.as_deref(), user_home).ok_or(INSTALL)?;
    let mut command = Command::new(program);
    command
        .current_dir(apex_home)
        .creation_flags(CREATE_NO_WINDOW)
        .stdin(Stdio::null())
        // the sign-in check is always on in the app
        .env_remove("APEX_AUTH")
        .env("PYTHONUNBUFFERED", "1")
        .env("PYTHONIOENCODING", "utf-8");
    Ok(command)
}

fn log_to(command: &mut Command, log: &Path) -> io::Result<()> {
    let file = File::create(log)?;
    command.stdout(file.try_clone()?).stderr(file);
    Ok(())
}

fn tail(log: &Path) -> String {
    let text = fs::read(log).unwrap_or_default();
    let text = String::from_utf8_lossy(&text);
    let mut lines: Vec<&str> = text.lines().rev().take(8).collect();
    lines.reverse();
    format!("Last lines of {}:\n{}", log.display(), lines.join("\n"))
}

/// The `apex ui` child and its job.
pub struct Backend {
    pub port: u16,
    child: Child,
    job: Job,
    log: std::path::PathBuf,
}

impl Backend {
    pub fn start(user_home: &Path, apex_home: &Path, folder: &Path) -> Result<Self, String> {
        let mut command = python(user_home, apex_home)?;
        let port = pure::free_port(pure::PREFERRED_PORT)
            .map_err(|e| format!("No free port on this computer: {e}. Restart the computer."))?;
        let log = apex_home.join("desktop-backend.log");
        command
            .args([
                "-m",
                "apex_harness",
                "ui",
                "--host",
                "127.0.0.1",
                "--no-browser",
            ])
            .args(["--port", &port.to_string()])
            .arg("--workspace")
            .arg(folder);
        let failed =
            |e: io::Error| format!("Apex could not start Python: {e}. Run install.ps1 again.");
        log_to(&mut command, &log).map_err(failed)?;
        let job = Job::new().map_err(failed)?;
        let child = job.spawn(&mut command).map_err(failed)?;
        Ok(Self {
            port,
            child,
            job,
            log,
        })
    }

    pub fn alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    pub fn wait_ready(&mut self) -> Result<(), String> {
        let started = Instant::now();
        while started.elapsed() < START_TIMEOUT {
            if !self.alive() {
                break;
            }
            if matches!(get(self.port, "/health", None), Ok(raw) if pure::parse_reply(&raw).is_some_and(|r| r.0 == 200))
            {
                return Ok(());
            }
            thread::sleep(Duration::from_millis(200));
        }
        Err(format!(
            "The Apex server did not answer. Quit Apex from the tray icon, then start it again. If it fails again, run install.ps1 again.\n\n{}",
            tail(&self.log)
        ))
    }
}

impl Drop for Backend {
    fn drop(&mut self) {
        self.job.terminate();
        let _ = self.child.wait(); // the port is free when this returns
    }
}

pub fn run_engine(user_home: &Path, apex_home: &Path, job: &Job) -> Result<(), String> {
    let mut command = python(user_home, apex_home)?;
    command.args(["-c", ENGINE]);
    let log = apex_home.join("desktop-engine.log");
    let failed = |e: io::Error| format!("The model could not be started: {e}");
    log_to(&mut command, &log).map_err(failed)?;
    let status = job
        .spawn(&mut command)
        .and_then(|mut child| child.wait())
        .map_err(failed)?;
    status.success().then_some(()).ok_or_else(|| tail(&log))
}

/// A one-use sign-in link from `apex auth login-link`. It comes through a pipe, so no other program sees it.
/// The key of Apex is never read here.
pub fn login_url(user_home: &Path, apex_home: &Path, port: u16) -> Result<Url, String> {
    let failed =
        "Apex could not sign the window in. Quit Apex from the tray icon, then start it again.";
    let output = python(user_home, apex_home)?
        .args(["-m", "apex_harness", "auth", "login-link", "--port"])
        .arg(port.to_string())
        .output()
        .map_err(|_| failed)?;
    let text = String::from_utf8_lossy(&output.stdout);
    let link = pure::login_link(&text, port).ok_or(failed)?;
    Url::parse(link).map_err(|_| failed.to_string())
}

/// One GET on the backend. It never goes to another host, and no proxy sees it.
fn get(port: u16, path: &str, cookie: Option<&str>) -> io::Result<String> {
    let timeout = Some(Duration::from_secs(5));
    let mut stream =
        TcpStream::connect_timeout(&([127, 0, 0, 1], port).into(), Duration::from_secs(2))?;
    stream.set_read_timeout(timeout)?;
    stream.set_write_timeout(timeout)?;
    let cookie = cookie
        .map(|c| format!("Cookie: {c}\r\n"))
        .unwrap_or_default();
    write!(
        stream,
        "GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{cookie}Connection: close\r\n\r\n"
    )?;
    let mut reply = Vec::new();
    stream.read_to_end(&mut reply)?;
    Ok(String::from_utf8_lossy(&reply).into_owned())
}

/// The JSON of a page route, or null. `cookie` keeps our own browser session, made from a sign-in link.
pub fn get_json(
    user_home: &Path,
    apex_home: &Path,
    port: u16,
    path: &str,
    cookie: &mut Option<String>,
) -> Value {
    for _ in 0..2 {
        if cookie.is_none() {
            let Ok(link) = login_url(user_home, apex_home, port) else {
                break;
            };
            let target = format!("{}?{}", link.path(), link.query().unwrap_or_default());
            let reply = get(port, &target, None).unwrap_or_default();
            *cookie = pure::parse_reply(&reply).and_then(|r| r.1);
        }
        let reply = get(port, path, cookie.as_deref()).unwrap_or_default();
        match pure::parse_reply(&reply) {
            Some((200, _, body)) => return serde_json::from_str(body).unwrap_or(Value::Null),
            Some((401, _, _)) => *cookie = None,
            _ => break,
        }
    }
    Value::Null
}

/// Without a command line: the address goes to Windows as it is.
pub fn open_in_browser(url: &str) {
    let wide = |text: &str| -> Vec<u16> { text.encode_utf16().chain([0]).collect() };
    let (verb, file) = (wide("open"), wide(url));
    // SAFETY: both strings end with a zero and live through the call; the other pointers may be null.
    unsafe {
        ShellExecuteW(
            std::ptr::null_mut(),
            verb.as_ptr(),
            file.as_ptr(),
            std::ptr::null(),
            std::ptr::null(),
            SW_SHOWNORMAL,
        )
    };
}
