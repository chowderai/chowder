//! `llama-server` discovery, launch, health checking, diagnostics, and shutdown.

use std::collections::VecDeque;
use std::ffi::OsString;
use std::io::{BufRead, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use super::{
    configure_server_environment, lock, ResolvedModelSpec, PROCESS_REAP_GRACE, SHUTDOWN_GRACE,
    STARTUP_TIMEOUT, STDERR_CHUNKS,
};

#[derive(Debug)]
pub(super) struct ServerProcess {
    pub(super) url: String,
    pub(super) child: Option<Child>,
    #[cfg(unix)]
    pub(super) death_write: Option<std::os::fd::OwnedFd>,
    pub(super) stderr_tail: Arc<Mutex<VecDeque<String>>>,
    pub(super) stderr_thread: Option<StderrDrain>,
}

impl ServerProcess {
    pub(super) fn external(url: String) -> Self {
        Self {
            url: url.trim_end_matches('/').to_string(),
            child: None,
            #[cfg(unix)]
            death_write: None,
            stderr_tail: Arc::new(Mutex::new(VecDeque::new())),
            stderr_thread: None,
        }
    }

    /// Whether the managed supervisor is still running. External test/deployment endpoints have no
    /// child handle and remain the caller's lifecycle responsibility, so they are treated as live.
    /// `try_wait` is non-blocking and also reaps an exited supervisor; the supervisor itself waits
    /// for llama-server, so its exit is a resident liveness signal. Shutdown still handles a wedged child
    /// that survives an exited supervisor.
    pub(super) fn is_running(&mut self) -> bool {
        match self.child.as_mut() {
            None => true,
            Some(child) => match child.try_wait() {
                Ok(None) => true,
                Ok(Some(_)) => false,
                Err(error) => {
                    eprintln!("chowder: failed to poll managed llama-server supervisor: {error}");
                    false
                }
            },
        }
    }

    pub(super) fn spawn(
        spec: &ResolvedModelSpec,
        external_url: Option<&str>,
        cancelled: &AtomicBool,
    ) -> Result<Self, String> {
        if let Some(url) = external_url {
            return Ok(Self::external(url.to_string()));
        }
        #[cfg(not(unix))]
        {
            let _ = spec;
            return Err("local llama-server management currently requires Unix".to_string());
        }
        #[cfg(unix)]
        {
            // Resolution belongs to planning. Never silently execute a different runtime
            // from the one whose identity is attached to this model and its cached output.
            let binary = recorded_server_binary(spec.server_binary.as_deref())?;
            if let Some(minimum) = spec.contract.min_llama_build {
                require_server_build(&binary, minimum)?;
            }
            Self::spawn_unix(spec, &binary, cancelled)
        }
    }

    #[cfg(unix)]
    pub(super) fn spawn_unix(
        spec: &ResolvedModelSpec,
        binary: &Path,
        cancelled: &AtomicBool,
    ) -> Result<Self, String> {
        use std::os::fd::{AsRawFd, FromRawFd};
        use std::os::unix::process::CommandExt;

        let listener = TcpListener::bind(("127.0.0.1", 0))
            .map_err(|e| format!("reserve llama-server port: {e}"))?;
        let port = listener
            .local_addr()
            .map_err(|e| format!("read reserved llama-server port: {e}"))?
            .port();
        drop(listener);

        let mut fds = [0_i32; 2];
        // SAFETY: `fds` points to two valid ints; successful `pipe` initializes both descriptors.
        if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
            return Err(format!(
                "create llama-server death pipe: {}",
                std::io::Error::last_os_error()
            ));
        }
        // SAFETY: successful pipe returned owned descriptors exactly once.
        let death_read = unsafe { std::os::fd::OwnedFd::from_raw_fd(fds[0]) };
        // SAFETY: same as above, for the write end.
        let death_write = unsafe { std::os::fd::OwnedFd::from_raw_fd(fds[1]) };
        let read_fd = death_read.as_raw_fd();
        let write_fd = death_write.as_raw_fd();
        // The supervisor must inherit the read end across exec.
        // SAFETY: `read_fd` is live for this call; fcntl does not take ownership.
        let flags = unsafe { libc::fcntl(read_fd, libc::F_GETFD) };
        if flags < 0
            || unsafe { libc::fcntl(read_fd, libc::F_SETFD, flags & !libc::FD_CLOEXEC) } < 0
        {
            return Err(format!(
                "make llama-server death pipe inheritable: {}",
                std::io::Error::last_os_error()
            ));
        }
        // Only the manager may own the write end. If the supervisor inherited it, closing the
        // manager's copy would never produce EOF and graceful shutdown would always hit SIGKILL.
        // SAFETY: `write_fd` is live for both calls; fcntl does not take ownership.
        let flags = unsafe { libc::fcntl(write_fd, libc::F_GETFD) };
        if flags < 0
            || unsafe { libc::fcntl(write_fd, libc::F_SETFD, flags | libc::FD_CLOEXEC) } < 0
        {
            return Err(format!(
                "make llama-server death-pipe writer private: {}",
                std::io::Error::last_os_error()
            ));
        }

        let args = build_server_args(binary, spec, port);
        let mut command = Command::new(&spec.python_executable);
        command
            .arg("-m")
            .arg("chowder.llm._supervisor")
            .arg(read_fd.to_string())
            .args(args)
            .stdout(Stdio::null())
            .stderr(Stdio::piped());
        configure_server_environment(&mut command, spec);
        command.process_group(0);
        let child = command
            .spawn()
            .map_err(|e| format!("spawn llama-server supervisor: {e}"))?;
        drop(death_read);

        let stderr_tail = Arc::new(Mutex::new(VecDeque::with_capacity(STDERR_CHUNKS)));
        let mut server = Self {
            url: format!("http://127.0.0.1:{port}"),
            child: Some(child),
            death_write: Some(death_write),
            stderr_tail: stderr_tail.clone(),
            stderr_thread: None,
        };
        if let Some(stderr) = server.child.as_mut().and_then(|child| child.stderr.take()) {
            server.stderr_thread = Some(StderrDrain::spawn(stderr, stderr_tail)?);
        }

        if let Err(error) = server.wait_ready(port, STARTUP_TIMEOUT, Some(cancelled)) {
            server.shutdown(SHUTDOWN_GRACE);
            return Err(format!("{error}{}", server.stderr_hint()));
        }
        Ok(server)
    }

    pub(super) fn stderr_hint(&self) -> String {
        let tail = lock(&self.stderr_tail);
        if tail.is_empty() {
            String::new()
        } else {
            format!(
                "\n--- llama-server stderr (last {} diagnostic chunks) ---\n{}",
                tail.len(),
                tail.iter().cloned().collect::<Vec<_>>().join("\n")
            )
        }
    }

    pub(super) fn wait_ready(
        &mut self,
        port: u16,
        timeout: Duration,
        cancelled: Option<&AtomicBool>,
    ) -> Result<(), String> {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if cancelled.is_some_and(|cancelled| cancelled.load(Ordering::Acquire)) {
                return Err("model load cancelled because the manager is closed".to_string());
            }
            if let Some(child) = &mut self.child {
                if let Some(status) = child
                    .try_wait()
                    .map_err(|e| format!("poll llama-server startup: {e}"))?
                {
                    return Err(format!("llama-server exited during startup ({status})"));
                }
            }
            if health_ready(port) {
                return Ok(());
            }
            thread::sleep(Duration::from_millis(100));
        }
        Err(format!(
            "llama-server not ready after {}s",
            timeout.as_secs()
        ))
    }

    pub(super) fn shutdown(&mut self, grace: Duration) {
        #[cfg(unix)]
        if let Some(child) = &mut self.child {
            let pgid = child.id() as i32;
            // Closing the death pipe asks the supervisor to terminate and reap llama-server. This
            // keeps the supervisor alive as the completion witness; signalling the whole group
            // would let the supervisor exit before llama-server had actually drained.
            if self.death_write.take().is_none() {
                // SAFETY: negative pid addresses the process group created for the supervisor.
                unsafe {
                    libc::kill(-pgid, libc::SIGTERM);
                }
            }
            let deadline = Instant::now() + grace;
            let mut supervisor_reaped = false;
            while Instant::now() < deadline {
                if !supervisor_reaped && child.try_wait().ok().flatten().is_some() {
                    supervisor_reaped = true;
                }
                if !process_group_exists(pgid) {
                    break;
                }
                thread::sleep(Duration::from_millis(50));
            }
            if process_group_exists(pgid) {
                // The group did not drain within the native deadline. The supervisor may already
                // have exited after forwarding SIGTERM, so escalate every surviving member rather
                // than treating the supervisor's status as proof that llama-server is gone.
                // SAFETY: the negative pid targets the process group created for the supervisor.
                unsafe {
                    libc::kill(-pgid, libc::SIGKILL);
                }
            }
            if !supervisor_reaped {
                let _ = child.wait();
            }
            let reap_deadline = Instant::now() + PROCESS_REAP_GRACE;
            while process_group_exists(pgid) && Instant::now() < reap_deadline {
                thread::sleep(Duration::from_millis(10));
            }
            if process_group_exists(pgid) {
                eprintln!("chowder: llama-server process group {pgid} still exists after SIGKILL");
            }
        }
        self.child.take();
        #[cfg(unix)]
        self.death_write.take();
        // EOF is not an ownership signal: an unrelated descendant may retain the pipe.
        // Dropping our worker stops its reads and joins it, independent of pipe EOF.
        self.stderr_thread.take();
    }
}

#[cfg(unix)]
pub(super) fn process_group_exists(pgid: i32) -> bool {
    // SAFETY: signal 0 probes the process group without delivering a signal.
    if unsafe { libc::kill(-pgid, 0) } == 0 {
        return true;
    }
    std::io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH)
}

impl Drop for ServerProcess {
    fn drop(&mut self) {
        self.shutdown(SHUTDOWN_GRACE);
    }
}

const STDERR_CHUNK_BYTES: u64 = 4096;

#[derive(Debug)]
pub(super) struct StderrDrain {
    stop: Option<std::sync::mpsc::Sender<()>>,
    worker: Option<thread::JoinHandle<()>>,
}

impl StderrDrain {
    #[cfg(unix)]
    fn spawn(
        reader: impl Read + std::os::fd::AsRawFd + Send + 'static,
        tail: Arc<Mutex<VecDeque<String>>>,
    ) -> Result<Self, String> {
        set_nonblocking(reader.as_raw_fd()).map_err(|e| format!("configure stderr pipe: {e}"))?;
        let (stop, stopped) = std::sync::mpsc::channel();
        let worker = thread::Builder::new()
            .name("chowder-llama-stderr".into())
            .spawn(move || {
                drain_stderr(
                    StoppablePipe {
                        reader,
                        stopped,
                        final_bytes: None,
                    },
                    &tail,
                )
            })
            .map_err(|e| format!("spawn llama-server stderr drain: {e}"))?;
        Ok(Self {
            stop: Some(stop),
            worker: Some(worker),
        })
    }
}

impl Drop for StderrDrain {
    fn drop(&mut self) {
        self.stop.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// Adapt a nonblocking pipe to the existing bounded diagnostic parser. Disconnecting
/// the owner's channel is EOF to the parser, including when a partial line is buffered.
#[cfg(unix)]
struct StoppablePipe<R> {
    reader: R,
    stopped: std::sync::mpsc::Receiver<()>,
    final_bytes: Option<usize>,
}

#[cfg(unix)]
impl<R: Read> Read for StoppablePipe<R> {
    fn read(&mut self, bytes: &mut [u8]) -> std::io::Result<usize> {
        use std::sync::mpsc::TryRecvError;
        loop {
            if self.final_bytes.is_none()
                && !matches!(self.stopped.try_recv(), Err(TryRecvError::Empty))
            {
                // Keep already queued diagnostics, but do not let an inherited writer
                // keep shutdown alive by flooding the pipe after the owner stops.
                self.final_bytes = Some(STDERR_CHUNKS * STDERR_CHUNK_BYTES as usize);
            }
            let limit = self.final_bytes.unwrap_or(bytes.len()).min(bytes.len());
            if limit == 0 {
                return Ok(0);
            }
            match self.reader.read(&mut bytes[..limit]) {
                Ok(size) => {
                    if let Some(remaining) = &mut self.final_bytes {
                        *remaining -= size;
                    }
                    return Ok(size);
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    if self.final_bytes.is_some() {
                        return Ok(0);
                    }
                    let _ = self.stopped.recv_timeout(Duration::from_millis(100));
                }
                result => return result,
            }
        }
    }
}

#[cfg(unix)]
fn set_nonblocking(fd: std::os::fd::RawFd) -> std::io::Result<()> {
    // SAFETY: callers retain ownership of the live descriptor through this call.
    let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
    if flags < 0 || unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(())
}

/// Preserve ordinary lines, but split oversized diagnostics into bounded pieces.
/// Invalid UTF-8 is diagnostic data, not a reason to abandon the child's pipe.
fn drain_stderr(reader: impl Read, tail: &Mutex<VecDeque<String>>) {
    let mut reader = std::io::BufReader::new(reader);
    let mut bytes = Vec::with_capacity(STDERR_CHUNK_BYTES as usize);
    loop {
        bytes.clear();
        match reader
            .by_ref()
            .take(STDERR_CHUNK_BYTES)
            .read_until(b'\n', &mut bytes)
        {
            Ok(0) | Err(_) => break,
            Ok(_) => {}
        }
        let line = String::from_utf8_lossy(&bytes)
            .trim_end_matches(['\r', '\n'])
            .to_owned();
        let mut tail = lock(tail);
        if tail.len() == STDERR_CHUNKS {
            tail.pop_front();
        }
        tail.push_back(line);
    }
}

fn health_ready(port: u16) -> bool {
    let deadline = Instant::now() + Duration::from_secs(1);
    let address = SocketAddr::from(([127, 0, 0, 1], port));
    let Ok(mut stream) = TcpStream::connect_timeout(&address, Duration::from_secs(1)) else {
        return false;
    };
    let remaining = deadline.saturating_duration_since(Instant::now());
    if remaining.is_zero() || stream.set_write_timeout(Some(remaining)).is_err() {
        return false;
    }
    if stream
        .write_all(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        .is_err()
    {
        return false;
    }
    // A per-read timeout alone lets a trickling peer extend startup indefinitely.
    // Keep one deadline and a fixed-size status buffer for the entire probe.
    let mut status = [0_u8; 1024];
    let mut used = 0;
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero()
            || stream.set_read_timeout(Some(remaining)).is_err()
            || used == status.len()
        {
            return false;
        }
        let read = match stream.read(&mut status[used..]) {
            Ok(0) | Err(_) => return false,
            Ok(read) => read,
        };
        if let Some(end) = status[used..used + read]
            .iter()
            .position(|&byte| byte == b'\n')
        {
            used += end + 1;
            break;
        }
        used += read;
    }
    let Ok(status) = std::str::from_utf8(&status[..used]) else {
        return false;
    };
    let mut fields = status.split_ascii_whitespace();
    matches!(fields.next(), Some("HTTP/1.1" | "HTTP/1.0")) && fields.next() == Some("200")
}

#[cfg(test)]
mod health_tests {
    use super::*;

    #[test]
    fn health_probe_deadline_is_not_extended_by_trickled_bytes() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let port = listener.local_addr().unwrap().port();
        let peer = thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            for byte in b"HTTP/1.1 200 OK\r\n" {
                if socket.write_all(&[*byte]).is_err() {
                    break;
                }
                thread::sleep(Duration::from_millis(150));
            }
        });
        let started = Instant::now();
        assert!(!health_ready(port));
        let elapsed = started.elapsed();
        peer.join().unwrap();
        assert!(elapsed < Duration::from_secs(2), "probe took {elapsed:?}");
    }

    #[test]
    fn stderr_drain_bounds_long_lines_and_survives_invalid_utf8() {
        let mut bytes = vec![b'x'; STDERR_CHUNK_BYTES as usize * (STDERR_CHUNKS + 1)];
        bytes.extend_from_slice(b"\ninvalid \xff\nlast diagnostic\r\n");
        let mut source = std::io::Cursor::new(bytes);
        let tail = Mutex::new(VecDeque::new());
        drain_stderr(&mut source, &tail);
        assert_eq!(source.position(), source.get_ref().len() as u64);
        let tail = lock(&tail);
        assert_eq!(tail.len(), STDERR_CHUNKS);
        assert_eq!(tail.back().unwrap(), "last diagnostic");
        assert!(tail.iter().any(|line| line == "invalid \u{fffd}"));
        assert!(tail
            .iter()
            .all(|line| line.len() <= 3 * STDERR_CHUNK_BYTES as usize));
    }

    #[cfg(unix)]
    #[test]
    fn stderr_owner_stops_with_writer_still_open_and_preserves_queued_tail() {
        use std::os::unix::net::UnixStream;
        let (reader, mut writer) = UnixStream::pair().unwrap();
        writer
            .write_all(b"final diagnostic without newline")
            .unwrap();
        let tail = Arc::new(Mutex::new(VecDeque::new()));
        let worker = StderrDrain::spawn(reader, tail.clone()).unwrap();
        let started = Instant::now();
        drop(worker);
        assert!(started.elapsed() < Duration::from_secs(1));
        assert_eq!(
            lock(&tail).back().unwrap(),
            "final diagnostic without newline"
        );
        // Still owned here: completion did not depend on the producer closing its pipe.
        drop(writer);
    }

    #[cfg(unix)]
    #[test]
    fn stopped_stderr_drain_bounds_a_continuously_readable_producer() {
        let (stop, stopped) = std::sync::mpsc::channel::<()>();
        drop(stop);
        let mut reader = StoppablePipe {
            reader: std::io::repeat(b'x'),
            stopped,
            final_bytes: None,
        };
        let mut output = Vec::new();
        reader.read_to_end(&mut output).unwrap();
        assert_eq!(output.len(), STDERR_CHUNKS * STDERR_CHUNK_BYTES as usize);
    }

    #[test]
    fn health_status_is_bounded_and_requires_exact_success_code() {
        for (response, expected) in [
            ("HTTP/1.1 200 OK\r\n".to_string(), true),
            ("HTTP/1.0 200 OK\r\n".to_string(), true),
            ("HTTP/1.1 2000 Invalid\r\n".to_string(), false),
            ("HTTP/1.1 503 Not Ready\r\n".to_string(), false),
            ("HTTP/1.1 200 OK".to_string(), false),
            (format!("HTTP/1.1 200 {}\r\n", "x".repeat(8192)), false),
        ] {
            let listener = TcpListener::bind(("127.0.0.1", 0)).unwrap();
            let port = listener.local_addr().unwrap().port();
            let peer = thread::spawn(move || {
                let (mut socket, _) = listener.accept().unwrap();
                socket
                    .set_read_timeout(Some(Duration::from_secs(2)))
                    .unwrap();
                socket
                    .set_write_timeout(Some(Duration::from_secs(2)))
                    .unwrap();
                let mut request = [0; 512];
                let _ = socket.read(&mut request);
                let _ = socket.write_all(response.as_bytes());
            });
            let ready = health_ready(port);
            peer.join().unwrap();
            assert_eq!(ready, expected);
        }
    }
}

pub(super) fn recorded_server_binary(binary: Option<&Path>) -> Result<PathBuf, String> {
    let binary = binary.ok_or_else(|| {
        "no llama-server binary was resolved; configure CHOWDER_LLAMA_SERVER_BIN or acquire \
         the catalog-pinned runtime, then resolve the model again"
            .to_string()
    })?;
    if !binary.is_file() {
        return Err(format!(
            "recorded llama-server binary {} is unavailable; restore it or resolve the model \
             again; automatic runtime substitution is not supported",
            binary.display()
        ));
    }
    Ok(binary.to_path_buf())
}

pub(super) fn parse_server_build(output: &str) -> Option<usize> {
    output.lines().find_map(|line| {
        let rest = line.trim().strip_prefix("version:")?.trim_start();
        // Two formats. Modern llama.cpp reports a semantic version with the build number
        // parenthesized: `version: 0.1.0-dev (build 10454, commit 4df29be4f)`. Older releases
        // and distro packages lead with the build number itself: `version: 10360 (48d22e295)`
        // and `version: b10361 (package)`.
        let token = match rest.split_once("(build ") {
            Some((_, parenthesized)) => {
                parenthesized.split(|c: char| !c.is_ascii_digit()).next()?
            }
            None => rest.split_whitespace().next()?,
        };
        token
            .strip_prefix('b')
            .unwrap_or(token)
            .parse()
            .ok()
            // Build 1 is llama.cpp's placeholder when the source tree has no git history (e.g. a
            // shallow clone), not a real build; treating it as unversioned keeps `min_llama_build`
            // contracts meaningful and routes the user to the explicit escape hatch instead.
            .filter(|build| *build > 1)
    })
}

type BuildCacheKey = (PathBuf, Option<SystemTime>, Option<u64>);
type BuildCacheValue = (Option<usize>, String);
// Reuse the shared cache dependency for bounded retention and per-binary
// single-flight; concurrent planners must not each launch the same probe.
static SERVER_BUILD_CACHE: LazyLock<quick_cache::sync::Cache<BuildCacheKey, BuildCacheValue>> =
    LazyLock::new(|| crate::model_cache::count_cache(32));

fn read_server_build(binary: &Path) -> Result<BuildCacheValue, String> {
    let metadata = std::fs::metadata(binary).ok();
    let key = (
        binary
            .canonicalize()
            .unwrap_or_else(|_| binary.to_path_buf()),
        metadata.as_ref().and_then(|m| m.modified().ok()),
        metadata.as_ref().map(std::fs::Metadata::len),
    );
    SERVER_BUILD_CACHE.get_or_insert_with(&key, || probe_server_build(binary))
}

// A binary's first launch after download includes macOS's scan of it and its libraries: 11.9 s for
// the managed llama-server on an M-series Mac (then 0.1 s), and longer on CI runners, so 10 s
// failed a fresh install's first query. Probe results use a bounded path/metadata cache. New processes, metadata changes
// or eviction can repeat probes, and later startup delays remain possible.
const SERVER_BUILD_PROBE_TIMEOUT: Duration = Duration::from_secs(60);

fn probe_server_build(binary: &Path) -> Result<BuildCacheValue, String> {
    probe_server_build_with_timeout(binary, SERVER_BUILD_PROBE_TIMEOUT)
}

#[cfg(not(unix))]
fn probe_server_build_with_timeout(
    _binary: &Path,
    _timeout: Duration,
) -> Result<BuildCacheValue, String> {
    Err("local llama-server management currently requires Unix".to_string())
}

/// Launch and collect a bounded version probe using one process owner.
#[cfg(unix)]
pub(super) fn probe_server_build_with_timeout(
    binary: &Path,
    timeout: Duration,
) -> Result<BuildCacheValue, String> {
    use std::os::unix::process::CommandExt;
    Command::new(binary)
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0)
        .spawn()
        .map_err(|e| e.to_string())
        .and_then(|child| collect_server_build_probe(child, timeout))
        .map_err(|error| format!("run {} --version: {error}", binary.display()))
}

/// Owns a probe launched in its own process group with piped stdout/stderr.
/// The same owner polls both pipes and reaps the child on every exit path.
#[cfg(unix)]
pub(super) fn collect_server_build_probe(
    child: Child,
    timeout: Duration,
) -> Result<BuildCacheValue, String> {
    use std::os::fd::AsRawFd;
    struct Probe {
        child: Child,
        owns_child: bool,
    }
    impl Probe {
        fn exit_status(&mut self) -> Result<Option<(i32, i32)>, String> {
            // Observe exit without reaping: the unreaped leader reserves its PID until
            // Drop has terminated inherited pipe writers in that process group.
            let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
            // SAFETY: info is valid writable storage; this owner alone waits for child.
            let result = unsafe {
                libc::waitid(
                    libc::P_PID,
                    self.child.id(),
                    &mut info,
                    libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
                )
            };
            if result != 0 {
                let error = std::io::Error::last_os_error();
                if error.kind() == std::io::ErrorKind::Interrupted {
                    return Ok(None);
                }
                if error.raw_os_error() == Some(libc::ECHILD) {
                    // A foreign reaper invalidates our process identity; never signal it.
                    self.owns_child = false;
                }
                return Err(error.to_string());
            }
            // SAFETY: waitid initialized the child-status fields (zero PID means pending).
            Ok(unsafe { (info.si_pid() != 0).then(|| (info.si_code, info.si_status())) })
        }
    }
    impl Drop for Probe {
        fn drop(&mut self) {
            if self.owns_child {
                // SAFETY: the group's leader is still our unreaped child, so its PID
                // cannot be recycled. Terminate descendants before releasing ownership.
                unsafe { libc::kill(-(self.child.id() as i32), libc::SIGKILL) };
                let _ = self.child.wait();
            }
        }
    }

    fn read_pipe(pipe: &mut impl Read, output: &mut Vec<u8>) -> std::io::Result<bool> {
        let mut bytes = [0; 4096];
        match pipe.read(&mut bytes) {
            Ok(0) => Ok(true),
            Ok(size) => {
                output.extend_from_slice(&bytes[..size]);
                Ok(false)
            }
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::Interrupted
                ) =>
            {
                Ok(false)
            }
            Err(error) => Err(error),
        }
    }

    let mut probe = Probe {
        child,
        owns_child: true,
    };
    let mut stdout = probe.child.stdout.take().expect("piped stdout");
    let mut stderr = probe.child.stderr.take().expect("piped stderr");
    for fd in [stdout.as_raw_fd(), stderr.as_raw_fd()] {
        set_nonblocking(fd).map_err(|e| e.to_string())?;
    }
    let deadline = Instant::now() + timeout;
    let (mut out, mut err) = (Vec::new(), Vec::new());
    loop {
        if Instant::now() >= deadline {
            return Err("version probe timed out".into());
        }
        let out_done = read_pipe(&mut stdout, &mut out).map_err(|e| e.to_string())?;
        let err_done = read_pipe(&mut stderr, &mut err).map_err(|e| e.to_string())?;
        if out.len() + err.len() > 64 * 1024 {
            return Err("version probe exceeded 64 KiB output limit".into());
        }
        if let Some((code, status)) = probe.exit_status()? {
            if code != libc::CLD_EXITED || status != 0 {
                let kind = if code == libc::CLD_EXITED {
                    "exit code"
                } else {
                    "signal"
                };
                return Err(format!("version probe exited with {kind} {status}"));
            }
            if out_done && err_done {
                let combined = format!(
                    "{}\n{}",
                    String::from_utf8_lossy(&out),
                    String::from_utf8_lossy(&err)
                );
                return Ok((parse_server_build(&combined), combined));
            }
        }
        thread::sleep(Duration::from_millis(10));
    }
}

/// The canonical parsed llama-server build used by both launch validation and Python's tuning
/// fingerprint. Keeping the parser/cache here prevents the policy layer from inventing a second
/// interpretation of `llama-server --version`.
#[pyfunction]
pub(crate) fn llama_server_build(binary: &str) -> PyResult<Option<usize>> {
    read_server_build(Path::new(binary))
        .map(|(build, _output)| build)
        .map_err(PyRuntimeError::new_err)
}

fn require_server_build(binary: &Path, minimum: usize) -> Result<(), String> {
    let (installed, version_output) = read_server_build(binary)?;
    let Some(installed) = installed else {
        if crate::config::env_flag("CHOWDER_LLAMA_ALLOW_UNKNOWN_BUILD") {
            return Ok(());
        }
        return Err(format!(
            "could not read a nonzero llama-server build from `{} --version`: {}; set \
             CHOWDER_LLAMA_ALLOW_UNKNOWN_BUILD=1 to use an unversioned package at your own risk",
            binary.display(),
            version_output.trim()
        ));
    };
    if installed < minimum {
        return Err(format!(
            "this model requires llama-server build {minimum} or newer; found build {installed} at {}. \
             Upgrade llama.cpp (on macOS: `brew upgrade llama.cpp`) or set \
             CHOWDER_LLAMA_SERVER_BIN to a newer build",
            binary.display()
        ));
    }
    Ok(())
}

pub(super) fn build_server_args(
    binary: &Path,
    spec: &ResolvedModelSpec,
    port: u16,
) -> Vec<OsString> {
    let runtime = &spec.runtime;
    let contract = &spec.contract;
    let mut args = vec![
        binary.as_os_str().to_owned(),
        "--model".into(),
        spec.gguf_path.as_os_str().to_owned(),
        "--host".into(),
        "127.0.0.1".into(),
        "--port".into(),
        port.to_string().into(),
        "--ctx-size".into(),
        runtime.ctx_size.to_string().into(),
        "--parallel".into(),
        runtime.parallel.to_string().into(),
        "--batch-size".into(),
        runtime.batch_size.to_string().into(),
        "--ubatch-size".into(),
        runtime.ubatch_size.to_string().into(),
        "--gpu-layers".into(),
        if spec.llama_gpu_enabled {
            runtime.gpu_layers.clone()
        } else {
            "0".to_string()
        }
        .into(),
    ];
    if let Some(threads) = runtime.threads {
        args.extend(["--threads".into(), threads.to_string().into()]);
    }
    if let Some(threads_batch) = runtime.threads_batch {
        args.extend(["--threads-batch".into(), threads_batch.to_string().into()]);
    }
    args.push(
        if runtime.cont_batching {
            "--cont-batching"
        } else {
            "--no-cont-batching"
        }
        .into(),
    );
    args.push(
        if runtime.context_shift {
            "--context-shift"
        } else {
            "--no-context-shift"
        }
        .into(),
    );
    // Unset inherits the pinned llama.cpp build’s default. Split versus unified KV
    // performance depends on workload; explicit Some pins either choice.
    // See _OMITTABLE_LLAMA_FIELDS in runtime_config.py for measurements.
    if let Some(unified) = runtime.kv_unified {
        args.push(
            if unified {
                "--kv-unified"
            } else {
                "--no-kv-unified"
            }
            .into(),
        );
    }
    if let Some(mb) = runtime.cache_ram {
        args.extend(["--cache-ram".into(), mb.to_string().into()]);
    }
    args.extend(["--flash-attn".into(), runtime.flash_attn.as_str().into()]);
    if runtime.mlock {
        args.push("--mlock".into());
    }
    if contract.jinja {
        args.push("--jinja".into());
    }
    if let Some(mmproj) = &contract.mmproj {
        args.extend(["--mmproj".into(), mmproj.as_os_str().to_owned()]);
        if !spec.llama_gpu_enabled {
            args.push("--no-mmproj-offload".into());
        }
        // The image budget only exists with a vision projector. An explicit runtime value wins;
        // otherwise only a model that declares its own budget gets one, never a shared default:
        // llama.cpp replaces the model's built-in maximum rather than lowering it.
        if let Some(tokens) = runtime.image_max_tokens.or(contract.image_max_tokens) {
            args.extend(["--image-max-tokens".into(), tokens.to_string().into()]);
        }
    }
    if contract.embedding {
        args.push("--embedding".into());
        if let Some(pooling) = &contract.pooling {
            args.extend(["--pooling".into(), pooling.into()]);
        }
        if let Some(normalize) = contract.embd_normalize {
            args.extend(["--embd-normalize".into(), normalize.to_string().into()]);
        }
    }
    args
}

pub(super) fn looks_like_oom(error: &str) -> bool {
    const SIGNATURES: &[&str] = &[
        "out of memory",
        "failed to allocate",
        "unable to allocate",
        "cannot allocate",
        "bad_alloc",
        "insufficient memory",
        "compute error",
        "cudamalloc",
        "cublas_status_alloc_failed",
    ];
    let lower = error.to_ascii_lowercase();
    SIGNATURES.iter().any(|signature| lower.contains(signature))
}

#[pyfunction]
pub(crate) fn llama_server_looks_like_oom(error: &str) -> bool {
    looks_like_oom(error)
}
