use super::super::process::{build_server_args, parse_server_build, process_group_exists};
use super::super::spec::LlamaModelContract;
use super::super::{configure_server_environment, llama_server_looks_like_oom};
use super::*;

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

#[test]
fn timeout_conversion_rejects_unrepresentable_values_without_panicking() {
    for seconds in [-1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY, f64::MAX] {
        assert_eq!(checked_timeout(seconds), None, "seconds={seconds}");
    }
    assert_eq!(checked_timeout(0.0), Some(Duration::ZERO));
    assert_eq!(checked_timeout(0.125), Some(Duration::from_millis(125)));
    assert_eq!(checked_timeout(120.0), Some(Duration::from_secs(120)));
    // This fits Duration but not a future platform Instant on supported targets.
    let huge = u64::MAX as f64 / 2.0;
    if Instant::now()
        .checked_add(Duration::try_from_secs_f64(huge).unwrap())
        .is_none()
    {
        assert_eq!(checked_timeout(huge), None);
    }
}

#[test]
#[cfg(unix)]
fn launch_requires_the_recorded_binary() {
    use super::super::process::recorded_server_binary;

    let dir = ScratchDir::new("chowder-recorded-binary");
    let binary = dir.path().join("llama-server");
    assert!(recorded_server_binary(None)
        .unwrap_err()
        .contains("resolve"));
    assert!(recorded_server_binary(Some(&binary))
        .unwrap_err()
        .contains("automatic runtime substitution is not supported"));
    std::fs::write(&binary, b"synthetic; never executed").unwrap();
    assert_eq!(recorded_server_binary(Some(&binary)).unwrap(), binary);
    std::fs::remove_file(&binary).unwrap();
    assert!(recorded_server_binary(Some(&binary)).is_err());
}

#[test]
fn parses_numeric_llama_server_build() {
    assert_eq!(
        parse_server_build("version: 10360 (48d22e295)\nbuilt with clang"),
        Some(10360)
    );
    assert_eq!(parse_server_build("version: 9200 (old)"), Some(9200));
    assert_eq!(parse_server_build("version: b10361 (package)"), Some(10361));
    assert_eq!(
        parse_server_build("version: 0.1.0-dev (build 10454, commit 4df29be4f)"),
        Some(10454)
    );
    assert_eq!(
        // A source tree without git history stamps the build-1 placeholder; that is the
        // unversioned case, not a real build number.
        parse_server_build("version: 0.1.0-dev (build 1, commit 4df29be)"),
        None
    );
    assert_eq!(parse_server_build("version: 0.1.0-dev (build 0)"), None);
    assert_eq!(parse_server_build("version: 0 (unknown)"), None);
    assert_eq!(parse_server_build("llama-server unknown"), None);
}

#[test]
#[cfg(unix)]
fn concurrent_build_checks_share_one_probe() {
    use super::super::process::llama_server_build;
    use std::os::unix::fs::PermissionsExt;

    let dir = ScratchDir::new("chowder-build-probe");
    let binary = dir.path().join("llama-server");
    let calls = dir.path().join("calls");
    std::fs::write(
        &binary,
        format!(
            "#!/bin/sh\necho call >> '{}'\nsleep 0.1\necho 'version: 10454 (test)'\n",
            calls.display()
        ),
    )
    .unwrap();
    std::fs::set_permissions(&binary, std::fs::Permissions::from_mode(0o700)).unwrap();
    let barrier = Arc::new(std::sync::Barrier::new(8));
    let workers: Vec<_> = (0..8)
        .map(|_| {
            let binary = binary.clone();
            let barrier = barrier.clone();
            thread::spawn(move || {
                barrier.wait();
                assert_eq!(
                    llama_server_build(binary.to_str().unwrap()).unwrap(),
                    Some(10454)
                );
            })
        })
        .collect();
    for worker in workers {
        worker.join().unwrap();
    }
    assert_eq!(std::fs::read_to_string(calls).unwrap().lines().count(), 1);
}

#[test]
fn classifies_server_oom_diagnostics() {
    assert!(llama_server_looks_like_oom("ggml_metal: Compute error"));
    assert!(llama_server_looks_like_oom("failed to allocate buffer"));
    assert!(!llama_server_looks_like_oom("invalid GGUF magic"));
}

#[test]
#[cfg(unix)]
fn build_probe_bounds_wait_and_output_and_reaps_failures() {
    use super::super::process::collect_server_build_probe;
    use std::os::unix::fs::PermissionsExt;
    use std::os::unix::process::CommandExt;
    use std::process::{Command, Stdio};

    let dir = ScratchDir::new("chowder-probe-failures");
    for (name, body, timeout, expected) in [
        (
            "hang",
            "exec sleep 60".to_string(),
            Duration::from_millis(200),
            "timed out",
        ),
        (
            "flood",
            format!("while :; do printf '%s' '{}'; done", "x".repeat(4096)),
            Duration::from_secs(2),
            "output limit",
        ),
        (
            "failed",
            "echo 'version: 10454 (test)'; exit 1".to_string(),
            Duration::from_secs(2),
            "exited with",
        ),
        (
            "inherited-pipe",
            "sleep 60 & echo 'version: 10454 (test)'; exit 0".to_string(),
            Duration::from_millis(200),
            "timed out",
        ),
    ] {
        let binary = dir.path().join(name);
        std::fs::write(&binary, format!("#!/bin/sh\n{body}\n")).unwrap();
        std::fs::set_permissions(&binary, std::fs::Permissions::from_mode(0o700)).unwrap();
        let child = Command::new(&binary)
            .arg("--version")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .process_group(0)
            .spawn()
            .unwrap();
        // Capture ownership before the deadline starts; a timed-out child need not have
        // executed even its first shell instruction for its reaping to be testable.
        let pid = child.id() as i32;
        let started = Instant::now();
        let error = collect_server_build_probe(child, timeout).unwrap_err();
        assert!(error.contains(expected), "{name}: {error}");
        assert!(started.elapsed() < Duration::from_secs(3));
        // SAFETY: signal zero only tests existence; it cannot signal another process.
        assert_eq!(
            unsafe { libc::kill(pid, 0) },
            -1,
            "probe child survived: {pid}"
        );
        assert_eq!(
            std::io::Error::last_os_error().raw_os_error(),
            Some(libc::ESRCH)
        );
    }
}

#[test]
#[cfg(unix)]
fn build_probe_retains_exited_leader_until_pipe_writers_finish() {
    use super::super::process::collect_server_build_probe;
    use std::os::unix::process::CommandExt;
    use std::process::{Command, Stdio};

    // The parent exits first. Its inherited pipe writer must still see the owned
    // (unreaped) leader, which reserves the process-group identity until cleanup.
    let child = Command::new("/bin/sh")
        .args([
            "-c",
            "leader=$$; (sleep 0.2; if kill -0 \"$leader\" 2>/dev/null; then echo 'version: 10454 (test)'; else echo 'leader already reaped'; fi) & exit 0",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0)
        .spawn()
        .unwrap();
    let (build, output) = collect_server_build_probe(child, Duration::from_secs(3)).unwrap();
    assert_eq!(build, Some(10454), "{output}");
}
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::thread;

#[cfg(unix)]
const FIXTURE_MAX_LIFETIME_SECS: u64 = 120;

#[cfg(unix)]
static NEXT_SCRATCH_DIR: AtomicUsize = AtomicUsize::new(0);

#[cfg(unix)]
struct ScratchDir(PathBuf);

#[cfg(unix)]
impl ScratchDir {
    fn new(prefix: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "{prefix}-{}-{}",
            std::process::id(),
            NEXT_SCRATCH_DIR.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

#[cfg(unix)]
impl Drop for ScratchDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn spec(name: &str, vision: bool) -> ResolvedModelSpec {
    ResolvedModelSpec {
        gguf_path: PathBuf::from(format!("/{name}.gguf")),
        runtime: LlamaCppConfig {
            parallel: 8,
            ctx_size: 32_000,
            batch_size: 4096,
            ubatch_size: 4096,
            threads: None,
            threads_batch: None,
            gpu_layers: "all".into(),
            flash_attn: "on".into(),
            mlock: true,
            cont_batching: true,
            context_shift: false,
            kv_unified: None,
            cache_ram: Some(0),
            image_max_tokens: None,
        },
        runtime_source: "profiled".into(),
        runtime_fingerprint: None,
        llama_gpu_enabled: true,
        contract: LlamaModelContract {
            jinja: true,
            mmproj: vision.then(|| PathBuf::from("/vision.gguf")),
            min_llama_build: None,
            embedding: false,
            pooling: None,
            embd_normalize: None,
            image_max_tokens: None,
        },
        python_executable: PathBuf::from("python"),
        server_binary: None,
        cuda_backend: None,
        cuda_library_dirs: Vec::new(),
    }
}

fn manager(
    idle_timeout: Option<Duration>,
    spawn: impl Fn(&ResolvedModelSpec) -> Result<ServerProcess, String> + Send + Sync + 'static,
) -> Arc<ManagerInner> {
    Arc::new(ManagerInner {
        state: Mutex::new(ManagerState::default()),
        state_changed: Condvar::new(),
        load: Mutex::new(()),
        idle_timeout,
        upgrade_timeout: DEFAULT_UPGRADE_TIMEOUT,
        cancelled: AtomicBool::new(false),
        spawn: Arc::new(move |spec, _cancelled| spawn(spec)),
    })
}

fn external(spec: &ResolvedModelSpec) -> Result<ServerProcess, String> {
    Ok(ServerProcess::external(format!(
        "http://test/{}",
        spec.gguf_path.display()
    )))
}

#[test]
fn last_native_drop_releases_and_wakes_waiter() {
    let activity = Arc::new(ModelActivity::default());
    let lease = activity.acquire();
    assert_eq!(activity.active(), 1);

    let waiting = activity.clone();
    let (tx, rx) = mpsc::channel();
    let waiter = thread::spawn(move || {
        tx.send(waiting.wait_idle(Duration::from_secs(5))).unwrap();
    });

    drop(lease);
    assert!(rx.recv_timeout(Duration::from_secs(1)).unwrap());
    waiter.join().unwrap();
    assert_eq!(activity.active(), 0);
    assert!(activity.idle_for().is_some());
}

#[test]
fn idle_wait_times_out_while_a_lease_is_live() {
    let activity = Arc::new(ModelActivity::default());
    let _lease = activity.acquire();
    assert!(!activity.wait_idle(Duration::from_millis(1)));
    assert_eq!(activity.active(), 1);
    assert!(activity.idle_for().is_none());
}

#[test]
fn resident_is_reused_without_resolving_or_spawning_twice() {
    let spawns = Arc::new(AtomicUsize::new(0));
    let spawn_count = spawns.clone();
    let manager = manager(None, move |spec| {
        spawn_count.fetch_add(1, Ordering::Relaxed);
        external(spec)
    });
    let resolves = AtomicUsize::new(0);
    let (_url, first, concurrency) = manager
        .acquire("infer", false, || {
            resolves.fetch_add(1, Ordering::Relaxed);
            Ok(spec("infer", false))
        })
        .unwrap();
    assert_eq!(concurrency, 8);
    drop(first);
    let (_url, second, concurrency) = manager
        .acquire("infer", false, || {
            resolves.fetch_add(1, Ordering::Relaxed);
            Ok(spec("infer", false))
        })
        .unwrap();
    assert_eq!(concurrency, 8);
    drop(second);
    assert_eq!(spawns.load(Ordering::Relaxed), 1);
    assert_eq!(resolves.load(Ordering::Relaxed), 1);
}

#[cfg(unix)]
#[test]
fn exited_managed_resident_is_reaped_and_respawned_on_the_next_pin() {
    use std::os::unix::process::CommandExt;

    let spawns = Arc::new(AtomicUsize::new(0));
    let spawn_count = spawns.clone();
    let manager = manager(None, move |_spec| {
        let attempt = spawn_count.fetch_add(1, Ordering::Relaxed);
        if attempt == 0 {
            let mut command = Command::new("/bin/sh");
            command.arg("-c").arg("exit 0").process_group(0);
            let child = command.spawn().expect("spawn short-lived managed child");
            Ok(ServerProcess {
                url: "http://127.0.0.1:1".into(),
                child: Some(child),
                death_write: None,
                stderr_tail: Arc::new(Mutex::new(VecDeque::new())),
                stderr_thread: None,
            })
        } else {
            Ok(ServerProcess::external(
                "http://127.0.0.1:replacement".into(),
            ))
        }
    });
    let resolves = AtomicUsize::new(0);

    let (first_url, first, _) = manager
        .acquire("infer", false, || {
            resolves.fetch_add(1, Ordering::Relaxed);
            Ok(spec("infer", false))
        })
        .unwrap();
    assert_eq!(first_url, "http://127.0.0.1:1");
    drop(first);

    let resident = lock(&manager.state).residents["infer"].clone();
    let deadline = Instant::now() + Duration::from_secs(2);
    while resident.is_running() {
        assert!(Instant::now() < deadline, "short-lived child did not exit");
        thread::sleep(Duration::from_millis(10));
    }
    assert!(
        !manager.resident_satisfies("infer", false),
        "a dead managed child must not be announced as a warm resident"
    );

    let (second_url, second, _) = manager
        .acquire("infer", false, || {
            resolves.fetch_add(1, Ordering::Relaxed);
            Ok(spec("infer", false))
        })
        .unwrap();
    drop(second);
    assert_eq!(second_url, "http://127.0.0.1:replacement");
    assert_eq!(spawns.load(Ordering::Relaxed), 2);
    assert_eq!(resolves.load(Ordering::Relaxed), 2);
}

#[test]
fn oom_evicts_one_idle_resident_and_retries() {
    let big_attempts = Arc::new(AtomicUsize::new(0));
    let attempts = big_attempts.clone();
    let manager = manager(None, move |model| {
        if model.gguf_path.ends_with("big.gguf") && attempts.fetch_add(1, Ordering::Relaxed) == 0 {
            Err("ggml: out of memory".to_string())
        } else {
            external(model)
        }
    });
    let (_, old, _) = manager
        .acquire("old", false, || Ok(spec("old", false)))
        .unwrap();
    drop(old);
    let (_, big, _) = manager
        .acquire("big", false, || Ok(spec("big", false)))
        .unwrap();
    drop(big);
    assert_eq!(manager.resident_names(), vec!["big"]);
    assert_eq!(big_attempts.load(Ordering::Relaxed), 2);
}

#[test]
fn oom_does_not_reduce_the_resolved_configuration() {
    let attempted = Arc::new(Mutex::new(Vec::new()));
    let attempts = attempted.clone();
    let manager = manager(None, move |model| {
        lock(&attempts).push((model.runtime.parallel, model.runtime.ubatch_size));
        if model.runtime.ubatch_size > 512 {
            Err("Metal compute error: out of memory".to_string())
        } else {
            external(model)
        }
    });
    let mut model = spec("fallback", false);
    model.runtime.parallel = 4;
    model.runtime.ubatch_size = 2048;
    let error = manager
        .acquire("fallback", false, || Ok(model))
        .unwrap_err();
    assert!(error.to_string().contains("resolved configuration"));
    assert_eq!(*lock(&attempted), vec![(4, 2048)]);
    assert!(manager.resident_names().is_empty());
}

#[test]
fn non_resource_startup_error_never_tries_fallback() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let count = attempts.clone();
    let manager = manager(None, move |_model| {
        count.fetch_add(1, Ordering::Relaxed);
        Err("unknown option --kv-unified".to_string())
    });
    let model = spec("invalid", false);

    let error = manager.acquire("invalid", false, || Ok(model)).unwrap_err();

    assert!(error.to_string().contains("unknown option"));
    assert_eq!(attempts.load(Ordering::Relaxed), 1);
}

#[test]
fn oom_never_evicts_a_live_resident() {
    let manager = manager(None, |model| {
        if model.gguf_path.ends_with("big.gguf") {
            Err("CUDA out of memory".to_string())
        } else {
            external(model)
        }
    });
    let (_, live, _) = manager
        .acquire("live", false, || Ok(spec("live", false)))
        .unwrap();
    let error = manager
        .acquire("big", false, || Ok(spec("big", false)))
        .unwrap_err();
    assert!(error.to_string().starts_with("not enough memory"));
    assert_eq!(manager.resident_names(), vec!["live"]);
    drop(live);
}

#[test]
fn concurrent_cold_acquires_single_flight_the_spawn() {
    let spawns = Arc::new(AtomicUsize::new(0));
    let count = spawns.clone();
    let manager = manager(None, move |model| {
        count.fetch_add(1, Ordering::Relaxed);
        thread::sleep(Duration::from_millis(20));
        external(model)
    });
    let handles: Vec<_> = (0..2)
        .map(|_| {
            let manager = manager.clone();
            thread::spawn(move || {
                manager
                    .acquire("shared", false, || Ok(spec("shared", false)))
                    .unwrap()
                    .1
            })
        })
        .collect();
    let leases: Vec<_> = handles
        .into_iter()
        .map(|handle| handle.join().unwrap())
        .collect();
    assert_eq!(spawns.load(Ordering::Relaxed), 1);
    assert_eq!(manager.total_in_use(), 2);
    drop(leases);
    assert_eq!(manager.total_in_use(), 0);
}

#[test]
fn vision_upgrade_waits_for_text_lease_then_replaces_once() {
    let spawns = Arc::new(AtomicUsize::new(0));
    let count = spawns.clone();
    let manager = manager(None, move |model| {
        count.fetch_add(1, Ordering::Relaxed);
        external(model)
    });
    let (_, text, _) = manager
        .acquire("infer", false, || Ok(spec("infer", false)))
        .unwrap();
    let upgrading = manager.clone();
    let (tx, rx) = mpsc::channel();
    let handle = thread::spawn(move || {
        let result = upgrading.acquire("infer", true, || Ok(spec("infer", true)));
        tx.send(result.map(|(_, lease, _)| lease)).unwrap();
    });
    let deadline = Instant::now() + Duration::from_secs(1);
    while !lock(&manager.state).upgrading.contains("infer") {
        assert!(
            Instant::now() < deadline,
            "upgrade never entered its drain wait"
        );
        thread::sleep(Duration::from_millis(1));
    }
    assert!(matches!(rx.try_recv(), Err(mpsc::TryRecvError::Empty)));
    drop(text);
    let vision = rx.recv_timeout(Duration::from_secs(1)).unwrap().unwrap();
    drop(vision);
    handle.join().unwrap();
    assert_eq!(spawns.load(Ordering::Relaxed), 2);
    assert!(lock(&manager.state).residents["infer"].vision);
}

#[test]
fn resident_satisfies_answers_the_same_question_try_fast_does() {
    // Progress warmth must agree with try_fast so real loads are neither hidden
    // nor reported for already-warm pins.
    let manager = manager(None, external);
    assert!(
        !manager.resident_satisfies("infer", false),
        "nothing is resident yet"
    );

    let (_, text, _) = manager
        .acquire("infer", false, || Ok(spec("infer", false)))
        .unwrap();
    assert!(
        manager.resident_satisfies("infer", false),
        "a text pin is served warm"
    );
    assert!(
        !manager.resident_satisfies("infer", true),
        "a vision pin still has a real load ahead of it — the text resident cannot serve it"
    );
    assert!(
        !manager.resident_satisfies("embed", false),
        "a different model is not resident"
    );
    drop(text);

    let (_, vision, _) = manager
        .acquire("infer", true, || Ok(spec("infer", true)))
        .unwrap();
    assert!(
        manager.resident_satisfies("infer", true),
        "the upgraded server serves vision"
    );
    assert!(
        manager.resident_satisfies("infer", false),
        "and still serves text — a vision server is a superset"
    );
    drop(vision);
}

#[test]
fn resident_satisfies_is_false_while_an_upgrade_is_in_flight() {
    // Mid-upgrade the name is still in `residents`, but the pin it will serve has to wait for
    // the respawn — so the honest answer is "not warm", the same one `try_fast` gives.
    let manager = manager(None, external);
    let (_, text, _) = manager
        .acquire("infer", false, || Ok(spec("infer", false)))
        .unwrap();
    let upgrading = manager.clone();
    let handle = thread::spawn(move || {
        upgrading
            .acquire("infer", true, || Ok(spec("infer", true)))
            .map(|(_, lease, _)| lease)
    });
    // Wait until the upgrade has claimed the name, then ask while it is parked on the drain.
    let deadline = Instant::now() + Duration::from_secs(1);
    while Instant::now() < deadline && !lock(&manager.state).upgrading.contains("infer") {
        thread::sleep(Duration::from_millis(2));
    }
    assert!(
        lock(&manager.state).upgrading.contains("infer"),
        "upgrade did not start"
    );
    assert!(
        !manager.resident_satisfies("infer", false),
        "a model mid-upgrade is not serving anyone warm, text pins included"
    );
    drop(text);
    drop(handle.join().unwrap().unwrap());
    assert!(manager.resident_satisfies("infer", false));
}

#[test]
fn vision_upgrade_wait_does_not_block_an_unrelated_cold_load() {
    let manager = manager(None, external);
    let (_, text, _) = manager
        .acquire("infer", false, || Ok(spec("infer", false)))
        .unwrap();
    let upgrading = manager.clone();
    let upgrade =
        thread::spawn(move || upgrading.acquire("infer", true, || Ok(spec("infer", true))));

    let deadline = Instant::now() + Duration::from_secs(1);
    while !lock(&manager.state).upgrading.contains("infer") {
        assert!(
            Instant::now() < deadline,
            "upgrade never entered its drain wait"
        );
        thread::yield_now();
    }
    let (_, unrelated, _) = manager
        .acquire("embed", false, || Ok(spec("embed", false)))
        .expect("an unrelated cold load must not wait behind a busy vision upgrade");
    drop(unrelated);
    drop(text);
    drop(upgrade.join().unwrap().unwrap().1);
}

#[test]
fn close_cancels_and_joins_an_active_load() {
    let entered = Arc::new((Mutex::new(false), Condvar::new()));
    let spawn_entered = entered.clone();
    let manager = Arc::new(ManagerInner {
        state: Mutex::new(ManagerState::default()),
        state_changed: Condvar::new(),
        load: Mutex::new(()),
        idle_timeout: None,
        upgrade_timeout: DEFAULT_UPGRADE_TIMEOUT,
        cancelled: AtomicBool::new(false),
        spawn: Arc::new(move |_spec, cancelled| {
            let (flag, changed) = &*spawn_entered;
            *lock(flag) = true;
            changed.notify_all();
            while !cancelled.load(Ordering::Acquire) {
                thread::yield_now();
            }
            Err("startup cancelled".to_string())
        }),
    });
    let loading = manager.clone();
    let handle =
        thread::spawn(move || loading.acquire("infer", false, || Ok(spec("infer", false))));
    let (flag, changed) = &*entered;
    let entered_guard = lock(flag);
    let _entered_guard = changed
        .wait_while(entered_guard, |entered| !*entered)
        .unwrap_or_else(|poison| poison.into_inner());

    manager.close();
    assert_eq!(lock(&manager.state).loading, 0);
    assert!(handle.join().unwrap().is_err());
}

#[test]
fn explicit_reap_uses_native_last_idle_timestamp() {
    let manager = manager(Some(Duration::from_millis(5)), external);
    let (_, lease, _) = manager
        .acquire("idle", false, || Ok(spec("idle", false)))
        .unwrap();
    manager.reap_idle();
    assert_eq!(manager.resident_names(), vec!["idle"]);
    drop(lease);
    thread::sleep(Duration::from_millis(10));
    manager.reap_idle();
    assert!(manager.resident_names().is_empty());
}

#[test]
fn image_budget_comes_from_the_model_unless_set_explicitly() {
    let budget = |model: &ResolvedModelSpec| {
        let args: Vec<String> = build_server_args(Path::new("/bin/llama-server"), model, 8123)
            .iter()
            .map(|arg| arg.to_string_lossy().into_owned())
            .collect();
        args.windows(2)
            .find(|pair| pair[0] == "--image-max-tokens")
            .map(|pair| pair[1].clone())
    };
    let mut model = spec("vision", true);
    assert_eq!(
        budget(&model),
        None,
        "an undeclared model keeps its built-in maximum"
    );
    model.contract.image_max_tokens = Some(2048);
    assert_eq!(budget(&model).as_deref(), Some("2048"));
    model.runtime.image_max_tokens = Some(1024);
    assert_eq!(
        budget(&model).as_deref(),
        Some("1024"),
        "an explicit value wins"
    );
}

#[test]
fn image_budget_is_passed_only_with_a_vision_projector() {
    let mut model = spec("vision", true);
    model.runtime.image_max_tokens = Some(2048);
    let args: Vec<String> = build_server_args(Path::new("/bin/llama-server"), &model, 8123)
        .iter()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
    assert!(args
        .windows(2)
        .any(|pair| pair == ["--image-max-tokens", "2048"]));
    model.contract.mmproj = None;
    let text_only: Vec<String> = build_server_args(Path::new("/bin/llama-server"), &model, 8123)
        .iter()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
    assert!(!text_only.iter().any(|arg| arg == "--image-max-tokens"));
}

#[test]
fn server_argv_is_spec_driven() {
    let mut model = spec("embed", true);
    model.runtime.flash_attn = "off".into();
    model.runtime.threads = Some(6);
    model.runtime.threads_batch = Some(10);
    model.contract.embedding = true;
    model.contract.pooling = Some("last".to_string());
    model.contract.embd_normalize = Some(-1);
    let args = build_server_args(Path::new("/bin/llama-server"), &model, 8123);
    let args: Vec<String> = args
        .iter()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
    assert_eq!(args[0], "/bin/llama-server");
    for pair in [
        ["--ctx-size", "32000"],
        ["--parallel", "8"],
        ["--batch-size", "4096"],
        ["--ubatch-size", "4096"],
        ["--threads", "6"],
        ["--threads-batch", "10"],
        ["--gpu-layers", "all"],
        ["--cache-ram", "0"],
    ] {
        assert!(args.windows(2).any(|window| window == pair));
    }
    assert!(args.iter().any(|arg| arg == "--cont-batching"));
    assert!(args.iter().any(|arg| arg == "--no-context-shift"));
    assert!(!args.iter().any(|arg| arg == "--kv-unified"));
    assert!(!args.iter().any(|arg| arg == "--no-kv-unified"));
    assert!(args.windows(2).any(|pair| pair == ["--flash-attn", "off"]));
    assert!(args.iter().any(|arg| arg == "--mlock"));
    assert!(args
        .windows(2)
        .any(|pair| pair == ["--mmproj", "/vision.gguf"]));
    assert!(args.windows(2).any(|pair| pair == ["--pooling", "last"]));
    assert!(args
        .windows(2)
        .any(|pair| pair == ["--embd-normalize", "-1"]));
    model.runtime.kv_unified = Some(false);
    model.runtime.cont_batching = false;
    model.runtime.context_shift = true;
    model.runtime.mlock = false;
    let split_args = build_server_args(Path::new("/bin/llama-server"), &model, 8123);
    assert!(split_args.iter().any(|arg| arg == "--no-kv-unified"));
    assert!(!split_args.iter().any(|arg| arg == "--kv-unified"));
    assert!(split_args.iter().any(|arg| arg == "--no-cont-batching"));
    assert!(split_args.iter().any(|arg| arg == "--context-shift"));
    assert!(!split_args.iter().any(|arg| arg == "--mlock"));

    model.runtime.kv_unified = Some(true);
    let unified_args = build_server_args(Path::new("/bin/llama-server"), &model, 8123);
    assert!(unified_args.iter().any(|arg| arg == "--kv-unified"));
    assert!(!unified_args.iter().any(|arg| arg == "--no-kv-unified"));
}

#[test]
fn projector_server_pins_canonical_media_marker() {
    let mut command = Command::new("python");
    configure_server_environment(&mut command, &spec("embed", true));
    let marker = command
        .get_envs()
        .find(|(key, _)| *key == "LLAMA_MEDIA_MARKER")
        .and_then(|(_, value)| value);
    assert_eq!(
        marker,
        Some(std::ffi::OsStr::new(
            crate::ai::transport::QWEN3_VL_MEDIA_MARKER
        ))
    );

    let mut text_command = Command::new("python");
    configure_server_environment(&mut text_command, &spec("embed", false));
    assert!(text_command.get_envs().next().is_none());
}

#[test]
fn llama_gpu_opt_out_forces_cpu_for_model_and_vision_projector() {
    let mut model = spec("vision", true);
    model.llama_gpu_enabled = false;
    let args = build_server_args(Path::new("/bin/llama-server"), &model, 8123);
    let args: Vec<String> = args
        .iter()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect();
    assert!(args.windows(2).any(|pair| pair == ["--gpu-layers", "0"]));
    assert!(args.contains(&"--no-mmproj-offload".to_string()));
}

#[cfg(unix)]
#[test]
fn native_process_controller_starts_health_checks_and_reaps_the_group() {
    use std::fs;
    use std::os::fd::AsRawFd;
    use std::os::unix::fs::PermissionsExt;

    let directory = ScratchDir::new("chowder-model-manager");
    let wrapper = directory.path().join("python-wrapper");
    let server = directory.path().join("fake-llama-server");
    fs::write(&wrapper, "#!/bin/sh\nshift 3\nexec \"$@\"\n").unwrap();
    fs::write(
        &server,
        format!(
            r#"#!/usr/bin/env python3
import http.server
import signal
import sys

# Test fixtures must eventually terminate even if the test runner and supervisor are killed.
signal.alarm({FIXTURE_MAX_LIFETIME_SECS})

port = int(sys.argv[sys.argv.index("--port") + 1])

class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == "/health" else 404)
        self.end_headers()

    def log_message(self, *_args):
        pass

http.server.HTTPServer(("127.0.0.1", port), Handler).serve_forever()
"#
        ),
    )
    .unwrap();
    for path in [&wrapper, &server] {
        let mut permissions = fs::metadata(path).unwrap().permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(path, permissions).unwrap();
    }

    let mut model = spec("process", false);
    model.python_executable = wrapper;
    let mut process = ServerProcess::spawn_unix(&model, &server, &AtomicBool::new(false)).unwrap();
    let pgid = process.child.as_ref().unwrap().id() as i32;
    let write_fd = process.death_write.as_ref().unwrap().as_raw_fd();
    // SAFETY: the manager owns this live descriptor; fcntl only reads its flags.
    assert_ne!(
        unsafe { libc::fcntl(write_fd, libc::F_GETFD) } & libc::FD_CLOEXEC,
        0
    );
    assert!(process.url.starts_with("http://127.0.0.1:"));
    process.shutdown(Duration::from_secs(1));
    assert!(process.child.is_none());
    // SAFETY: signal 0 probes the process group without delivering a signal.
    assert_ne!(unsafe { libc::kill(-pgid, 0) }, 0);
}

#[cfg(unix)]
#[test]
fn startup_failure_preserves_diagnostic_and_reaps_the_group() {
    use std::fs;
    use std::os::unix::fs::PermissionsExt;

    let directory = ScratchDir::new("chowder-startup-failure");
    let wrapper = directory.path().join("python-wrapper");
    let server = directory.path().join("fake-llama-server");
    let pid_file = directory.path().join("server-pid");
    fs::write(&wrapper, "#!/bin/sh\nshift 3\nexec \"$@\"\n").unwrap();
    fs::write(
        &server,
        format!(
            "#!/bin/sh\necho \"$$\" > \"{}\"\necho startup-failure-sentinel >&2\nexit 23\n",
            pid_file.display()
        ),
    )
    .unwrap();
    for path in [&wrapper, &server] {
        let mut permissions = fs::metadata(path).unwrap().permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(path, permissions).unwrap();
    }

    let mut model = spec("startup-failure", false);
    model.python_executable = wrapper;
    let error = ServerProcess::spawn_unix(&model, &server, &AtomicBool::new(false))
        .expect_err("the fixture exits before becoming healthy");

    assert!(
        error.contains("llama-server exited during startup"),
        "unexpected startup diagnostic: {error}"
    );
    assert!(
        error.contains("startup-failure-sentinel"),
        "stderr tail was lost: {error}"
    );
    let pgid: i32 = fs::read_to_string(pid_file)
        .unwrap()
        .trim()
        .parse()
        .unwrap();
    assert!(
        !process_group_exists(pgid),
        "startup failure left its process group alive"
    );
}

#[cfg(unix)]
#[test]
fn shutdown_observes_a_childs_sigterm_grace() {
    use std::os::unix::process::CommandExt;

    let directory = ScratchDir::new("chowder-grace");
    let ready = directory.path().join("ready");
    let graceful_exit = directory.path().join("graceful-exit");
    let script = format!(
        "trap 'sleep 0.15; : > \"$1\"; exit 0' TERM; : > \"$2\"; i=0; while [ \"$i\" -lt {FIXTURE_MAX_LIFETIME_SECS} ]; do sleep 1; i=$((i + 1)); done"
    );
    let mut command = Command::new("/bin/sh");
    command
        .arg("-c")
        .arg(&script)
        .arg("chowder-grace-test")
        .arg(&graceful_exit)
        .arg(&ready)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .process_group(0);
    let child = command.spawn().unwrap();
    let pgid = child.id() as i32;
    let mut process = ServerProcess {
        url: String::new(),
        child: Some(child),
        death_write: None,
        stderr_tail: Arc::new(Mutex::new(VecDeque::new())),
        stderr_thread: None,
    };
    let ready_deadline = Instant::now() + Duration::from_secs(2);
    while !ready.exists() {
        assert!(
            Instant::now() < ready_deadline,
            "child did not install its SIGTERM handler"
        );
        thread::sleep(Duration::from_millis(10));
    }

    process.shutdown(Duration::from_secs(2));
    assert!(process.child.is_none());
    assert!(!process_group_exists(pgid));
    assert!(
        graceful_exit.exists(),
        "shutdown escalated before the child's SIGTERM cleanup completed"
    );
}

#[cfg(unix)]
#[test]
fn shutdown_reaps_the_group_after_the_supervisor_exits_first() {
    use std::os::unix::process::CommandExt;

    let directory = ScratchDir::new("chowder-orphan-ready");
    let ready = directory.path().join("ready");
    let script = format!(
        "/bin/sh -c 'trap \"\" TERM; : > \"{}\"; i=0; while [ \"$i\" -lt {} ]; do sleep 1; i=$((i + 1)); done' & child=$!; trap 'kill -TERM \"$child\"; exit 0' TERM; i=0; while [ \"$i\" -lt {} ]; do sleep 1; i=$((i + 1)); done",
        ready.display(),
        FIXTURE_MAX_LIFETIME_SECS,
        FIXTURE_MAX_LIFETIME_SECS
    );
    let mut command = Command::new("/bin/sh");
    command
        .arg("-c")
        .arg(script)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .process_group(0);
    let child = command.spawn().unwrap();
    let pgid = child.id() as i32;
    let mut process = ServerProcess {
        url: String::new(),
        child: Some(child),
        death_write: None,
        stderr_tail: Arc::new(Mutex::new(VecDeque::new())),
        stderr_thread: None,
    };
    let ready_deadline = Instant::now() + Duration::from_secs(2);
    while !ready.exists() {
        assert!(Instant::now() < ready_deadline, "child never became ready");
        thread::sleep(Duration::from_millis(10));
    }

    // Match the supervisor's real signal behavior: it exits promptly after forwarding
    // SIGTERM while a wedged llama-server remains in the process group.
    // SAFETY: `pgid` is also the live supervisor pid at this point.
    assert_eq!(unsafe { libc::kill(pgid, libc::SIGTERM) }, 0);
    let exit_deadline = Instant::now() + Duration::from_secs(2);
    while process
        .child
        .as_mut()
        .unwrap()
        .try_wait()
        .unwrap()
        .is_none()
    {
        assert!(
            Instant::now() < exit_deadline,
            "supervisor did not exit after SIGTERM"
        );
        thread::sleep(Duration::from_millis(10));
    }
    assert!(
        process_group_exists(pgid),
        "wedged child was not left behind"
    );

    process.shutdown(Duration::from_millis(100));
    assert!(process.child.is_none());
    assert!(!process_group_exists(pgid));
}
