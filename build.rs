//! Generates the whisper.cpp FFI, builds the Apple-Silicon MNN C++ bridge and the Linux NVDEC
//! engine probe.
//!
//! `dynamic_library_name` is the point: bindgen emits a struct of function pointers plus a
//! `new(path)` that `dlopen`s, rather than `extern "C"` declarations that would force a link. So
//! the extension module has no `DT_NEEDED` on whisper or ggml, imports fine on a machine with
//! neither, and resolves the runtime the way `llama-server` is resolved — see
//! `vendor/whisper-cpp/PROVENANCE.txt`.
//!
//! Headers are vendored under `vendor/whisper-cpp/include` because bindgen needs them at build
//! time while the library they describe only arrives at runtime. That split is an ABI contract:
//! the two must come from one whisper.cpp revision, which `vendor/whisper-cpp/PROVENANCE.txt` pins and
//! a `whisper_version()` assertion enforces before the first call.

fn main() {
    package_reader_sources();
    // The upstream TurboJPEG wrapper selects this same pkg-config library.
    // Stamp its version into result identity, not an unrelated Pillow install.
    let jpeg = pkg_config::Config::new()
        .cargo_metadata(false)
        .probe("libturbojpeg")
        .expect("resolve the native reader's TurboJPEG library");
    println!("cargo:rustc-env=CHOWDER_JPEG_VERSION={}", jpeg.version);
    println!("cargo:rerun-if-changed=vendor/whisper-cpp/include");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        // Wheel repair replaces FFmpeg install names with longer wheel-relative
        // paths. Reserve space so added load commands cannot overlap __text.
        println!("cargo:rustc-cdylib-link-arg=-Wl,-headerpad_max_install_names");
    }
    if std::env::var_os("CARGO_FEATURE_AUDIO").is_some() {
        generate_whisper_bindings();
    }

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos")
        && std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("aarch64")
    {
        build_mnn_bridge();
    }
    build_nvdec_probe();
}

/// The NVDEC engine probe needs the pinned nv-codec-headers, which the reader
/// runtime installs on Linux. Without them no hardware decoder exists to size.
fn build_nvdec_probe() {
    println!("cargo:rustc-check-cfg=cfg(chowder_nvdec_probe)");
    let source = std::path::Path::new("src/media_nvdec_engines.c");
    println!("cargo:rerun-if-changed={}", source.display());
    let include = std::path::PathBuf::from(std::env::var_os("FFMPEG_DIR").unwrap()).join("include");
    let headers = include.join("ffnvcodec");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux")
        || !headers.join("dynlink_loader.h").is_file()
    {
        return;
    }
    // A missing path would rerun the script on every build; FFMPEG_DIR's own
    // rerun (declared above) covers a prefix that gains the headers.
    println!("cargo:rerun-if-changed={}", headers.display());
    cc::Build::new()
        .include(&include)
        .file(source)
        .warnings(true)
        // The loader header's functions ignore their logging context.
        .flag_if_supported("-Wno-unused-parameter")
        .compile("chowder_nvdec_probe");
    println!("cargo:rustc-link-lib=dl");
    println!("cargo:rustc-link-lib=pthread");
    println!("cargo:rustc-cfg=chowder_nvdec_probe");
}

/// Maturin includes this Cargo-owned directory as wheel data. Keep exact source
/// archives/notices with the binaries rather than depending on a mutable URL at
/// install time. This is build packaging only, never a runtime source registry.
fn package_reader_sources() {
    use std::path::{Path, PathBuf};

    fn copy_tree(source: &Path, target: &Path) -> std::io::Result<()> {
        std::fs::create_dir_all(target)?;
        for entry in std::fs::read_dir(source)? {
            let entry = entry?;
            let kind = entry.file_type()?;
            if kind.is_dir() {
                copy_tree(&entry.path(), &target.join(entry.file_name()))?;
            } else if kind.is_file() {
                std::fs::copy(entry.path(), target.join(entry.file_name()))?;
            } else {
                return Err(std::io::Error::other(
                    "reader source payload must contain only files",
                ));
            }
        }
        Ok(())
    }

    println!("cargo:rerun-if-env-changed=FFMPEG_DIR");
    let prefix = PathBuf::from(std::env::var_os("FFMPEG_DIR").expect(
        "prepare the pinned reader runtime with scripts/build_reader_runtime.py and set FFMPEG_DIR",
    ));
    let source = prefix.join("share/chowder-native-reader");
    let notices = Path::new("vendor/native-reader-notices");
    let recipe = Path::new("scripts/build_reader_runtime.py");
    for input in [source.as_path(), notices, recipe] {
        println!("cargo:rerun-if-changed={}", input.display());
    }
    let target = PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("reader-sources");
    // Remove only our generated Cargo payload, preventing an older source
    // archive from surviving a prefix/version change in the same build tree.
    match std::fs::remove_dir_all(&target) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => panic!("clear generated reader source payload: {error}"),
    }
    copy_tree(&source, &target).expect("copy pinned reader sources and licenses");
    copy_tree(notices, &target.join("notices")).expect("copy reader acknowledgments");
    std::fs::copy(recipe, target.join("build_reader_runtime.py"))
        .expect("copy reproducible reader build recipe");
}

fn generate_whisper_bindings() {
    let include = std::path::Path::new("vendor/whisper-cpp/include");
    let out = std::path::PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("whisper_ffi.rs");
    let bindings = bindgen::Builder::default()
        .header(include.join("whisper.h").to_str().unwrap())
        .clang_arg(format!("-I{}", include.display()))
        .dynamic_library_name("WhisperLib")
        // A bundle need not export every symbol the headers declare (ggml builds vary by
        // accelerator), and a missing one must be a per-symbol `Err` rather than a failed load.
        .dynamic_link_require_all(false)
        .allowlist_item("whisper_.*")
        .allowlist_item("ggml_backend_load")
        .allowlist_item("ggml_log_set")
        .allowlist_item("ggml_log_level.*")
        .generate()
        .expect("generate whisper.cpp bindings");
    bindings
        .write_to_file(&out)
        .expect("write whisper bindings");
}

fn build_mnn_bridge() {
    let include = std::path::Path::new("vendor/mnn-3.6.1/include");
    let source = std::path::Path::new("src/pdf/models/mnn_bridge.cpp");
    println!("cargo:rerun-if-changed={}", include.display());
    println!("cargo:rerun-if-changed={}", source.display());

    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .include(include)
        .file(source)
        .warnings(true)
        .compile("chowder_mnn_bridge");
}
