//! Dependency-free Windows icon resource support. This is build-time branding only.
use std::{env, fs, path::PathBuf, process::Command};

fn sdk_rc() -> Option<PathBuf> {
    let host = match env::var("PROCESSOR_ARCHITECTURE").as_deref() {
        Ok("ARM64") => "arm64",
        Ok("x86") => "x86",
        _ => "x64",
    };
    if let (Some(root), Some(version)) = (
        env::var_os("WindowsSdkDir"),
        env::var_os("WindowsSDKVersion"),
    ) {
        let rc = PathBuf::from(root)
            .join("bin")
            .join(version)
            .join(host)
            .join("rc.exe");
        if rc.is_file() {
            return Some(rc);
        }
    }
    let root = PathBuf::from(env::var_os("ProgramFiles(x86)")?).join("Windows Kits/10/bin");
    let mut versions: Vec<_> = fs::read_dir(root)
        .ok()?
        .flatten()
        .filter(|e| e.file_name().to_string_lossy().starts_with("10."))
        .map(|e| e.path())
        .collect();
    versions.sort();
    versions
        .into_iter()
        .rev()
        .map(|v| v.join(host).join("rc.exe"))
        .find(|p| p.is_file())
}

fn version_quad() -> (u16, u16, u16, u16, String) {
    let raw = env::var("CARGO_PKG_VERSION").unwrap_or_else(|_| "0.0.0".into());
    let clean = raw.split('-').next().unwrap_or("0.0.0");
    let mut parts = clean.split('.').map(|p| p.parse::<u16>().unwrap_or(0));
    let major = parts.next().unwrap_or(0);
    let minor = parts.next().unwrap_or(0);
    let patch = parts.next().unwrap_or(0);
    (major, minor, patch, 0, raw)
}

fn rc_escape(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\"\"")
}

fn version_info_rc(description: &str, internal_name: &str, original_filename: &str) -> String {
    let (maj, min, pat, bld, ver_str) = version_quad();
    let desc = rc_escape(description);
    let internal = rc_escape(internal_name);
    let orig = rc_escape(original_filename);
    let ver = rc_escape(&ver_str);
    format!(
        r#"1 VERSIONINFO
FILEVERSION {maj},{min},{pat},{bld}
PRODUCTVERSION {maj},{min},{pat},{bld}
FILEFLAGSMASK 0x3fL
FILEFLAGS 0x0L
FILEOS 0x40004L
FILETYPE 0x1L
FILESUBTYPE 0x0L
BEGIN
    BLOCK "StringFileInfo"
    BEGIN
        BLOCK "040904B0"
        BEGIN
            VALUE "CompanyName", "PWDS\0"
            VALUE "FileDescription", "{desc}\0"
            VALUE "FileVersion", "{ver}\0"
            VALUE "InternalName", "{internal}\0"
            VALUE "LegalCopyright", "Copyright (c) PWDS. Licensed under MIT.\0"
            VALUE "OriginalFilename", "{orig}\0"
            VALUE "ProductName", "SkyStrike\0"
            VALUE "ProductVersion", "{ver}\0"
        END
    END
    BLOCK "VarFileInfo"
    BEGIN
        VALUE "Translation", 0x0409, 1200
    END
END
"#
    )
}

fn compile_and_link_rc(binary: &str, rc_name: &str, rc_body: &str, require_on_env: bool) {
    let output = PathBuf::from(env::var_os("OUT_DIR").expect("build output directory"));
    let source = output.join(format!("{rc_name}.rc"));
    fs::write(&source, rc_body).expect("write Windows resource source");
    let gnu = env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("gnu");
    let compiled = output.join(if gnu {
        format!("{rc_name}.o")
    } else {
        format!("{rc_name}.res")
    });
    let compiler = env::var_os("RC").map(PathBuf::from).or_else(|| {
        if gnu {
            Some(PathBuf::from("windres"))
        } else {
            sdk_rc()
        }
    });
    let outcome = compiler
        .ok_or_else(|| "Windows SDK resource compiler not found".to_string())
        .and_then(|compiler| {
            let mut command = Command::new(compiler);
            if gnu {
                command
                    .arg("-i")
                    .arg(&source)
                    .arg("-O")
                    .arg("coff")
                    .arg("-o")
                    .arg(&compiled);
            } else {
                command
                    .arg("/nologo")
                    .arg("/fo")
                    .arg(&compiled)
                    .arg(&source);
            }
            command
                .output()
                .map_err(|e| e.to_string())
                .and_then(|result| {
                    if result.status.success() && compiled.is_file() {
                        Ok(())
                    } else {
                        Err(format!(
                            "resource compiler failed: {}",
                            String::from_utf8_lossy(&result.stderr)
                        ))
                    }
                })
        });
    match outcome {
        Ok(()) => println!("cargo:rustc-link-arg-bin={binary}={}", compiled.display()),
        Err(error) => {
            if require_on_env && env::var_os("STRIKE_REQUIRE_ICON").is_some() {
                panic!("Windows resource compilation failed: {error}");
            }
            println!(
                "cargo:warning=Windows resource was not embedded: {error}; set RC to the resource compiler path, or STRIKE_REQUIRE_ICON=1 to require it"
            );
        }
    }
}

#[allow(dead_code)]
pub fn embed(icon_relative: &str, binary: &str) {
    println!("cargo:rerun-if-changed={icon_relative}");
    println!("cargo:rerun-if-changed=build_support/windows_icon.rs");
    for name in [
        "RC",
        "WindowsSdkDir",
        "WindowsSDKVersion",
        "STRIKE_REQUIRE_ICON",
    ] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let icon = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").expect("manifest directory"))
        .join(icon_relative);
    assert!(icon.is_file(), "missing app icon: {}", icon.display());
    let quoted = icon
        .to_string_lossy()
        .replace('\\', "/")
        .replace('"', "\\\"");
    let rc_body = format!(
        "1 ICON \"{quoted}\"\n\n{}",
        version_info_rc(
            "SkyStrike Desktop & Voice AI Companion",
            binary,
            &format!("{binary}.exe"),
        )
    );
    compile_and_link_rc(binary, "strike-icon", &rc_body, true);
}

#[allow(dead_code)]
pub fn embed_version_only(binary: &str, description: &str, original_filename: &str) {
    println!("cargo:rerun-if-changed=build_support/windows_icon.rs");
    for name in [
        "RC",
        "WindowsSdkDir",
        "WindowsSDKVersion",
        "STRIKE_REQUIRE_ICON",
    ] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let rc_body = version_info_rc(description, binary, original_filename);
    compile_and_link_rc(binary, "strike-version", &rc_body, true);
}
