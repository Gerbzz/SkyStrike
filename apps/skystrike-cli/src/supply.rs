use super::{Win32SecurityOps, decode_hex_32, read_verified_release_bytes};
use clap::Subcommand;
use serde_json::{Value, json};
use skystrike_core::{
    ledger::json_codec::{sha256_hex, to_canonical_json_string},
    signing::{Ed25519SigningKey, KeyStatus, ReleaseSignature, TrustAnchor},
};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Read, Write},
    path::{Path, PathBuf},
};
use zeroize::Zeroizing;

#[derive(Debug, Subcommand)]
pub enum Command {
    /// Build or verify a signed canonical catalog. Supply the release key only on stdin.
    Manifest {
        #[command(subcommand)]
        command: Manifest,
    },
    /// Inspect SPDX expressions against a locked Cargo metadata export.
    AuditLicenses {
        #[arg(long)]
        metadata: PathBuf,
        #[arg(long, default_value = "Cargo.lock")]
        lock: PathBuf,
    },
    /// Write SPDX 2.3 JSON and a separate dependency coverage report.
    Sbom {
        #[arg(long)]
        metadata: PathBuf,
        #[arg(long, default_value = "Cargo.lock")]
        lock: PathBuf,
        #[arg(long)]
        output: PathBuf,
    },
}
#[derive(Debug, Subcommand)]
pub enum Manifest {
    /// Sign a set of explicitly named artifacts with a hex Ed25519 seed on stdin.
    Create {
        #[arg(long)]
        output: PathBuf,
        #[arg(long, required = true)]
        key_stdin: bool,
        #[arg(required = true)]
        files: Vec<PathBuf>,
    },
    /// Check both the signature and every byte of the listed artifacts.
    Verify {
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        dir: PathBuf,
        #[arg(long)]
        pubkey_hex: Option<String>,
    },
}
fn write_new(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    Win32SecurityOps::reject_reparse_point(parent).map_err(|e| e.to_string())?;
    let mut f = File::create_new(path).map_err(|e| e.to_string())?;
    f.write_all(bytes)
        .and_then(|_| f.sync_all())
        .map_err(|e| e.to_string())
}
fn signature_path(path: &Path) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(".sig");
    name.into()
}
fn catalog(files: &[PathBuf]) -> Result<Vec<u8>, String> {
    let mut entries = BTreeMap::new();
    for f in files {
        let name = f
            .file_name()
            .and_then(|v| v.to_str())
            .ok_or("Invalid artifact name")?;
        if name.contains(['/', '\\', ':'])
            || super::is_forbidden_release_artifact(name)
            || entries.keys().any(|s: &&str| s.eq_ignore_ascii_case(name))
        {
            return Err("Unsafe or duplicate artifact name".into());
        }
        let bytes = read_verified_release_bytes(f)?;
        entries.insert(
            name,
            json!({"sha256":sha256_hex(&bytes),"bytes":bytes.len()}),
        );
    }
    if entries.is_empty() {
        return Err("Empty catalog".into());
    }
    to_canonical_json_string(&json!({"format":1,"artifacts":entries}))
        .map(String::into_bytes)
        .map_err(|e| e.to_string())
}
fn manifest(c: Manifest) -> Result<Value, String> {
    match c {
        Manifest::Create {
            files,
            output,
            key_stdin: true,
        } => {
            let bytes = catalog(&files)?;
            let mut input = Zeroizing::new(String::new());
            std::io::stdin()
                .take(128)
                .read_to_string(&mut input)
                .map_err(|_| "Missing signing seed")?;
            let key = Ed25519SigningKey::from_seed(
                decode_hex_32(input.trim()).map_err(|_| "Invalid seed")?,
            );
            let sig = key.sign_update(&bytes);
            TrustAnchor::new(&[key.as_pinned(KeyStatus::Active, "local")])
                .map_err(|e| e.to_string())?
                .verify_update(&bytes, &sig)
                .map_err(|e| e.to_string())?;
            let detached = signature_path(&output);
            if detached.exists() {
                return Err("Signature already exists".into());
            }
            write_new(&output, &bytes)?;
            write_new(&detached, sig.to_wire_string().as_bytes())?;
            Ok(json!({"artifacts":files.len(),"signed":true}))
        }
        Manifest::Create { .. } => Err("--key-stdin required".into()),
        Manifest::Verify {
            manifest,
            dir,
            pubkey_hex,
        } => {
            let bytes = read_verified_release_bytes(&manifest)?;
            let sig = read_verified_release_bytes(&signature_path(&manifest))?;
            let parsed = ReleaseSignature::parse_wire_str(
                std::str::from_utf8(&sig).map_err(|_| "Invalid signature encoding")?,
            )
            .map_err(|e| e.to_string())?;
            if let Some(pk) = pubkey_hex {
                let key = decode_hex_32(&pk)?;
                TrustAnchor::new(&[super::PinnedKey {
                    key_id: super::compute_key_id(&key),
                    public_key: key,
                    status: KeyStatus::Active,
                    label: "explicit",
                }])
                .map_err(|e| e.to_string())?
                .verify_update(&bytes, &parsed)
                .map_err(|e| e.to_string())?;
            } else {
                TrustAnchor::builtin_release()
                    .verify_update(&bytes, &parsed)
                    .map_err(|e| e.to_string())?;
            }
            let doc: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
            let mut paths = Vec::new();
            for name in doc["artifacts"]
                .as_object()
                .ok_or("Missing artifacts")?
                .keys()
            {
                if name.contains(['/', '\\', ':']) || matches!(name.as_str(), "." | ".." | "") {
                    return Err("Unsafe artifact name".into());
                }
                paths.push(dir.join(name));
            }
            if catalog(&paths)? != bytes {
                return Err("Artifact mismatch or noncanonical manifest".into());
            }
            Ok(json!({"artifacts":paths.len(),"verified":true}))
        }
    }
}
// SPDX expression grammar. Unknown identifiers stay visible for human review.
fn spdx(expr: &str) -> bool {
    fn id(t: &str) -> bool {
        !t.is_empty()
            && !matches!(t, "AND" | "OR" | "WITH")
            && t.bytes()
                .all(|c| c.is_ascii_alphanumeric() || b".-+:".contains(&c))
    }
    fn expression(tokens: &mut std::collections::VecDeque<&str>, depth: usize) -> bool {
        if depth > 24 {
            return false;
        }
        loop {
            match tokens.pop_front() {
                Some("(") => {
                    if !expression(tokens, depth + 1) || tokens.pop_front() != Some(")") {
                        return false;
                    }
                }
                Some(token) if id(token) => {
                    if tokens.front() == Some(&"WITH") {
                        tokens.pop_front();
                        if !tokens.pop_front().is_some_and(id) {
                            return false;
                        }
                    }
                }
                _ => return false,
            }
            if !matches!(tokens.front(), Some(&"AND" | &"OR")) {
                return true;
            }
            tokens.pop_front();
        }
    }
    let expanded = expr.replace('(', " ( ").replace(')', " ) ");
    let mut tokens = expanded.split_whitespace().collect();
    expression(&mut tokens, 0) && tokens.is_empty()
}

pub fn run(c: Command) -> Result<Value, String> {
    let (path, lock, out) = match c {
        Command::Manifest { command } => return manifest(command),
        Command::AuditLicenses { metadata, lock } => (metadata, lock, None),
        Command::Sbom {
            metadata,
            lock,
            output,
        } => (metadata, lock, Some(output)),
    };
    let meta: Value = serde_json::from_slice(&std::fs::read(path).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let lock_bytes = std::fs::read(lock).map_err(|e| e.to_string())?;
    let text = std::str::from_utf8(&lock_bytes).map_err(|_| "Invalid lockfile")?;
    let parsed = text
        .parse::<toml_edit::DocumentMut>()
        .map_err(|e| e.to_string())?;
    let locked = parsed
        .get("package")
        .and_then(|v| v.as_array_of_tables())
        .ok_or("Missing Cargo.lock packages")?;
    let mut packages = Vec::new();
    let mut relationships = Vec::new();
    let mut review = Vec::new();
    let mut licenses = BTreeMap::new();
    let mut ids = BTreeMap::new();
    for p in meta["packages"]
        .as_array()
        .ok_or("Use cargo metadata --locked --format-version 1")?
    {
        let name = p["name"].as_str().ok_or("Missing name")?;
        let version = p["version"].as_str().ok_or("Missing version")?;
        let entry = locked
            .iter()
            .find(|row| {
                row["name"].as_str() == Some(name)
                    && row["version"].as_str() == Some(version)
                    && row.get("source").and_then(|v| v.as_str()) == p["source"].as_str()
            })
            .ok_or_else(|| format!("{name} {version} missing from lockfile"))?;
        let license = p["license"].as_str().unwrap_or("").replace('/', " OR ");
        let declared = if spdx(&license) {
            license.as_str()
        } else {
            review.push(format!("{name} {version}"));
            "NOASSERTION"
        };
        *licenses.entry(declared.to_owned()).or_insert(0usize) += 1;
        let id = format!("SPDXRef-Package-{}", packages.len());
        ids.insert(p["id"].as_str().ok_or("Missing package ID")?, id.clone());
        let mut value = json!({"SPDXID":id,"name":name,"versionInfo":version,"downloadLocation":"NOASSERTION","filesAnalyzed":false,"copyrightText":"NOASSERTION","licenseDeclared":declared,"licenseConcluded":"NOASSERTION"});
        if let Some(hash) = entry.get("checksum").and_then(|v| v.as_str()) {
            value["checksums"] = json!([{"algorithm":"SHA256","checksumValue":hash}]);
        }
        packages.push(value);
    }
    for member in meta["workspace_members"]
        .as_array()
        .ok_or("Missing workspace members")?
    {
        let package = ids
            .get(member.as_str().ok_or("Invalid member")?)
            .ok_or("Unresolved member")?;
        relationships.push(json!({"spdxElementId":"SPDXRef-DOCUMENT","relationshipType":"DESCRIBES","relatedSpdxElement":package}));
    }
    for node in meta["resolve"]["nodes"]
        .as_array()
        .ok_or("Full dependency graph required")?
    {
        let package = ids
            .get(node["id"].as_str().ok_or("Invalid node")?)
            .ok_or("Unresolved node")?;
        for d in node["dependencies"].as_array().ok_or("Missing edges")? {
            let dep = ids
                .get(d.as_str().ok_or("Invalid dependency")?)
                .ok_or("Unknown dependency")?;
            relationships.push(json!({"spdxElementId":package,"relationshipType":"DEPENDS_ON","relatedSpdxElement":dep}));
        }
    }
    let coverage = json!({"packages":packages.len(),"locked":locked.len(),"review":review,"license_expressions":licenses,"lock_sha256":sha256_hex(&lock_bytes)});
    if let Some(output) = out {
        let now = time::OffsetDateTime::now_utc()
            .replace_nanosecond(0)
            .map_err(|e| e.to_string())?
            .format(&time::format_description::well_known::Rfc3339)
            .map_err(|e| e.to_string())?;
        let doc = json!({"spdxVersion":"SPDX-2.3","dataLicense":"CC0-1.0","SPDXID":"SPDXRef-DOCUMENT","name":"SkyStrike","documentNamespace":format!("https://skystrike.local/spdx/{}",sha256_hex(&lock_bytes)),"creationInfo":{"creators":["Tool: skystrike-cli"],"created":now},"packages":packages,"relationships":relationships});
        write_new(&output, doc.to_string().as_bytes())?;
        write_new(
            &output.with_extension("coverage.json"),
            coverage.to_string().as_bytes(),
        )?;
        crate::terminal_feedback::inventory_link(&output);
    }
    Ok(coverage)
}

#[test]
fn license_expressions_and_malformed_nesting() {
    assert!(spdx(
        "(Apache-2.0 WITH LLVM-exception OR MIT) AND BSD-3-Clause"
    ));
    for bad in [
        "",
        "MIT OR",
        "(GPL-3.0",
        "MIT MIT",
        "MIT WITH AND",
        "(MIT) )",
    ] {
        assert!(!spdx(bad));
    }
}
