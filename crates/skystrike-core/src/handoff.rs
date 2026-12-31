//! Bounded data-only handoff. Paths are relative to fixed roots, never to cwd.
//! Only exact bytes reviewed by the user may become a new visible document.
use crate::{
    connect::ensure_safe_regular_file, file_ops::SafePath, ledger::json_codec::sha256_hex,
};
use std::{
    fs::{self, File},
    io::{Read, Write},
    path::{Path, PathBuf},
};
type Result<T> = std::result::Result<T, &'static str>;
const BAD: &str = "Expected a new data file in an existing Documents subfolder and a complete ordinary file under Downloads.";
const LIMIT: u64 = 4 * 1024 * 1024;
fn path(root: &Path, name: &str, present: bool) -> Result<PathBuf> {
    if !root.is_absolute()
        || name.len() > 128
        || !name.split('/').all(|s| {
            !s.starts_with('.')
                && s.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b" _-.()".contains(&b))
        })
    {
        return Err(BAD);
    }
    let p = SafePath::parse(name)
        .and_then(|s| s.resolve_under(root))
        .map_err(|_| BAD)?;
    if !p.parent().is_some_and(Path::is_dir)
        || ensure_safe_regular_file(&p).map_err(|_| BAD)?.is_some() != present
    {
        return Err(BAD);
    }
    Ok(p)
}
fn read(p: &Path) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    File::open(p)
        .and_then(|f| f.take(LIMIT + 1).read_to_end(&mut data))
        .map_err(|_| BAD)?;
    if data.is_empty() || data.len() as u64 > LIMIT {
        return Err(BAD);
    }
    Ok(data)
}
pub fn artifact_folder(sha: &str) -> Result<String> {
    if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("Missing expected SHA-256");
    }
    Ok(format!("SkyStrike-{}", sha[..16].to_ascii_lowercase()))
}
#[derive(Clone, Debug)]
pub struct Delivery {
    from: String,
    to: String,
    pub digest: String,
    pub size: usize,
}
impl Delivery {
    pub fn inspect(downloads: &Path, documents: &Path, from: &str, to: &str) -> Result<Self> {
        let src = path(downloads, from, true)?;
        let dest = path(documents, to, false)?;
        if !to.contains('/') {
            return Err(BAD);
        }
        let data = read(&src)?;
        let digest = sha256_hex(&data);
        let ext = dest
            .extension()
            .and_then(|x| x.to_str())
            .ok_or(BAD)?
            .to_ascii_lowercase();
        if from.contains('/') {
            if from != format!("{}/download.bin", artifact_folder(&digest)?) {
                return Err(BAD);
            }
        } else if src.extension() != dest.extension() {
            return Err(BAD);
        }
        // No programs, scripts, archives, shortcuts or executable configuration.
        match ext.as_str() {
            "txt" | "md" => {
                if std::str::from_utf8(&data).map_err(|_| BAD)?.contains('\0') {
                    return Err(BAD);
                }
            }
            "png" if data.starts_with(b"\x89PNG\r\n\x1a\n") => {}
            "jpg" | "jpeg"
                if data.starts_with(&[0xff, 0xd8, 0xff]) && data.ends_with(&[0xff, 0xd9]) => {}
            "json" | "build" => {
                use crate::ledger::json_codec::{JsonValue, parse_json_str};
                let value = parse_json_str(std::str::from_utf8(&data).map_err(|_| BAD)?)
                    .map_err(|_| BAD)?;
                if !matches!(value, JsonValue::Array(_) | JsonValue::Object(_)) {
                    return Err(BAD);
                }
            }
            _ => return Err(BAD),
        }
        Ok(Self {
            from: from.into(),
            to: to.into(),
            digest,
            size: data.len(),
        })
    }
    pub fn matches(&self, from: &str, to: &str) -> bool {
        self.from == from && self.to == to
    }
    pub fn publish(
        &self,
        downloads: &Path,
        documents: &Path,
        authorized: impl Fn() -> bool,
    ) -> Result<()> {
        if !authorized() {
            return Err("Cancelled");
        }
        let src = path(downloads, &self.from, true)?;
        let dest = path(documents, &self.to, false)?;
        let bytes = read(&src)?;
        if sha256_hex(&bytes) != self.digest {
            return Err("Source changed since review. Nothing copied.");
        }
        publish_new(documents, &self.to, &dest, &self.digest, &bytes, authorized)
    }
}
fn publish_new(
    documents: &Path,
    to: &str,
    dest: &Path,
    digest: &str,
    bytes: &[u8],
    authorized: impl Fn() -> bool,
) -> Result<()> {
    let stage = dest.with_file_name(format!(
        ".sky-{}-{}.partial",
        &digest[..16],
        std::process::id()
    ));
    let mut f = File::create_new(&stage).map_err(|_| BAD)?;
    let result = (|| {
        f.write_all(bytes)
            .and_then(|_| f.sync_all())
            .map_err(|_| BAD)?;
        drop(f);
        if ensure_safe_regular_file(&stage).map_err(|_| BAD)?.is_none()
            || sha256_hex(&read(&stage)?) != digest
            || path(documents, to, false)? != dest
            || !authorized()
        {
            return Err(BAD);
        }
        // Atomically publish without overwriting even a racing creator.
        fs::hard_link(&stage, dest).map_err(|_| BAD)
    })();
    let cleanup = fs::remove_file(stage);
    result?;
    if cleanup.is_err() || path(documents, to, true)? != dest || sha256_hex(&read(dest)?) != digest
    {
        return Err("Copy may exist. Inspect the destination before retrying.");
    }
    Ok(())
}

// A deterministic, capped surface of revolution. The model supplies only
// height/radius pairs in mm, never OBJ syntax, code, or a filename.
#[derive(Clone, Debug)]
pub struct RevolvedMesh {
    bytes: Vec<u8>,
    name: String,
    height: f64,
    radius: f64,
}
impl RevolvedMesh {
    pub fn from_mm(profile: &str) -> Result<Self> {
        use std::fmt::Write as _;
        const INVALID: &str =
            "Use 3 to 48 increasing height/radius pairs in mm starting at height 0.";
        const N: usize = 64;
        if profile.len() > 512
            || !profile
                .bytes()
                .all(|b| b.is_ascii_digit() || b == b' ' || b == b'.')
        {
            return Err(INVALID);
        }
        let v = profile
            .split_whitespace()
            .map(|s| s.parse::<f64>().map_err(|_| INVALID))
            .collect::<Result<Vec<_>>>()?;
        if !(6..=96).contains(&v.len()) || !v.len().is_multiple_of(2) || v[0] != 0.0 {
            return Err(INVALID);
        }
        let points: Vec<_> = v.as_chunks::<2>().0.iter().map(|p| (p[0], p[1])).collect();
        if points
            .iter()
            .any(|&(h, r)| !(0.0..=4000.).contains(&h) || !(0.1..=1000.).contains(&r))
            || points.windows(2).any(|w| w[1].0 - w[0].0 < 0.1)
        {
            return Err(INVALID);
        }
        let slopes: Vec<_> = points
            .windows(2)
            .map(|w| (w[1].1 - w[0].1) / (w[1].0 - w[0].0))
            .collect();
        // Shape-preserving cubic interpolation. Flatten at local extrema so
        // small details never invert or overshoot into neighboring rings.
        let tangent = |i: usize| {
            if i == 0 {
                return slopes[0];
            }
            if i == slopes.len() {
                return slopes[i - 1];
            }
            let (a, b) = (slopes[i - 1], slopes[i]);
            if a * b <= 0.0 {
                0.
            } else {
                2. * a * b / (a + b)
            }
        };
        let mut rings = vec![points[0]];
        for (i, w) in points.windows(2).enumerate() {
            let ((h, r), (top, end)) = (w[0], w[1]);
            let dh = top - h;
            for j in 1..=6 {
                let t = j as f64 / 6.;
                let u = 1. - t;
                let radius = r
                    + (end - r) * t * t * (3. - 2. * t)
                    + dh * t * u * (u * tangent(i) - t * tangent(i + 1));
                rings.push((h + t * dh, radius));
            }
        }
        let mut obj = String::from("o SkyStrike\n");
        for &(y, r) in &rings {
            for j in 0..N {
                let (s, c) = (std::f64::consts::TAU * j as f64 / N as f64).sin_cos();
                writeln!(
                    obj,
                    "v {:.9} {:.9} {:.9}",
                    r * c * 0.001,
                    y * 0.001,
                    r * s * 0.001
                )
                .unwrap();
            }
        }
        obj.push_str("s 1\n");
        for i in 0..rings.len() - 1 {
            for j in 0..N {
                let a = i * N + j + 1;
                let b = i * N + (j + 1) % N + 1;
                writeln!(obj, "f {a} {} {} {b}", a + N, b + N).unwrap();
            }
        }
        obj.push_str("s off\nf");
        for j in 1..=N {
            write!(obj, " {j}").unwrap()
        }
        obj.push_str("\nf");
        for j in (1..=N).rev() {
            write!(obj, " {}", (rings.len() - 1) * N + j).unwrap()
        }
        obj.push('\n');
        let bytes = obj.into_bytes();
        let name = format!("SkyStrike-{}.obj", &sha256_hex(&bytes)[..16]);
        Ok(Self {
            bytes,
            name,
            height: points.last().unwrap().0,
            radius: points.iter().map(|p| p.1).fold(0., f64::max),
        })
    }
    pub fn filename(&self) -> &str {
        &self.name
    }
    pub fn review(&self, downloads: &Path) -> Result<String> {
        path(downloads, &self.name, false)?;
        Ok(format!(
            "Create {} mm × Ø{} mm mesh in Downloads/{}",
            self.height,
            self.radius * 2.,
            self.name
        ))
    }
    pub fn publish(&self, downloads: &Path, authorized: impl Fn() -> bool) -> Result<()> {
        if !authorized() {
            return Err("Cancelled");
        }
        let dest = path(downloads, &self.name, false)?;
        publish_new(
            downloads,
            &self.name,
            &dest,
            &sha256_hex(&self.bytes),
            &self.bytes,
            authorized,
        )
    }
}

#[cfg(test)]
mod mesh_tests {
    use super::*;
    #[test]
    fn profile_is_data_only_and_cannot_overwrite_or_publish_after_revocation() {
        for p in [
            "",
            "0 3 1 2",
            "0 4 1 4 1 3",
            "0 4 2 4 1 3",
            "0 4 1 4 2 0",
            "0 4 1 NaN 2 3",
            "0 4 1 4 2 3\nmtllib other.mtl",
            "0 4 1 4 2 3 ../other",
            "0 4 1 4 5000 3",
        ] {
            assert!(RevolvedMesh::from_mm(p).is_err(), "{p}");
        }
        let mesh = RevolvedMesh::from_mm("0 30 1 31 42 10 190 20").unwrap();
        let root = std::env::temp_dir().join(format!(
            "sky-mesh-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        assert!(mesh.review(&root).unwrap().contains(mesh.filename()));
        let calls = std::cell::Cell::new(0);
        assert!(
            mesh.publish(&root, || {
                calls.set(calls.get() + 1);
                calls.get() == 1
            })
            .is_err()
        );
        assert_eq!(fs::read_dir(&root).unwrap().count(), 0);
        mesh.publish(&root, || true).unwrap();
        assert!(mesh.publish(&root, || true).is_err());
        let file = root.join(mesh.filename());
        assert_eq!(read(&file).unwrap(), mesh.bytes);
        fs::remove_file(file).unwrap();
        fs::remove_dir(root).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn documents_require_bound_content_new_destination_and_fresh_authority() {
        let root = std::env::temp_dir().join(format!(
            "data-review-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        fs::create_dir(&root).unwrap();
        fs::create_dir(root.join("target")).unwrap();
        let paths = ("item.json", "target/my file.json");
        let inspect = || Delivery::inspect(&root, &root, paths.0, paths.1);
        fs::write(root.join(paths.0), b"{}").unwrap();
        let d = inspect().unwrap();
        assert!(d.publish(&root, &root, || false).is_err());
        fs::write(root.join(paths.0), b"[]").unwrap();
        assert!(d.publish(&root, &root, || true).is_err());
        for to in [
            "../foo.json",
            "target/../x.json",
            "target/data.exe",
            "target/data.json:ads",
            "target/CON.json",
        ] {
            assert!(Delivery::inspect(&root, &root, paths.0, to).is_err());
        }
        let d = inspect().unwrap();
        d.publish(&root, &root, || true).unwrap();
        assert_eq!(fs::read(root.join(paths.1)).unwrap(), b"[]");
        assert!(inspect().is_err());
        assert!(d.publish(&root, &root, || true).is_err());
        fs::remove_dir_all(root).unwrap();
    }
}
