//! Explicit single-file download. Normal browsing still denies download actions.
//! Never trust an event's filePath or a site's suggested final filename.
use super::*;
use skystrike_core::{file_ops::TransferEntry, transfer::TransferBroker};
type Result<T> = std::result::Result<T, String>;
const BAD: &str = "Download rejected or incomplete";
fn public(a: std::net::Ipv4Addr) -> bool {
    !a.is_private()
        && !a.is_loopback()
        && !a.is_link_local()
        && !a.is_documentation()
        && !a.is_multicast()
        && !matches!(
            a.octets(),
            [0 | 224..=255, ..]
                | [100, 64..=127, ..]
                | [198, 18..=19, ..]
                | [192, 0, 0, ..]
                | [192, 88, 99, ..]
        )
}
pub async fn download_verified(url: &str, dest: &Path, sha: &str) -> Result<u64> {
    download_with_check(url, dest, sha, || true).await
}
pub async fn download_with_check(
    url: &str,
    dest: &Path,
    sha: &str,
    authorized: impl Fn() -> bool,
) -> Result<u64> {
    if !authorized() {
        return Err(BAD.into());
    }
    let url = browser_url(url).ok_or(BAD)?;
    let origin = url_origin(&url).ok_or(BAD)?;
    let host = &origin[8..];
    if sha.len() != 64
        || !sha.bytes().all(|c| c.is_ascii_hexdigit())
        || !host.contains('.')
        || !host
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-'))
        || host.parse::<std::net::IpAddr>().is_ok()
    {
        return Err(BAD.into());
    }
    let ip = tokio::net::lookup_host((host, 443))
        .await
        .map_err(|_| BAD)?
        .find_map(|addr| match addr.ip() {
            std::net::IpAddr::V4(a) if public(a) => Some(a),
            _ => None,
        })
        .ok_or(BAD)?;
    let browser = BrowserProcessLauncher::launch(BrowserLaunchConfig {
        extra_args: vec![
            format!("--host-resolver-rules=MAP {host} {ip}, MAP * ~NOTFOUND"),
            "--no-proxy-server".into(),
            "--disable-quic".into(),
        ],
        ..Default::default()
    })
    .await
    .map_err(|_| "Cannot start a fresh isolated browser")?;
    let v = browser.cdp_version();
    let c = WsCdpClient::connect(&v.web_socket_debugger_url)
        .await
        .map_err(|_| BAD)?;
    let folder = browser.user_data_dir().join("verified-transfer");
    fs::create_dir(&folder).map_err(|_| BAD)?;
    let mut events = c.downloads.subscribe();
    let res = tokio::time::timeout(Duration::from_secs(60), async {
        c.send_command(
            "Browser.setDownloadBehavior",
            json!({"behavior":"allowAndName","downloadPath":folder,"eventsEnabled":true}),
        )
        .await
        .map_err(|_| BAD)?;
        let tab = c
            .send_command("Target.createTarget", json!({"url":"about:blank"}))
            .await
            .map_err(|_| BAD)?;
        let page = WsTabCdpFactory::new(v.port)
            .open_tab_cdp(tab["targetId"].as_str().ok_or(BAD)?)
            .await
            .map_err(|_| BAD)?;
        page.send_command(
            "Emulation.setScriptExecutionDisabled",
            json!({"value":true}),
        )
        .await
        .map_err(|_| BAD)?;
        page.send_command("Page.navigate", json!({"url":url}))
            .await
            .map_err(|_| BAD)?;
        let r = receive(authorized, &mut events, &url, &folder, dest, sha).await;
        page.detach();
        r
    })
    .await;
    c.detach();
    res.map_err(|_| "Download timed out")?
}
async fn receive(
    authorized: impl Fn() -> bool,
    rx: &mut tokio::sync::broadcast::Receiver<Value>,
    url: &str,
    folder: &Path,
    dest: &Path,
    sha: &str,
) -> Result<u64> {
    let mut tracker = DownloadTracker::new(DEFAULT_MAX_DOWNLOAD_BYTES);
    let mut started = None;
    loop {
        let event = rx.recv().await.map_err(|_| BAD)?;
        let p = &event["params"];
        let guid = p["guid"].as_str().ok_or(BAD)?;
        if guid.len() != 36 || !guid.bytes().all(|b| b.is_ascii_hexdigit() || b == b'-') {
            return Err(BAD.into());
        }
        if event["method"] == "Browser.downloadWillBegin" {
            if started.is_some() || p["url"] != url {
                return Err(BAD.into());
            }
            tracker
                .on_download_will_begin(
                    DownloadWillBeginEvent {
                        guid: guid.into(),
                        url: url.into(),
                        suggested_filename: p["suggestedFilename"].as_str().ok_or(BAD)?.into(),
                    },
                    &url_origin(url).ok_or(BAD)?,
                )
                .map_err(|_| BAD)?;
            started = Some(guid.to_owned());
            continue;
        }
        if started.as_deref() != Some(guid) {
            return Err(BAD.into());
        }
        let size = |v: &Value| {
            v.as_f64()
                .filter(|n| {
                    n.fract() == 0.0 && (0.0..=DEFAULT_MAX_DOWNLOAD_BYTES as f64).contains(n)
                })
                .map(|n| n as u64)
                .ok_or(BAD)
        };
        let received_bytes = size(&p["receivedBytes"])?;
        let total_bytes = size(&p["totalBytes"])?;
        let state = match p["state"].as_str() {
            Some("inProgress") => DownloadState::InProgress,
            Some("completed") => DownloadState::Completed,
            _ => return Err(BAD.into()),
        };
        let path = folder.join(guid);
        let r = tracker
            .on_download_progress(DownloadProgressEvent {
                guid: guid.into(),
                state,
                received_bytes,
                total_bytes,
                file_path: Some(path.clone()),
            })
            .map_err(|_| BAD)?;
        if state != DownloadState::Completed {
            continue;
        }
        if r.received_bytes != received_bytes
            || (total_bytes > 0 && total_bytes != received_bytes)
            || r.sha256
                .as_deref()
                .is_none_or(|s| !s.eq_ignore_ascii_case(sha))
        {
            return Err(BAD.into());
        }
        fs::rename(path, folder.join("download.bin")).map_err(|_| BAD)?;
        let entries = [
            TransferEntry {
                path: ".".into(),
                size: 0,
                sha256: String::new(),
                directory: true,
            },
            TransferEntry {
                path: "download.bin".into(),
                size: received_bytes,
                sha256: sha.into(),
                directory: false,
            },
        ];
        TransferBroker::new(dest)
            .and_then(|broker| {
                broker.publish(folder, &entries, || {
                    authorized()
                        && r.sha256
                            .as_deref()
                            .is_some_and(|s| s.eq_ignore_ascii_case(sha))
                })
            })
            .map_err(|_| "Cannot publish. Inspect the transfer receipt before trying again.")?;
        return Ok(received_bytes);
    }
}
#[tokio::test]
async fn cdp_socket_events_publish_only_the_digest_bound_file() {
    use tokio::net::TcpListener;
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!(
        "ws://{}/devtools/browser/test",
        listener.local_addr().unwrap()
    );
    let url = "https://example.org/file";
    let guid = "00112233-1111-2222-3333-445566778899";
    let root = std::env::temp_dir().join(format!("verified-cdp-{}", std::process::id()));
    fs::create_dir(&root).unwrap();
    fs::write(root.join(guid), b"verified").unwrap();
    let server = tokio::spawn(async move {
        let mut ws = tokio_tungstenite::accept_async(listener.accept().await.unwrap().0)
            .await
            .unwrap();
        let _ = ws.next().await;
        for v in [
            json!({"id":1,"result":{}}),
            json!({"method":"Browser.downloadWillBegin","params":{"guid":guid,"url":url,"suggestedFilename":"x.txt"}}),
            json!({"method":"Browser.downloadProgress","params":{"guid":guid,"state":"completed","receivedBytes":8.0,"totalBytes":8.0,"filePath":"untrusted"}}),
        ] {
            ws.send(Message::Text(v.to_string().into())).await.unwrap();
        }
    });
    let client = WsCdpClient::connect(&endpoint).await.unwrap();
    let mut rx = client.downloads.subscribe();
    client
        .send_command("Browser.setDownloadBehavior", json!({}))
        .await
        .unwrap();
    let dest = root.join("final");
    let n = tokio::time::timeout(
        Duration::from_secs(2),
        receive(
            || true,
            &mut rx,
            url,
            &root,
            &dest,
            &sha256_hex(b"verified"),
        ),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(n, 8);
    assert_eq!(fs::read(dest.join("download.bin")).unwrap(), b"verified");
    server.await.unwrap();
    client.detach();
    fs::remove_dir_all(root).unwrap();
}
