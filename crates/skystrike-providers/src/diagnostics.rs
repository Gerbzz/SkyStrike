//! Optional transport-only diagnostics. The diagnostic never sends a key,
//! user data, or a generation request. Use the validated endpoint and pin
//! the first resolved address for both the TCP and HTTPS probes.
use crate::router::{ProviderRoute, http_base};
use serde_json::{Value, json};
use std::{net::IpAddr, time::Duration};

pub async fn probe(route: ProviderRoute, base: Option<&str>) -> Value {
    let mut report = json!({"route":route.id(),"inference":false,"endpoint":false,"dns":null,"tcp":null,"tls":null,"http":null});
    if route.is_subscription() {
        report["transport"] = json!("subscription_cli");
        return report;
    }
    let Ok(valid) = http_base(route, base) else {
        return report;
    };
    let Ok(url) = reqwest::Url::parse(valid) else {
        return report;
    };
    let Some(host) = url.host_str() else {
        return report;
    };
    let Some(port) = url.port_or_known_default() else {
        return report;
    };
    let host = host.trim_matches(['[', ']']);
    report["endpoint"] = json!(true);
    let timeout = Duration::from_secs(4);
    let Ok(Ok(mut addrs)) =
        tokio::time::timeout(timeout, tokio::net::lookup_host((host, port))).await
    else {
        report["dns"] = json!(false);
        return report;
    };
    let loopback = matches!(host, "localhost" | "127.0.0.1" | "::1");
    let Some(addr) = addrs.find(|addr| {
        let ip = addr.ip().to_canonical();
        if loopback {
            return ip.is_loopback();
        }
        !ip.is_unspecified()
            && !ip.is_multicast()
            && !ip.is_loopback()
            && match ip {
                IpAddr::V4(v) => !v.is_private() && !v.is_link_local() && !v.is_broadcast(),
                IpAddr::V6(v) => !v.is_unicast_link_local() && !v.is_unique_local(),
            }
    }) else {
        report["dns"] = json!(false);
        return report;
    };
    report["dns"] = json!(true);
    let Ok(Ok(socket)) = tokio::time::timeout(timeout, tokio::net::TcpStream::connect(addr)).await
    else {
        report["tcp"] = json!(false);
        return report;
    };
    drop(socket);
    report["tcp"] = json!(true);
    let Ok(client) = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(timeout)
        .resolve(host, addr)
        .build()
    else {
        return report;
    };
    let tls = url.scheme() == "https";
    match client.head(url.clone()).send().await {
        Ok(response) => {
            if tls {
                report["tls"] = json!(true);
            }
            report["http"] = json!(response.status().as_u16());
            report["reachable"] = json!(true);
        }
        Err(e) => {
            if tls && e.is_connect() {
                report["tls"] = json!(false);
            }
            report["reachable"] = json!(false);
        }
    }
    report
}

#[tokio::test]
async fn transport_probe_has_no_credentials_or_followed_redirects() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}/api", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        drop(listener.accept().await.unwrap());
        let mut c = listener.accept().await.unwrap().0;
        let mut data = [0u8; 4096];
        let n = c.read(&mut data).await.unwrap();
        let header = String::from_utf8_lossy(&data[..n]).to_lowercase();
        assert!(header.starts_with("head /api ") && !header.contains("authorization"));
        c.write_all(b"HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:1/never\r\nContent-Length: 0\r\n\r\n").await.unwrap();
    });
    let value = probe(ProviderRoute::OpenAi, Some(&base)).await;
    assert_eq!(value["http"], 302);
    assert_eq!(value["tcp"], true);
    assert_eq!(value["inference"], false);
    server.await.unwrap();
    assert_eq!(
        probe(ProviderRoute::OpenAi, Some("http://example.test")).await["endpoint"],
        false
    );
}
