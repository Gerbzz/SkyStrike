//! Private, synthetic end-to-end browser receiver. Never attaches to an existing
//! browser or injects OS input. Default mode never contacts a model or web site.
#[cfg(any(not(windows), feature = "portable-backend"))]
fn main() {
    eprintln!("Requires the native Windows browser launcher.")
}
#[cfg(all(windows, not(feature = "portable-backend")))]
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    use base64::Engine;
    use serde_json::{Value, json};
    use skystrike_core::{ActionCommand, AgentMode, MouseButton, handoff::Delivery};
    use skystrike_providers::{
        VisionAttachment, native_tools::MotorTargetMode, router::ProviderRoute,
        streaming::StreamingProviderClient,
    };
    use skystrike_ui::reflex::{Detector, Query};
    use skystrike_win::{browser_cdp::CdpClient, browser_pool::*};
    use std::{fs, time::Instant};
    // The local test server knows neither the page seed nor the hidden center.
    // It has to decode the same JPEG carried over the application HTTP client.
    async fn serve() -> std::io::Result<String> {
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let base = format!("http://{}/v1", listener.local_addr()?);
        tokio::spawn(async move {
            let Ok((sock, _)) = listener.accept().await else {
                return;
            };
            let mut reader = BufReader::new(sock);
            let mut det = Detector::default();
            let Some(q) = Query::parse("click blue target") else {
                return;
            };
            for i in 0..30 {
                let mut n = 0;
                for _ in 0..64 {
                    let mut line = String::new();
                    if reader.read_line(&mut line).await.unwrap_or_default() == 0 {
                        return;
                    }
                    if line == "\r\n" {
                        break;
                    }
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        n = v.trim().parse::<usize>().unwrap_or(0)
                    }
                }
                if n == 0 || n > 2_000_000 {
                    return;
                }
                let mut buf = vec![0; n];
                if reader.read_exact(&mut buf).await.is_err() {
                    return;
                }
                let Ok(body) = serde_json::from_slice::<Value>(&buf) else {
                    return;
                };
                if !body["tools"]
                    .as_array()
                    .is_some_and(|a| a.iter().any(|v| v["function"]["name"] == "browser"))
                {
                    return;
                }
                let Some(url) = body["messages"]
                    .as_array()
                    .and_then(|a| a.last())
                    .and_then(|m| m["content"].as_array())
                    .and_then(|parts| parts.iter().find_map(|p| p["image_url"]["url"].as_str()))
                    .and_then(|s| s.strip_prefix("data:image/jpeg;base64,"))
                else {
                    return;
                };
                let Ok(data) = base64::engine::general_purpose::STANDARD.decode(url) else {
                    return;
                };
                let Ok(img) = image::load_from_memory(&data) else {
                    return;
                };
                let Some((x, y)) = det.locate(&img.to_rgb8(), 0, q) else {
                    return;
                };
                let pos = json!({"target":{"point":{"x":x as f64/1279.,"y":y as f64/719.}}});
                let out=json!({"model":"synthetic-local","choices":[{"finish_reason":"tool_calls","message":{"role":"assistant","tool_calls":[{"id":format!("test{i}"),"type":"function","function":{"name":"click","arguments":pos.to_string()}}]}}]}).to_string();
                let res = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{out}",
                    out.len()
                );
                if reader.get_mut().write_all(res.as_bytes()).await.is_err() {
                    return;
                }
            }
        });
        Ok(base)
    }

    let args: Vec<_> = std::env::args().skip(1).collect();
    // Explicit one-model benchmark. No secret from personal app settings is read.
    let loopback = args.as_slice() == ["--loopback"];
    let simulated = "synthetic-local".to_owned();
    let mut endpoint = None;
    let cloud = match args.as_slice() {
        [_] if loopback => {
            endpoint = Some(serve().await?);
            Some((&simulated, String::new(), StreamingProviderClient::new()))
        }
        [] => None,
        [flag, model] if flag == "--openai-30-synthetic-frames" && !model.is_empty() => Some((
            model,
            std::env::var("SKYSTRIKE_BENCH_KEY")?,
            StreamingProviderClient::new(),
        )),
        _ => return Err("Unexpected arguments".into()),
    };
    let browser = BrowserProcessLauncher::launch(BrowserLaunchConfig {
        extra_args: vec![
            "--host-resolver-rules=MAP * ~NOTFOUND".into(),
            "--no-proxy-server".into(),
            "--disable-background-networking".into(),
            "--disable-sync".into(),
            "--disable-component-update".into(),
            "--disable-extensions".into(),
        ],
        ..Default::default()
    })
    .await?;
    let v = browser.cdp_version();
    let c = WsCdpClient::connect(&v.web_socket_debugger_url).await?;
    let t = c
        .send_command("Target.createTarget", json!({"url":"about:blank"}))
        .await?;
    let dedicated = WsTabCdpFactory::new(v.port)
        .open_dedicated_tab(t["targetId"].as_str().ok_or("No tab")?)
        .await?;
    let tab = dedicated.as_ref();
    async fn js(
        tab: &dyn CdpClient,
        expression: &str,
    ) -> Result<Value, Box<dyn std::error::Error>> {
        let r = tab
            .send_command(
                "Runtime.evaluate",
                json!({"expression":expression,"returnByValue":true,"awaitPromise":true}),
            )
            .await?;
        if r.get("exceptionDetails").is_some() {
            return Err("Fixture script failed".into());
        }
        Ok(r["result"]["value"].clone())
    }
    async fn click(tab: &dyn CdpClient, x: u32, y: u32) -> Result<(), Box<dyn std::error::Error>> {
        if x >= 1280 || y >= 720 {
            return Err("Point outside fixture".into());
        }
        for event in ["mousePressed", "mouseReleased"] {
            tab.send_command(
                "Input.dispatchMouseEvent",
                json!({"type":event,"x":x,"y":y,"button":"left","clickCount":1}),
            )
            .await?;
        }
        Ok(())
    }
    tab.send_command(
        "Emulation.setDeviceMetricsOverride",
        json!({"width":1280,"height":720,"deviceScaleFactor":1,"mobile":false}),
    )
    .await?;
    let root = browser.user_data_dir().join("fixture");
    let docs = root.join("Documents");
    let downloads = root.join("Downloads");
    fs::create_dir_all(docs.join("Game/BuildPlanner"))?;
    fs::create_dir_all(&downloads)?;
    c.send_command(
        "Browser.setDownloadBehavior",
        json!({"behavior":"allow","downloadPath":downloads}),
    )
    .await?;
    let started = Instant::now();
    js(tab,r#"(()=>{
        document.head.innerHTML='<meta http-equiv="Content-Security-Policy" content="default-src &apos;none&apos;; style-src &apos;unsafe-inline&apos;">';
        document.body.innerHTML='<main style="height:2400px"><h1>Workshop</h1><button>Download build file</button><input type=password value=private><p style="margin-top:1200px">Guide</p><button>Read guide</button></main>';
        document.querySelector("button").onclick=()=>{const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([JSON.stringify({name:"Sample",skills:["a"]})],{type:"application/json"}));a.download="Sample.build";a.click()};
        scrollTo(0,1100);return scrollY;
    })()"#).await?;
    let script = include_str!("../../skystrike-win/src/outline.js");
    let rows = js(
        tab,
        &format!("({script})(location.origin,'download build')"),
    )
    .await?;
    assert_eq!(rows[0]["where"], "above");
    assert_eq!(rows[0]["label"], "Download build file");
    assert!(!rows.to_string().contains("private"));
    let pos=js(tab,&format!(r#"(()=>{{let e=[...document.querySelectorAll('button')].filter(e=>e.innerText==={});if(e.length!==1) return null;e[0].scrollIntoView();let r=e[0].getBoundingClientRect();return [Math.round(r.x+r.width/2),Math.round(r.y+r.height/2)]}})()"#,rows[0]["label"])).await?;
    click(
        tab,
        pos[0].as_u64().ok_or("No control")? as u32,
        pos[1].as_u64().ok_or("No control")? as u32,
    )
    .await?;
    let src = downloads.join("Sample.build");
    for _ in 0..150 {
        if src.is_file() {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(25)).await
    }
    let d = Delivery::inspect(
        &downloads,
        &docs,
        "Sample.build",
        "Game/BuildPlanner/Sample.build",
    )?;
    d.publish(&downloads, &docs, || true)?;
    assert_eq!(
        fs::read(src)?,
        fs::read(docs.join("Game/BuildPlanner/Sample.build"))?
    );
    println!(
        "scout above viewport + trusted click + synthetic file + verified copy: {:.1} ms (test approval)",
        started.elapsed().as_secs_f64() * 1e3
    );
    let mut detector = if cloud.is_none() {
        Detector::warm().await
    } else {
        Detector::default()
    };
    let query = Query::parse("click blue target").unwrap();
    let setup = r#"(()=>{
        document.body.style='margin:0;overflow:hidden';document.body.innerHTML='<canvas width=1280 height=720></canvas>';scrollTo(0,0);
        const ctx=document.querySelector("canvas").getContext("2d",{alpha:false});
        let seed=19031,x,y,n=0,bad=0,ready=false,start=0,last=0,delta=[];
        const rand=()=>{seed=(Math.imul(1664525,seed)+1013904223)>>>0;return seed/4294967296};
        function draw(){
            ctx.fillStyle='#19212b';ctx.fillRect(0,0,1280,720);
            ctx.fillStyle='#dddddd';ctx.font='18px sans-serif';ctx.fillText('REACTION LAB     '+n+' / 30',32,35);
            ctx.fillStyle='#406af7';ctx.fillRect(1162,20,55,12);
            x=45+Math.floor(rand()*1190);y=88+Math.floor(rand()*580);
            for(const [r,color] of [[31,'#427aff'],[23,'#fff'],[18,'#427aff'],[10,'#fff'],[6,'#427aff']]){
                ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fillStyle=color;ctx.fill()
            }
            ready=true;
        }
        document.onmousedown=e=>{
            if(!e.isTrusted||!ready||e.button||Math.hypot(e.clientX-x,e.clientY-y)>31){bad++;return}
            ready=false;n++;const now=performance.now();delta.push(now-last);last=now;
            if(n<30)requestAnimationFrame(draw);
        };
        window.startTrial=()=>{n=bad=0;delta=[];last=start=performance.now();draw();return true};
        window.receipt=()=>new Promise(resolve=>{function send(){resolve({n,bad,delta,elapsed:last-start})}
            if(ready||n===30)send();else requestAnimationFrame(send)});
        return startTrial()
    })()"#;
    js(tab, setup).await?;
    async fn capture(tab: &dyn CdpClient) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let frame = tab
            .send_command(
                "Page.captureScreenshot",
                json!({"format":"jpeg","quality":80,"optimizeForSpeed":true}),
            )
            .await?;
        Ok(base64::engine::general_purpose::STANDARD
            .decode(frame["data"].as_str().ok_or("no frame")?)?)
    }
    // Negative control and warm-up, excluded from the timed series.
    click(tab, 1, 1).await?;
    let rejected = js(tab, "receipt()").await?;
    assert_eq!(rejected["bad"], 1);
    assert_eq!(rejected["n"], 0);
    if cloud.is_none() {
        let f = image::load_from_memory(&capture(tab).await?)?.to_rgb8();
        detector
            .locate(&f, 1, query)
            .ok_or("Missing target on warm-up")?;
    }
    let route = if loopback {
        ProviderRoute::LmStudio
    } else {
        ProviderRoute::OpenAi
    };
    let decoder = cloud.as_ref().map(|_| {
        skystrike_ui::session_wave_c::SessionWaveCEngine::new(
            false,
            AgentMode::DryRun,
            skystrike_win::hooks::SafetyHookState::new(),
        )
    });
    // Start the compositor subscription after resetting the trial. The clock
    // includes subscription and the initial JPEG as well as subsequent redraws.
    // The reset changes the target. Do not subscribe while Chromium can
    // still deliver the warm-up surface as its initial compositor frame.
    // Both animation callbacks count against the first measured hit.
    js(tab, "new Promise(resolve=>{startTrial();requestAnimationFrame(()=>requestAnimationFrame(()=>resolve(true)))})").await?;
    let mut after = Instant::now();
    let mut frames = if std::env::var_os("SKYSTRIKE_BENCH_SNAPSHOT").is_none() {
        TabFrames::start(dedicated.clone()).await.ok()
    } else {
        None
    };
    let mut streamed = 0;
    let mut stages = [0.; 3];
    let mut reused = 0;
    let mut changed = 0;
    let mut report = Value::Null;
    let mut previous: Option<std::sync::Arc<CompositorFrame>> = None;
    let mut duplicates = 0;
    for attempt in 1..=30 {
        let now = Instant::now();
        let fresh = if let Some(feed) = frames.as_mut() {
            // Arrival time alone cannot tell a repeated frame from a new
            // target. Reject duplicate images before asking for another click.
            let mut candidate = None;
            for _ in 0..2 {
                let Some(frame) = feed.next_after(after).await else {
                    break;
                };
                if previous
                    .as_ref()
                    .is_some_and(|last| last.jpeg_base64 == frame.jpeg_base64)
                {
                    duplicates += 1;
                    continue;
                }
                candidate = Some(frame);
                break;
            }
            candidate
        } else {
            None
        };
        let jpeg = if let Some(f) = fresh {
            streamed += 1;
            previous = Some(f.clone());
            base64::engine::general_purpose::STANDARD.decode(&f.jpeg_base64)?
        } else {
            if let Some(old) = frames.take() {
                old.stop().await?;
            }
            capture(tab).await?
        };
        if image::ImageReader::with_format(std::io::Cursor::new(&jpeg), image::ImageFormat::Jpeg)
            .into_dimensions()?
            != (1280, 720)
        {
            return Err("Unexpected viewport".into());
        }
        let decode = Instant::now();
        let (x, y) = if let Some((model, key, client)) = &cloud {
            let result=client.desktop_completion(route,endpoint.as_deref(),(!loopback).then_some(key.as_str()),model,"Locate the blue circular target in this synthetic screen. Return one native left click at its center.",&[],"Image 1280x720, origin top left.",&VisionAttachment::new(jpeg,1280,720),MotorTargetMode::Unspecified).await.map_err(|_|"Provider request failed")?;
            if !result.completed_cleanly || result.served_model.as_deref() != Some(model.as_str()) {
                return Err("Unverified response".into());
            }
            let actions = decoder
                .as_ref()
                .and_then(|d| {
                    d.try_decode_native_tool_json(route, model, &result.text, [0, 0, 1280, 720])
                })
                .ok_or("Missing validated point")?;
            let [
                ActionCommand::Click {
                    x,
                    y,
                    button: MouseButton::Left,
                    count: 1,
                },
            ] = actions.as_slice()
            else {
                return Err("Expected a single point".into());
            };
            ((*x).try_into()?, (*y).try_into()?)
        } else {
            let frame = image::load_from_memory(&jpeg)?.to_rgb8();
            let p = detector
                .locate(&frame, 1, query)
                .ok_or("No unique target")?;
            reused += detector.reused;
            changed += detector.changed;
            p
        };
        let action = Instant::now();
        click(tab, x, y).await?;
        report = js(tab, "receipt()").await?;
        // Exclude frames delivered before this action and redraw completed.
        after = Instant::now();
        if report["n"].as_u64() != Some(attempt) || report["bad"].as_u64() != Some(0) {
            eprintln!(
                "Attempt {attempt} unconfirmed. Accepted {} missed {}. No retry.",
                report["n"], report["bad"]
            );
            break;
        }
        stages[0] += (decode - now).as_secs_f64();
        stages[1] += (action - decode).as_secs_f64();
        stages[2] += action.elapsed().as_secs_f64();
    }
    if let Some(feed) = frames {
        feed.stop().await?;
    }
    println!("Fresh compositor frames {streamed}/30, duplicate frames rejected {duplicates}");
    let mut times: Vec<f64> = serde_json::from_value(report["delta"].clone())?;
    let n = times.len();
    let misses = report["bad"].as_u64().ok_or("No receipt")?;
    let first = times.first().copied().unwrap_or_default();
    times.sort_by(f64::total_cmp);
    println!(
        "mode={} hits={n} misses={misses} first={first:.2} total={} ms capture,model,dispatch_with_redraw ms/attempt={:?} reused={reused} changed={changed}",
        if loopback {
            "loopback mock"
        } else if cloud.is_some() {
            "cloud"
        } else if detector.on_gpu() {
            "local GPU"
        } else {
            "local CPU"
        },
        report["elapsed"],
        stages.map(|v| v * 1000. / (n as u64 + misses).max(1) as f64)
    );
    if n != 30 || misses != 0 {
        return Err("Receiver missed a target".into());
    }
    println!(
        "mean={:.2} p50={:.2} p95={:.2} ms per accepted hit",
        times.iter().sum::<f64>() / 30.,
        (times[14] + times[15]) / 2.,
        times[28]
    );
    tab.detach();
    c.detach();
    browser.terminate();
    Ok(())
}
