//! Optional v106 loopback motor. Only a read-only location is accepted.
//! Button, scroll and timed input predictions never reach a desktop injector.
use crate::grounder::{NormPoint, VlmLocateRequest};
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::Duration,
};
use tokio_tungstenite::{
    MaybeTlsStream, WebSocketStream,
    tungstenite::{Message, protocol::WebSocketConfig},
};
type Socket = WebSocketStream<MaybeTlsStream<tokio::net::TcpStream>>;
type Result<T> = std::result::Result<T, &'static str>;
static SEQ: AtomicU64 = AtomicU64::new(1);

/// Bounded MessagePack subset for configuration, view and inference replies.
fn unpack(data: &mut &[u8], depth: u8) -> Option<Value> {
    if depth > 12 {
        return None;
    }
    fn take<'a>(bytes: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
        let (left, right) = bytes.split_at_checked(n)?;
        *bytes = right;
        Some(left)
    }
    fn integer(bytes: &mut &[u8], n: usize) -> Option<u64> {
        Some(take(bytes, n)?.iter().fold(0u64, |v, b| v << 8 | *b as u64))
    }
    let tag = take(data, 1)?[0];
    Some(match tag {
        0..=127 => json!(tag),
        0xe0..=0xff => json!(tag as i8),
        0xc0 => Value::Null,
        0xc2 | 0xc3 => json!(tag == 0xc3),
        0xcc..=0xcf => json!(integer(data, 1 << (tag - 0xcc))?),
        0xd0..=0xd3 => {
            let n = 1usize << (tag - 0xd0);
            let shift = 64 - n * 8;
            json!(((integer(data, n)? << shift) as i64) >> shift)
        }
        0xca => Value::Number(serde_json::Number::from_f64(
            f32::from_bits(integer(data, 4)? as u32) as f64,
        )?),
        0xcb => Value::Number(serde_json::Number::from_f64(f64::from_bits(integer(
            data, 8,
        )?))?),
        0xa0..=0xbf | 0xd9..=0xdb => {
            let len = if tag <= 0xbf {
                (tag & 31) as usize
            } else {
                integer(data, 1 << (tag - 0xd9))? as usize
            };
            json!(std::str::from_utf8(take(data, len)?).ok()?)
        }
        0x80..=0x9f | 0xdc..=0xdf => {
            let count = if tag <= 0x9f {
                (tag & 15) as usize
            } else {
                integer(data, if tag & 1 == 0 { 2 } else { 4 })? as usize
            };
            if count > 512 {
                return None;
            }
            if !(0x90..0xde).contains(&tag) {
                let mut map = serde_json::Map::new();
                for _ in 0..count {
                    let key = unpack(data, depth + 1)?.as_str()?.to_string();
                    if map.insert(key, unpack(data, depth + 1)?).is_some() {
                        return None;
                    }
                }
                Value::Object(map)
            } else {
                Value::Array(
                    (0..count)
                        .map(|_| unpack(data, depth + 1))
                        .collect::<Option<_>>()?,
                )
            }
        }
        _ => return None,
    })
}
fn pack(v: &Value, buf: &mut Vec<u8>, frame: Option<&[u8]>) -> Result<()> {
    match v {
        Value::Object(map) if map.len() + usize::from(frame.is_some()) < 16 => {
            buf.push(0x80 | ((map.len() + usize::from(frame.is_some())) as u8));
            for (k, v) in map {
                pack(&json!(k), buf, None)?;
                pack(v, buf, None)?;
            }
            if let Some(jpeg) = frame {
                pack(&json!("frame"), buf, None)?;
                buf.push(0xc6);
                buf.extend_from_slice(&(jpeg.len() as u32).to_be_bytes());
                buf.extend_from_slice(jpeg);
            }
        }
        Value::String(s) if s.len() <= 4096 => {
            buf.push(0xda);
            buf.extend_from_slice(&(s.len() as u16).to_be_bytes());
            buf.extend_from_slice(s.as_bytes());
        }
        Value::Array(items) if items.len() < 16 => {
            buf.push(0x90 | items.len() as u8);
            for item in items {
                pack(item, buf, None)?;
            }
        }
        Value::Bool(b) => buf.push(if *b { 0xc3 } else { 0xc2 }),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                buf.push(0xd3);
                buf.extend_from_slice(&i.to_be_bytes());
            } else {
                buf.push(0xcb);
                buf.extend_from_slice(&n.as_f64().ok_or("number")?.to_be_bytes());
            }
        }
        _ => return Err("unsupported message"),
    }
    Ok(())
}
async fn send(socket: &mut Socket, data: Value, jpeg: Option<&[u8]>) -> Result<()> {
    let mut buf = Vec::new();
    pack(&data, &mut buf, jpeg)?;
    socket
        .send(Message::Binary(buf.into()))
        .await
        .map_err(|_| "motor disconnected")
}
async fn receive(socket: &mut Socket, kind: &str) -> Result<Value> {
    for _ in 0..8 {
        let Some(Ok(Message::Binary(data))) = socket.next().await else {
            return Err("missing binary reply");
        };
        let mut bytes = data.as_ref();
        let value = unpack(&mut bytes, 0)
            .filter(|_| bytes.is_empty())
            .ok_or("malformed reply")?;
        if value["type"] == "keepalive" {
            continue;
        }
        if value["type"] != kind {
            return Err("unexpected message");
        }
        return Ok(value);
    }
    Err("missing response")
}
fn endpoint(reply: &Value, sid: &str) -> Result<Option<NormPoint>> {
    if reply["session_id"] != sid
        || reply["read_frame_id"] != 0
        || reply["first_frame_id"].as_u64().unwrap_or(0) == 0
        || (!reply["observation_id"].is_null() && reply["observation_id"] != 1)
        || reply["inference_ms"].as_f64().is_none_or(|n| n < 0.)
    {
        return Err("stale prediction");
    }
    if reply["step_status"] != "complete" {
        return Ok(None);
    }
    let rows = reply["rows"]
        .as_array()
        .filter(|r| r.len() == 4)
        .ok_or("invalid burst")?;
    let mut point = None;
    for row in rows {
        if !row
            .as_array()
            .is_some_and(|r| r.len() == 5 && r.iter().all(Value::is_number))
        {
            return Err("invalid row");
        }
        point = Some(
            NormPoint::new(row[0].as_f64().ok_or("x")?, row[1].as_f64().ok_or("y")?)
                .map_err(|_| "off screen")?,
        );
    }
    Ok(point)
}

pub struct DexterClient(String);
impl DexterClient {
    pub fn new(url: &str) -> Result<Self> {
        let u = reqwest::Url::parse(url).map_err(|_| "invalid motor endpoint")?;
        if u.scheme() != "ws"
            || !matches!(u.host_str(), Some("127.0.0.1" | "[::1]"))
            || !u.username().is_empty()
            || u.password().is_some()
            || u.query().is_some()
            || u.fragment().is_some()
        {
            return Err("motor must use numeric loopback");
        }
        Ok(Self(u.to_string()))
    }
    pub async fn locate(&self, request: &VlmLocateRequest) -> Result<Option<NormPoint>> {
        tokio::time::timeout(Duration::from_secs(4), self.run(request))
            .await
            .map_err(|_| "motor timeout")?
    }
    async fn run(&self, req: &VlmLocateRequest) -> Result<Option<NormPoint>> {
        let f = req.crop_frame.clone();
        if req.query.len() > 1024
            || req.query.trim().is_empty()
            || f.width < 8
            || f.height < 8
            || f.width > 4096
            || f.height > 4096
            || f.pixels.len() != f.width as usize * f.height as usize * 4
        {
            return Err("invalid request");
        }
        let view = json!({"x":req.roi.x,"y":req.roi.y,"w":f.width,"h":f.height});
        let jpeg = tokio::task::spawn_blocking(move || {
            let rgb = f
                .pixels
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|p| p[..3].iter().copied())
                .collect::<Vec<_>>();
            let mut out = Vec::new();
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 85)
                .encode(&rgb, f.width, f.height, image::ExtendedColorType::Rgb8)
                .map_err(|_| "invalid raster")?;
            Result::<Vec<u8>>::Ok(out)
        })
        .await
        .map_err(|_| "encoding stopped")??;
        let config = WebSocketConfig::default()
            .max_message_size(Some(65536))
            .max_frame_size(Some(65536));
        let (mut sock, _) =
            tokio_tungstenite::connect_async_with_config(&self.0, Some(config), true)
                .await
                .map_err(|_| "motor unavailable")?;
        send(&mut sock,json!({"type":"config","protocol_version":106,"platform":std::env::consts::OS,"package_version":env!("CARGO_PKG_VERSION"),"features":[]}),None).await?;
        let c = receive(&mut sock, "server_config").await?;
        if c["protocol_version"] != 106
            || c["control_hz"].as_u64().unwrap_or(0) == 0
            || c["image_schedule"]["request_stride"].as_u64().unwrap_or(0) == 0
            || c["image_schedule"]["image_on_every_capture"] != true
            || c["combine"]["name"] != "play_steps"
        {
            return Err("incompatible motor");
        }
        send(
            &mut sock,
            json!({"type":"view","display":view,"wanted":view}),
            None,
        )
        .await?;
        if receive(&mut sock, "view_set").await?["capture"] != view {
            return Err("wrong viewport");
        }
        send(&mut sock, json!({"type":"warmup"}), Some(&jpeg)).await?;
        receive(&mut sock, "warmup_done").await?;
        let sid = format!(
            "sky-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        );
        send(
            &mut sock,
            json!({"type":"session_begin","session_id":sid}),
            None,
        )
        .await?;
        if receive(&mut sock, "session_ready").await?["session_id"] != sid {
            return Err("session mismatch");
        }
        send(&mut sock,json!({"type":"instruction","session_id":sid,"frame_id":0,"text":format!("Locate {}",req.query)}),None).await?;
        send(&mut sock,json!({"type":"obs","session_id":sid,"frame_id":0,"observation_id":1,"request":true,"t":0.0,"state":[0.5,0.5,0.,0.,0.]}),Some(&jpeg)).await?;
        let ack = receive(&mut sock, "obs_ack").await?;
        if ack["session_id"] != sid
            || ack["frame_id"] != 0
            || (!ack["observation_id"].is_null() && ack["observation_id"] != 1)
        {
            return Err("stale capture");
        }
        let result = endpoint(&receive(&mut sock, "actions").await?, &sid);
        send(
            &mut sock,
            json!({"type":"session_end","session_id":sid}),
            None,
        )
        .await?;
        if receive(&mut sock, "session_ended").await?["session_id"] != sid {
            return Err("stale termination");
        }
        result
    }
}

#[test]
fn motor_reads_only_current_complete_location() {
    assert!(DexterClient::new("ws://example.org").is_err());
    assert!(DexterClient::new("ws://127.0.0.1:31337").is_ok());
    let row = json!([0.4, 0.9, 1., 1., 5.]);
    let mut burst = json!({"type":"actions","session_id":"one","read_frame_id":0,"first_frame_id":1,"step_status":"complete","inference_ms":1,"rows":[row,row,row,row]});
    let mut bytes = Vec::new();
    pack(&burst, &mut bytes, None).unwrap();
    assert_eq!(unpack(&mut bytes.as_slice(), 0).unwrap(), burst);
    assert!(endpoint(&burst, "two").is_err());
    assert!(endpoint(&burst, "one").unwrap().is_some());
    burst["step_status"] = json!("impossible");
    assert!(endpoint(&burst, "one").unwrap().is_none());
    let mut frame = Vec::new();
    pack(&json!({"type":"warmup"}), &mut frame, Some(&[255, 216])).unwrap();
    assert!(frame.ends_with(&[198, 0, 0, 0, 2, 255, 216]));
}

#[tokio::test]
async fn loopback_locate_negotiates_view_and_checks_delivered_frame() {
    use crate::grounder::{GroundingSpace, RgbaFrame};
    use skystrike_core::affine::IntRect;
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let client = DexterClient::new(&format!("ws://{}", listener.local_addr().unwrap())).unwrap();
    let server = tokio::spawn(async move {
        let stream = MaybeTlsStream::Plain(listener.accept().await.unwrap().0);
        let mut ws = tokio_tungstenite::accept_async(stream).await.unwrap();
        let config = receive(&mut ws, "config").await.unwrap();
        assert_eq!(config["protocol_version"], 106);
        send(&mut ws,json!({"type":"server_config","protocol_version":106,"control_hz":30,"image_schedule":{"request_stride":1,"image_on_every_capture":true},"combine":{"name":"play_steps"}}),None).await.unwrap();
        let view = receive(&mut ws, "view").await.unwrap();
        assert_eq!(view["wanted"], json!({"x":3,"y":4,"w":32,"h":32}));
        send(
            &mut ws,
            json!({"type":"view_set","capture":view["wanted"]}),
            None,
        )
        .await
        .unwrap();
        async fn frame(ws: &mut Socket, kind: &str) {
            let bytes = ws.next().await.unwrap().unwrap().into_data();
            assert!(bytes.windows(kind.len()).any(|s| s == kind.as_bytes()));
            let off = bytes.windows(2).position(|s| s == [255, 216]).unwrap();
            let image = image::load_from_memory(&bytes[off..]).unwrap();
            assert_eq!((image.width(), image.height()), (32, 32));
        }
        frame(&mut ws, "warmup").await;
        send(&mut ws, json!({"type":"warmup_done"}), None)
            .await
            .unwrap();
        let sid = receive(&mut ws, "session_begin").await.unwrap()["session_id"].clone();
        send(
            &mut ws,
            json!({"type":"session_ready","session_id":sid}),
            None,
        )
        .await
        .unwrap();
        let instruction = receive(&mut ws, "instruction").await.unwrap();
        assert_eq!(instruction["text"], "Locate sample");
        frame(&mut ws, "obs").await;
        send(
            &mut ws,
            json!({"type":"obs_ack","frame_id":0,"observation_id":1,"session_id":sid}),
            None,
        )
        .await
        .unwrap();
        let row = json!([0.25, 0.75, 0., 0., 0.]);
        send(&mut ws,json!({"type":"actions","session_id":sid,"read_frame_id":0,"first_frame_id":1,"step_status":"complete","inference_ms":2,"rows":[row,row,row,row]}),None).await.unwrap();
        assert_eq!(
            receive(&mut ws, "session_end").await.unwrap()["session_id"],
            sid
        );
        send(
            &mut ws,
            json!({"type":"session_ended","session_id":sid}),
            None,
        )
        .await
        .unwrap();
    });
    let point = client
        .locate(&VlmLocateRequest {
            query: "sample".into(),
            roi: IntRect::new(3, 4, 32, 32),
            crop_frame: std::sync::Arc::new(RgbaFrame::solid(32, 32, [0, 0, 0, 255]).unwrap()),
            delivered_size: (32, 32),
            requested_space: GroundingSpace::Normalized,
            pass_index: 1,
        })
        .await
        .unwrap()
        .unwrap();
    server.await.unwrap();
    assert_eq!(point, NormPoint::new(0.25, 0.75).unwrap());
}
