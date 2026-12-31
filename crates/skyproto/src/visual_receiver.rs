//! Decode ordered visuals and issue a fence reply only after the renderer
//! acknowledges the corresponding update. A failed render poisons the stream.
use crate::{
    ProtoError,
    frame::{FrameFlags, Lane, SKYPROTO_HEADER_LEN, SkyProtoFrameHeader},
    tiles::{
        CompactRecvBuf, CursorShape, FenceFlags, FenceMessage, RecvWaitError, TilePacket,
        decode_tile_packet,
    },
};
fn invalid() -> ProtoError {
    ProtoError::Transport("Unexpected visual sequence or invalid fence".into())
}

pub fn next_packet(
    buf: &mut CompactRecvBuf,
) -> Result<Option<(SkyProtoFrameHeader, Vec<u8>)>, ProtoError> {
    buf.try_parse_atomic(|input| {
        let h = SkyProtoFrameHeader::decode(input.take_unchecked_slice(SKYPROTO_HEADER_LEN)?)
            .map_err(RecvWaitError::Fatal)?;
        let body = input.take_unchecked_slice(h.payload_len as usize)?;
        Ok((h, body.to_vec()))
    })
}
#[derive(Debug)]
pub enum VisualUpdate<'a> {
    Keyframe(&'a [u8]),
    Tiles(TilePacket),
    Cursor(CursorShape),
    FenceReply(FenceMessage),
}
#[derive(Default)]
pub struct VisualReceiver {
    last: Option<u32>,
    sync: Option<FenceMessage>,
    poisoned: bool,
}
impl VisualReceiver {
    /// Apply synchronously in stream order. The reply callback must finish before
    /// the next packet can be presented, also enforcing BLOCK_AFTER.
    pub fn receive(
        &mut self,
        h: SkyProtoFrameHeader,
        body: &[u8],
        mut render: impl FnMut(VisualUpdate<'_>) -> Result<(), ProtoError>,
        mut reply: impl FnMut(FenceMessage) -> Result<(), ProtoError>,
    ) -> Result<(), ProtoError> {
        if self.poisoned {
            return Err(invalid());
        }
        self.poisoned = true;
        if h.lane()? != Lane::Visual
            || body.len() != h.payload_len as usize
            || self.last.is_some_and(|prev| {
                !(1..=i32::MAX as u32).contains(&h.seq_num().wrapping_sub(prev))
            })
        {
            return Err(invalid());
        }
        match h.flags_typed() {
            FrameFlags::FENCE => {
                let msg = FenceMessage::decode(body)?;
                if msg.flags.0 & !0x80000007 != 0 {
                    return Err(invalid());
                }
                if !msg.is_request() {
                    render(VisualUpdate::FenceReply(msg))?;
                } else if msg.flags.contains(FenceFlags::SYNC_NEXT) {
                    if self.sync.is_some() {
                        return Err(invalid());
                    }
                    self.sync = Some(msg.make_reply())
                } else {
                    reply(msg.make_reply())?
                }
            }
            FrameFlags::CURSOR => render(VisualUpdate::Cursor(CursorShape::decode(body)?))?,
            FrameFlags::DELTA => {
                let packet = decode_tile_packet(body)?;
                if packet.full_frame_fallback || packet.dirty_tiles.len() != h.meta() as usize {
                    return Err(invalid());
                }
                render(VisualUpdate::Tiles(packet))?;
            }
            FrameFlags::KEYFRAME if !body.is_empty() => {
                render(VisualUpdate::Keyframe(body))?;
                if let Some(msg) = self.sync.take() {
                    reply(msg)?;
                }
            }
            _ => return Err(invalid()),
        }
        self.last = Some(h.seq_num());
        self.poisoned = false;
        Ok(())
    }
}
#[test]
fn split_receive_rolls_back_and_sync_fence_follows_render() {
    use crate::frame::encode_frame_into;
    let msg = FenceMessage::request(
        FenceFlags::SYNC_NEXT.union(FenceFlags::BLOCK_AFTER),
        vec![45],
    )
    .unwrap();
    let mut bytes = Vec::new();
    encode_frame_into(
        Lane::Visual,
        FrameFlags::FENCE,
        1,
        0,
        0,
        &msg.encode().unwrap(),
        &mut bytes,
    )
    .unwrap();
    let mut b = CompactRecvBuf::default();
    for byte in &bytes[..bytes.len() - 1] {
        b.push_slice(&[*byte]).unwrap();
        assert!(next_packet(&mut b).unwrap().is_none());
    }
    b.push_slice(&bytes[bytes.len() - 1..]).unwrap();
    let (h, p) = next_packet(&mut b).unwrap().unwrap();
    assert!(b.is_empty());
    let mut receiver = VisualReceiver::default();
    receiver.receive(h, &p, |_| panic!(), |_| panic!()).unwrap();
    let h = SkyProtoFrameHeader::new(Lane::Visual, FrameFlags::KEYFRAME, 2, 0, 0, 1);
    let rendered = std::cell::Cell::new(false);
    receiver
        .receive(
            h,
            &[0],
            |_| {
                rendered.set(true);
                Ok(())
            },
            |r| {
                assert!(rendered.get());
                assert_eq!(r, msg.make_reply());
                Ok(())
            },
        )
        .unwrap();
    assert!(
        receiver
            .receive(h, &[0], |_| panic!(), |_| panic!())
            .is_err()
    );
}
