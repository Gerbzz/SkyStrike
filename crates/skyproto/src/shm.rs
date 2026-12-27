use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::ProtoError;
use crate::uia_codec::UiaCompactNode;

const SHM_RING_MAGIC: u32 = 0x534B_5242; // "SKRB"
const WRAP_SENTINEL: u32 = u32::MAX;
const SLOT_HEADER_BYTES: usize = 8; // 4B payload_len + 4B alignment pad

/// Cache-line-aligned atomic 64-bit cursor to prevent false sharing between producer and consumer.
#[repr(C, align(64))]
struct AlignedAtomicU64 {
    value: AtomicU64,
}

impl AlignedAtomicU64 {
    fn new(v: u64) -> Self {
        Self {
            value: AtomicU64::new(v),
        }
    }
}

/// Shared-memory SPSC ring control block placed at byte 0 of the mapped region.
#[repr(C)]
struct ShmRingControl {
    magic: u32,
    capacity: u32,
    notify_seq: AtomicU32,
    _pad0: u32,
    head: AlignedAtomicU64,
    tail: AlignedAtomicU64,
}

const CONTROL_BYTES: usize = std::mem::size_of::<ShmRingControl>();

#[cfg(windows)]
mod platform {
    use super::*;
    use std::ffi::c_void;
    use windows::Win32::Foundation::{CloseHandle, HANDLE, INVALID_HANDLE_VALUE};
    use windows::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_ALL_ACCESS, MEMORY_MAPPED_VIEW_ADDRESS, MapViewOfFile,
        OpenFileMappingW, PAGE_READWRITE, UnmapViewOfFile,
    };
    use windows::Win32::System::Threading::{WaitOnAddress, WakeByAddressSingle};
    use windows::core::PCWSTR;

    pub(super) struct MappedRegion {
        handle: HANDLE,
        view: MEMORY_MAPPED_VIEW_ADDRESS,
    }

    // SAFETY: SPSC synchronization is governed by cache-line-aligned atomic head/tail cursors
    // inside the mapped shared-memory block.
    unsafe impl Send for MappedRegion {}
    unsafe impl Sync for MappedRegion {}

    impl MappedRegion {
        pub(super) fn create(name: &str, len: usize) -> Result<(Self, bool), ProtoError> {
            let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
            let size_hi = ((len as u64) >> 32) as u32;
            let size_lo = (len as u64 & 0xFFFF_FFFF) as u32;
            unsafe {
                let handle = CreateFileMappingW(
                    INVALID_HANDLE_VALUE,
                    None,
                    PAGE_READWRITE,
                    size_hi,
                    size_lo,
                    PCWSTR(wide.as_ptr()),
                )
                .map_err(|e| ProtoError::Ipc(format!("CreateFileMappingW({name}) failed: {e}")))?;

                let already_existed = windows::Win32::Foundation::GetLastError()
                    == windows::Win32::Foundation::ERROR_ALREADY_EXISTS;

                let view = MapViewOfFile(handle, FILE_MAP_ALL_ACCESS, 0, 0, len);
                if view.Value.is_null() {
                    let _ = CloseHandle(handle);
                    return Err(ProtoError::Ipc(format!("MapViewOfFile({name}) failed")));
                }

                Ok((Self { handle, view }, !already_existed))
            }
        }

        pub(super) fn open(name: &str, len: usize) -> Result<Self, ProtoError> {
            let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
            unsafe {
                let handle = OpenFileMappingW(FILE_MAP_ALL_ACCESS.0, false, PCWSTR(wide.as_ptr()))
                    .map_err(|e| {
                        ProtoError::Ipc(format!("OpenFileMappingW({name}) failed: {e}"))
                    })?;
                let view = MapViewOfFile(handle, FILE_MAP_ALL_ACCESS, 0, 0, len);
                if view.Value.is_null() {
                    let _ = CloseHandle(handle);
                    return Err(ProtoError::Ipc(format!("MapViewOfFile({name}) failed")));
                }
                Ok(Self { handle, view })
            }
        }

        pub(super) fn as_ptr(&self) -> *mut u8 {
            self.view.Value.cast::<u8>()
        }
    }

    impl Drop for MappedRegion {
        fn drop(&mut self) {
            unsafe {
                let _ = UnmapViewOfFile(self.view);
                if !self.handle.is_invalid() {
                    let _ = CloseHandle(self.handle);
                }
            }
        }
    }

    pub(super) fn wait_atomic_u32(atom: &AtomicU32, expected: u32, timeout_ms: u32) {
        let mut cmp = expected;
        unsafe {
            let _ = WaitOnAddress(
                atom as *const AtomicU32 as *const c_void,
                (&mut cmp as *mut u32).cast::<c_void>(),
                std::mem::size_of::<u32>(),
                Some(timeout_ms),
            );
        }
    }

    pub(super) fn wake_atomic_u32(atom: &AtomicU32) {
        unsafe {
            WakeByAddressSingle(atom as *const AtomicU32 as *const c_void);
        }
    }
}

#[cfg(not(windows))]
mod platform {
    use super::*;
    use std::collections::HashMap;
    use std::sync::{Arc, Condvar, Mutex, OnceLock};
    use std::time::Duration;

    #[repr(C, align(64))]
    struct AlignedBlock([u8; 64]);

    // Access is through the same atomic headers as the Windows mapping.
    unsafe impl Sync for SharedSlab {}

    struct SharedSlab {
        data: Box<[std::cell::UnsafeCell<AlignedBlock>]>,
        len: usize,
        notify: Mutex<()>,
        cv: Condvar,
    }

    fn registry() -> &'static Mutex<HashMap<String, Arc<SharedSlab>>> {
        static REG: OnceLock<Mutex<HashMap<String, Arc<SharedSlab>>>> = OnceLock::new();
        REG.get_or_init(|| Mutex::new(HashMap::new()))
    }

    pub(super) struct MappedRegion {
        slab: Arc<SharedSlab>,
    }

    // SAFETY: `SharedSlab` owns heap memory pinned for the `Arc` lifetime and synchronized by
    // cache-line-aligned atomic cursors inside the buffer.
    unsafe impl Send for MappedRegion {}
    unsafe impl Sync for MappedRegion {}

    impl MappedRegion {
        pub(super) fn create(name: &str, len: usize) -> Result<(Self, bool), ProtoError> {
            let mut reg = registry()
                .lock()
                .map_err(|_| ProtoError::Ipc("shm registry poisoned".into()))?;
            if let Some(existing) = reg.get(name) {
                if existing.len < len {
                    return Err(ProtoError::BufferTooSmall {
                        expected: len,
                        actual: existing.len,
                    });
                }
                return Ok((
                    Self {
                        slab: Arc::clone(existing),
                    },
                    false,
                ));
            }
            let slab = Arc::new(SharedSlab {
                data: (0..len.div_ceil(64))
                    .map(|_| std::cell::UnsafeCell::new(AlignedBlock([0; 64])))
                    .collect(),
                len,
                notify: Mutex::new(()),
                cv: Condvar::new(),
            });
            reg.insert(name.to_string(), Arc::clone(&slab));
            Ok((Self { slab }, true))
        }

        pub(super) fn open(name: &str, len: usize) -> Result<Self, ProtoError> {
            let reg = registry()
                .lock()
                .map_err(|_| ProtoError::Ipc("shm registry poisoned".into()))?;
            let slab = reg
                .get(name)
                .ok_or_else(|| ProtoError::Ipc(format!("SHM mapping {name} not found")))?;
            if slab.len < len {
                return Err(ProtoError::BufferTooSmall {
                    expected: len,
                    actual: slab.len,
                });
            }
            Ok(Self {
                slab: Arc::clone(slab),
            })
        }

        pub(super) fn as_ptr(&self) -> *mut u8 {
            self.slab.data.as_ptr() as *mut u8
        }
    }

    pub(super) fn wait_atomic_u32(atom: &AtomicU32, expected: u32, timeout_ms: u32) {
        let start = std::time::Instant::now();
        let limit = Duration::from_millis(timeout_ms as u64);
        while atom.load(Ordering::Acquire) == expected {
            if start.elapsed() >= limit {
                break;
            }
            std::thread::yield_now();
        }
    }

    pub(super) fn wake_atomic_u32(_atom: &AtomicU32) {}
}

/// Zero-copy lock-free SPSC shared-memory ring buffer (`CreateFileMappingW` + `MapViewOfFile` +
/// atomic head/tail + `WaitOnAddress` on Windows).
pub struct ShmRingBuffer {
    region: platform::MappedRegion,
    data_capacity: usize,
}

impl ShmRingBuffer {
    /// Creates or attaches a named SPSC shared-memory ring buffer with `data_capacity` bytes.
    pub fn create(name: &str, data_capacity: usize) -> Result<Self, ProtoError> {
        let cap = data_capacity.max(4096).next_multiple_of(64);
        let total = CONTROL_BYTES
            .checked_add(cap)
            .ok_or_else(|| ProtoError::InvalidDimensions("SHM ring capacity overflow".into()))?;
        let (region, initialized_fresh) = platform::MappedRegion::create(name, total)?;
        let ring = Self {
            region,
            data_capacity: cap,
        };
        if initialized_fresh {
            unsafe {
                std::ptr::write_bytes(ring.region.as_ptr(), 0, CONTROL_BYTES);
                let ctrl = &mut *(ring.region.as_ptr() as *mut ShmRingControl);
                ctrl.magic = SHM_RING_MAGIC;
                ctrl.capacity = cap as u32;
                ctrl.notify_seq = AtomicU32::new(0);
                ctrl.head = AlignedAtomicU64::new(0);
                ctrl.tail = AlignedAtomicU64::new(0);
            }
        }
        Ok(ring)
    }

    /// Opens an existing named SPSC shared-memory ring buffer.
    pub fn open(name: &str, data_capacity: usize) -> Result<Self, ProtoError> {
        let cap = data_capacity.max(4096).next_multiple_of(64);
        let total = CONTROL_BYTES + cap;
        let region = platform::MappedRegion::open(name, total)?;
        let ring = Self {
            region,
            data_capacity: cap,
        };
        let ctrl = ring.control();
        if ctrl.magic != SHM_RING_MAGIC || ctrl.capacity as usize != cap {
            return Err(ProtoError::Ipc(
                "SHM ring header magic/capacity mismatch".into(),
            ));
        }
        Ok(ring)
    }

    fn control(&self) -> &ShmRingControl {
        unsafe { &*(self.region.as_ptr() as *const ShmRingControl) }
    }

    /// Writes bytes directly into the SPSC data ring at `offset` within `data_capacity`.
    fn write_data_bytes(&self, offset: usize, bytes: &[u8]) {
        assert!(offset + bytes.len() <= self.data_capacity);
        // SAFETY: SPSC invariant guarantees only the single producer writes into free offsets
        // `[head .. tail + data_capacity)` prior to advancing `head` with `Release`.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                self.region.as_ptr().add(CONTROL_BYTES + offset),
                bytes.len(),
            );
        }
    }

    fn data_slice(&self) -> &[u8] {
        unsafe {
            std::slice::from_raw_parts(self.region.as_ptr().add(CONTROL_BYTES), self.data_capacity)
        }
    }

    pub fn capacity(&self) -> usize {
        self.data_capacity
    }

    pub fn used_bytes(&self) -> usize {
        let ctrl = self.control();
        let head = ctrl.head.value.load(Ordering::Acquire);
        let tail = ctrl.tail.value.load(Ordering::Acquire);
        head.saturating_sub(tail) as usize
    }

    /// Attempts to enqueue a variable-size frame without blocking.
    /// Returns `Ok(false)` when insufficient free ring capacity remains.
    pub fn try_push(&self, payload: &[u8]) -> Result<bool, ProtoError> {
        let record_len = (SLOT_HEADER_BYTES + payload.len()).next_multiple_of(8);
        if record_len > self.data_capacity / 2 {
            return Err(ProtoError::InvalidDimensions(
                "payload exceeds max single SHM record size (half ring)".into(),
            ));
        }

        let ctrl = self.control();
        let head = ctrl.head.value.load(Ordering::Relaxed);
        let tail = ctrl.tail.value.load(Ordering::Acquire);
        let used = head.saturating_sub(tail) as usize;
        let free = self.data_capacity.saturating_sub(used);

        let write_pos = (head as usize) % self.data_capacity;
        let contiguous_end = self.data_capacity - write_pos;

        let (skip_pad, total_needed) = if contiguous_end < record_len {
            // Write a wrap sentinel at the end of the ring so the consumer skips cleanly to offset 0.
            (contiguous_end, contiguous_end + record_len)
        } else {
            (0, record_len)
        };

        if free < total_needed {
            return Ok(false);
        }

        let write_target = if skip_pad > 0 {
            if skip_pad >= 4 {
                self.write_data_bytes(write_pos, &WRAP_SENTINEL.to_le_bytes());
            }
            0usize
        } else {
            write_pos
        };
        let len_u32 = payload.len() as u32;
        self.write_data_bytes(write_target, &len_u32.to_le_bytes());
        self.write_data_bytes(write_target + 4, &[0u8; 4]);
        self.write_data_bytes(write_target + 8, payload);

        ctrl.head
            .value
            .store(head + total_needed as u64, Ordering::Release);
        ctrl.notify_seq.fetch_add(1, Ordering::Release);
        platform::wake_atomic_u32(&ctrl.notify_seq);
        Ok(true)
    }

    /// Attempts to pop the next framed payload without blocking.
    pub fn try_pop(&self) -> Option<Vec<u8>> {
        let ctrl = self.control();
        loop {
            let tail = ctrl.tail.value.load(Ordering::Relaxed);
            let head = ctrl.head.value.load(Ordering::Acquire);
            if tail >= head {
                return None;
            }
            let read_pos = (tail as usize) % self.data_capacity;
            let contiguous_end = self.data_capacity - read_pos;
            let buf = self.data_slice();

            if contiguous_end < SLOT_HEADER_BYTES {
                ctrl.tail
                    .value
                    .store(tail + contiguous_end as u64, Ordering::Release);
                continue;
            }
            let len_u32 = u32::from_le_bytes([
                buf[read_pos],
                buf[read_pos + 1],
                buf[read_pos + 2],
                buf[read_pos + 3],
            ]);
            if len_u32 == WRAP_SENTINEL {
                ctrl.tail
                    .value
                    .store(tail + contiguous_end as u64, Ordering::Release);
                continue;
            }

            let payload_len = len_u32 as usize;
            let record_len = (SLOT_HEADER_BYTES + payload_len).next_multiple_of(8);
            if read_pos + SLOT_HEADER_BYTES + payload_len > self.data_capacity
                || tail + record_len as u64 > head
            {
                return None;
            }
            let out = buf[read_pos + SLOT_HEADER_BYTES..read_pos + SLOT_HEADER_BYTES + payload_len]
                .to_vec();
            ctrl.tail
                .value
                .store(tail + record_len as u64, Ordering::Release);
            ctrl.notify_seq.fetch_add(1, Ordering::Release);
            platform::wake_atomic_u32(&ctrl.notify_seq);
            return Some(out);
        }
    }

    /// Pops the next frame, waiting via `WaitOnAddress` up to `timeout_ms` if empty.
    pub fn pop_wait(&self, timeout_ms: u32) -> Option<Vec<u8>> {
        if let Some(item) = self.try_pop() {
            return Some(item);
        }
        let seq = self.control().notify_seq.load(Ordering::Acquire);
        platform::wait_atomic_u32(&self.control().notify_seq, seq, timeout_ms);
        self.try_pop()
    }
}

// UIA6 widens compact node flags from a raw byte to a postcard u16.
const ARENA_MAGIC: u32 = 0x5549_4136;
const MAX_ARENA_SLOT_BYTES: usize = 256 * 1024;

#[repr(C)]
struct UiaSlot {
    // Even = committed publication * 2. Odd = a writer owns this slot.
    sequence: AtomicU64,
    hwnd: AtomicU64,
    creation_time_100ns: AtomicU64,
    generation: AtomicU64,
    request_id: AtomicU64,
    capture_epoch_ms: AtomicU64,
    pid: AtomicU32,
    payload_len: AtomicU32,
    // Copying plain bytes concurrently would be a Rust data race even if the
    // sequence check detected the overlap afterwards.
    payload: [AtomicU64; MAX_ARENA_SLOT_BYTES / 8],
}

#[repr(C)]
struct UiaArenaControl {
    magic: AtomicU32,
    active_publication: AtomicU64,
    slots: [UiaSlot; 2],
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct UiaSnapshot {
    /// Changes only with the window identity or serialized nodes. For freshness
    /// check request_id and capture_epoch_ms, even for the same generation.
    pub generation: u64,
    pub hwnd: i64,
    pub pid: u32,
    pub creation_time_100ns: u64,
    pub request_id: u64,
    pub capture_epoch_ms: u64,
    pub nodes: Vec<UiaCompactNode>,
}

pub struct UiaShmArena {
    region: platform::MappedRegion,
}

impl UiaShmArena {
    pub fn create_or_open(name: &str) -> Result<Self, ProtoError> {
        // Fresh page-file mappings and the portable implementation are zeroed.
        let (region, fresh) = platform::MappedRegion::create(name, size_of::<UiaArenaControl>())?;
        let arena = Self { region };
        if fresh {
            arena.control().magic.store(ARENA_MAGIC, Ordering::Release);
        }
        if arena.control().magic.load(Ordering::Acquire) != ARENA_MAGIC {
            return Err(ProtoError::Ipc(
                "UIA arena schema mismatch (expected UIA6)".into(),
            ));
        }
        Ok(arena)
    }

    fn control(&self) -> &UiaArenaControl {
        // SAFETY: the mapping is aligned, zero-initialized and retained by self.
        unsafe { &*self.region.as_ptr().cast::<UiaArenaControl>() }
    }

    pub fn publish_nodes(&self, hwnd: i64, nodes: &[UiaCompactNode]) -> Result<u64, ProtoError> {
        // Diagnostic payloads lack a process identity and cannot authorize input.
        self.publish_snapshot(hwnd, 0, 0, 0, 0, nodes)
    }

    /// The capture time is the start of acquisition, never the later publication time.
    pub fn publish_snapshot(
        &self,
        hwnd: i64,
        pid: u32,
        creation_time_100ns: u64,
        request_id: u64,
        capture_epoch_ms: u64,
        nodes: &[UiaCompactNode],
    ) -> Result<u64, ProtoError> {
        let encoded = postcard::to_allocvec(nodes).map_err(|e| ProtoError::Codec(e.to_string()))?;
        if encoded.len() > MAX_ARENA_SLOT_BYTES {
            return Err(ProtoError::BufferTooSmall {
                expected: encoded.len(),
                actual: MAX_ARENA_SLOT_BYTES,
            });
        }
        let ctrl = self.control();
        let current = ctrl.active_publication.load(Ordering::Acquire);
        let next = current
            .checked_add(1)
            .filter(|n| *n <= u64::MAX / 2)
            .ok_or_else(|| ProtoError::Ipc("UIA publication counter exhausted".into()))?;
        let active = &ctrl.slots[current as usize & 1];
        let previous = active.generation.load(Ordering::Acquire);
        if previous > current || (current != 0 && previous == 0) {
            return Err(ProtoError::Ipc("Invalid UIA content generation".into()));
        }
        let slot = &ctrl.slots[next as usize & 1];
        // Also serialize competing writers. A stale writer cannot reclaim a newer slot.
        slot.sequence
            .compare_exchange(
                current.saturating_sub(1) * 2,
                next * 2 - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .map_err(|_| ProtoError::Ipc("Concurrent UIA publication".into()))?;
        // With the inactive slot claimed, no other publisher can flip the active
        // slot. Compare the complete payload, including order, flags and focus.
        let mut unchanged = current != 0
            && active.hwnd.load(Ordering::Acquire) == hwnd as u64
            && active.pid.load(Ordering::Acquire) == pid
            && active.creation_time_100ns.load(Ordering::Acquire) == creation_time_100ns
            && active.payload_len.load(Ordering::Acquire) as usize == encoded.len();
        slot.hwnd.store(hwnd as u64, Ordering::Release);
        slot.pid.store(pid, Ordering::Release);
        slot.creation_time_100ns
            .store(creation_time_100ns, Ordering::Release);
        slot.request_id.store(request_id, Ordering::Release);
        slot.capture_epoch_ms
            .store(capture_epoch_ms, Ordering::Release);
        slot.payload_len
            .store(encoded.len() as u32, Ordering::Release);
        for (index, chunk) in encoded.chunks(8).enumerate() {
            let mut bytes = [0; 8];
            bytes[..chunk.len()].copy_from_slice(chunk);
            let word = u64::from_le_bytes(bytes);
            unchanged = unchanged && active.payload[index].load(Ordering::Acquire) == word;
            slot.payload[index].store(word, Ordering::Release);
        }
        let generation = previous + u64::from(!unchanged);
        slot.generation.store(generation, Ordering::Release);
        slot.sequence.store(next * 2, Ordering::Release);
        ctrl.active_publication.store(next, Ordering::Release);
        Ok(generation)
    }

    pub fn read_active(&self) -> Result<(u64, i64, Vec<UiaCompactNode>), ProtoError> {
        let snapshot = self.read_snapshot()?;
        Ok((snapshot.generation, snapshot.hwnd, snapshot.nodes))
    }

    /// Copy before decoding. A reader observing any word of an overlapping
    /// publication must also observe the odd or newer sequence on recheck.
    pub fn read_snapshot(&self) -> Result<UiaSnapshot, ProtoError> {
        let ctrl = self.control();
        for _ in 0..4 {
            let publication = ctrl.active_publication.load(Ordering::Acquire);
            if publication == 0 {
                return Ok(UiaSnapshot::default());
            }
            let sequence = publication
                .checked_mul(2)
                .ok_or_else(|| ProtoError::Ipc("Invalid UIA publication".into()))?;
            let slot = &ctrl.slots[publication as usize & 1];
            if slot.sequence.load(Ordering::Acquire) != sequence {
                continue;
            }
            let generation = slot.generation.load(Ordering::Acquire);
            let hwnd = slot.hwnd.load(Ordering::Acquire) as i64;
            let pid = slot.pid.load(Ordering::Acquire);
            let creation_time_100ns = slot.creation_time_100ns.load(Ordering::Acquire);
            let request_id = slot.request_id.load(Ordering::Acquire);
            let capture_epoch_ms = slot.capture_epoch_ms.load(Ordering::Acquire);
            let len = slot.payload_len.load(Ordering::Acquire) as usize;
            if !(1..=MAX_ARENA_SLOT_BYTES).contains(&len)
                || !(1..=publication).contains(&generation)
            {
                continue;
            }
            let mut bytes = Vec::with_capacity(len.next_multiple_of(8));
            for word in &slot.payload[..len.div_ceil(8)] {
                bytes.extend_from_slice(&word.load(Ordering::Acquire).to_le_bytes());
            }
            if slot.sequence.load(Ordering::Acquire) != sequence {
                continue;
            }
            let (nodes, trailing) = postcard::take_from_bytes(&bytes[..len])
                .map_err(|e| ProtoError::Codec(e.to_string()))?;
            if !trailing.is_empty() {
                return Err(ProtoError::Ipc("UIA snapshot length mismatch".into()));
            }
            return Ok(UiaSnapshot {
                generation,
                hwnd,
                pid,
                creation_time_100ns,
                request_id,
                capture_epoch_ms,
                nodes,
            });
        }
        Err(ProtoError::Ipc("UIA snapshot changed during read".into()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::uia_codec::{UiaRole, node_flags};

    #[test]
    fn shm_spsc_ring_wraparound_roundtrip() {
        let name = format!("Local\\SkyStrikeRingTest-{}", std::process::id());
        let writer = ShmRingBuffer::create(&name, 4096).unwrap();
        let reader = ShmRingBuffer::open(&name, 4096).unwrap();

        for i in 0..100u32 {
            let msg = vec![(i & 0xFF) as u8; 512];
            assert!(writer.try_push(&msg).unwrap());
            let popped = reader.try_pop().expect("item must be available");
            assert_eq!(popped, msg);
        }
        assert_eq!(reader.used_bytes(), 0);
    }

    #[test]
    fn rejects_uia5_arena_before_reading_legacy_flags() {
        let name = format!("Local\\SkyStrikeLegacyArena-{}", std::process::id());
        let legacy = UiaShmArena::create_or_open(&name).unwrap();
        legacy.control().magic.store(0x5549_4135, Ordering::Release);
        assert!(matches!(
            UiaShmArena::create_or_open(&name),
            Err(ProtoError::Ipc(message)) if message.contains("schema mismatch")
        ));
        assert_eq!(legacy.control().magic.load(Ordering::Acquire), 0x5549_4135);
    }

    #[test]
    fn uia_shm_arena_double_buffer_swap() {
        let name = format!("Local\\SkyStrikeArenaTest-{}", std::process::id());
        let arena = UiaShmArena::create_or_open(&name).unwrap();
        let nodes = vec![
            UiaCompactNode {
                runtime_id: vec![42, -7, 1],
                id: 1,
                role: UiaRole::Button,
                flags: node_flags::ENABLED,
                bounds: [10, 20, 110, 50],
                name: "Export".into(),
            },
            UiaCompactNode {
                runtime_id: vec![42, -7, 1],
                id: 2,
                role: UiaRole::Edit,
                flags: node_flags::ENABLED | node_flags::FOCUSABLE,
                bounds: [10, 60, 210, 90],
                name: "Query".into(),
            },
        ];

        let gen1 = arena.publish_nodes(0xABCD, &nodes).unwrap();
        assert_eq!(gen1, 1);
        let (read_gen, hwnd, read_nodes) = arena.read_active().unwrap();
        assert_eq!(read_gen, 1);
        assert_eq!(hwnd, 0xABCD);
        assert_eq!(read_nodes, nodes);
    }

    #[test]
    fn identical_captures_refresh_metadata_but_only_content_changes_advance_generation() {
        let arena =
            UiaShmArena::create_or_open(&format!("Local\\Stable-{}", std::process::id())).unwrap();
        let mut node = UiaCompactNode {
            runtime_id: vec![42, 10],
            id: 1,
            role: UiaRole::Button,
            flags: node_flags::ENABLED,
            bounds: [10, 20, 110, 50],
            name: "Export".into(),
        };
        let mut request = 0;
        let mut check = |window: (i64, u32, u64), nodes: &[UiaCompactNode], generation| {
            request += 1;
            let (hwnd, pid, created) = window;
            let time = request * 500;
            assert_eq!(
                arena
                    .publish_snapshot(hwnd, pid, created, request, time, nodes)
                    .unwrap(),
                generation
            );
            let snap = arena.read_snapshot().unwrap();
            assert_eq!(
                (snap.generation, snap.request_id, snap.capture_epoch_ms),
                (generation, request, time)
            );
            assert_eq!(snap.nodes, nodes);
        };
        let window = (12, 5, 6);
        for _ in 0..5 {
            check(window, std::slice::from_ref(&node), 1);
        }
        node.flags |= node_flags::FOCUSED;
        check(window, std::slice::from_ref(&node), 2);
        node.name = "Import".into();
        check(window, std::slice::from_ref(&node), 3);
        node.bounds[0] += 1;
        check(window, std::slice::from_ref(&node), 4);
        node.runtime_id[1] += 1;
        check(window, std::slice::from_ref(&node), 5);
        check(window, &[], 6);
        check((13, 5, 6), &[], 7);
        check((13, 8, 6), &[], 8);
        check((13, 8, 9), &[], 9);
        check((13, 8, 9), &[], 9);
    }

    #[test]
    fn rejects_in_progress_reused_or_invalid_slots() {
        let arena =
            UiaShmArena::create_or_open(&format!("Local\\Torn-{}", std::process::id())).unwrap();
        arena.publish_snapshot(12, 5, 6, 3, 4, &[]).unwrap();
        let slot = &arena.control().slots[1];
        for seq in [3, 6] {
            slot.sequence.store(seq, Ordering::Release);
            assert!(arena.read_snapshot().is_err());
        }
        slot.sequence.store(2, Ordering::Release);
        slot.payload_len.store(2, Ordering::Release);
        assert!(arena.read_snapshot().is_err());
        slot.payload_len.store(u32::MAX, Ordering::Release);
        assert!(arena.read_snapshot().is_err());
    }

    #[test]
    fn repeated_slot_reuse_keeps_all_metadata_with_the_payload() {
        let name = format!("Local\\Race-{}", std::process::id());
        let arena = UiaShmArena::create_or_open(&name).unwrap();
        let reader = UiaShmArena::create_or_open(&name).unwrap();
        let writer = std::thread::spawn(move || {
            for i in 1..=1000 {
                let node = UiaCompactNode {
                    runtime_id: vec![42, -7, 1],
                    id: i as u16,
                    role: UiaRole::Button,
                    flags: 0,
                    bounds: [0; 4],
                    name: format!("{i:0100}"),
                };
                assert_eq!(
                    i,
                    arena
                        .publish_snapshot(
                            -(i as i64),
                            i as u32 + 1,
                            (1 << 48) + i,
                            i + 10,
                            i + 20,
                            &[node]
                        )
                        .unwrap()
                );
            }
        });
        loop {
            if let Ok(s) = reader.read_snapshot() {
                let i = s.generation;
                if i > 0 {
                    assert_eq!(
                        (
                            s.hwnd,
                            s.pid,
                            s.creation_time_100ns,
                            s.request_id,
                            s.capture_epoch_ms
                        ),
                        (-(i as i64), i as u32 + 1, (1 << 48) + i, i + 10, i + 20)
                    );
                    assert_eq!(s.nodes[0].name, format!("{i:0100}"));
                }
            }
            if writer.is_finished() {
                break;
            }
        }
        writer.join().unwrap();
        assert_eq!(reader.read_snapshot().unwrap().generation, 1000);
    }
}
