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
        len: usize,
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

                Ok((Self { handle, view, len }, !already_existed))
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
                Ok(Self { handle, view, len })
            }
        }

        pub(super) fn as_ptr(&self) -> *mut u8 {
            self.view.Value.cast::<u8>()
        }

        pub(super) fn len(&self) -> usize {
            self.len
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

    struct SharedSlab {
        data: Box<[u8]>,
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
                return Ok((
                    Self {
                        slab: Arc::clone(existing),
                    },
                    false,
                ));
            }
            let slab = Arc::new(SharedSlab {
                data: vec![0u8; len].into_boxed_slice(),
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
            if slab.data.len() < len {
                return Err(ProtoError::BufferTooSmall {
                    expected: len,
                    actual: slab.data.len(),
                });
            }
            Ok(Self {
                slab: Arc::clone(slab),
            })
        }

        pub(super) fn as_ptr(&self) -> *mut u8 {
            self.slab.data.as_ptr() as *mut u8
        }

        pub(super) fn len(&self) -> usize {
            self.slab.data.len()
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

    fn data_slice_mut(&self) -> &mut [u8] {
        unsafe {
            std::slice::from_raw_parts_mut(
                self.region.as_ptr().add(CONTROL_BYTES),
                self.data_capacity,
            )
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

        let buf = self.data_slice_mut();
        if skip_pad > 0 {
            if skip_pad >= 4 {
                buf[write_pos..write_pos + 4].copy_from_slice(&WRAP_SENTINEL.to_le_bytes());
            }
            let next_pos = 0usize;
            let len_u32 = payload.len() as u32;
            buf[next_pos..next_pos + 4].copy_from_slice(&len_u32.to_le_bytes());
            buf[next_pos + 4..next_pos + 8].copy_from_slice(&[0u8; 4]);
            buf[next_pos + 8..next_pos + 8 + payload.len()].copy_from_slice(payload);
        } else {
            let len_u32 = payload.len() as u32;
            buf[write_pos..write_pos + 4].copy_from_slice(&len_u32.to_le_bytes());
            buf[write_pos + 4..write_pos + 8].copy_from_slice(&[0u8; 4]);
            buf[write_pos + 8..write_pos + 8 + payload.len()].copy_from_slice(payload);
        }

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

/// Shared double-buffered UIA Graph Arena header (`A <-> B` atomic pointer swap).
const ARENA_MAGIC: u32 = 0x5549_4132; // "UIA2"
const MAX_ARENA_SLOT_BYTES: usize = 256 * 1024;

#[repr(C)]
struct UiaArenaControl {
    magic: u32,
    active_slot: AtomicU32,
    generation: AtomicU64,
    hwnd: AtomicU64,
    slot_len: [AtomicU32; 2],
}

const ARENA_CTRL_BYTES: usize = std::mem::size_of::<UiaArenaControl>();

/// Double-buffered Shared-Memory UIA Graph Arena (`~0.05 ms` post-speech RAM read).
pub struct UiaShmArena {
    region: platform::MappedRegion,
}

impl UiaShmArena {
    /// Creates or opens a named UIA shared-memory double buffer (`~512 KiB`).
    pub fn create_or_open(name: &str) -> Result<Self, ProtoError> {
        let total = ARENA_CTRL_BYTES + MAX_ARENA_SLOT_BYTES * 2;
        let (region, fresh) = platform::MappedRegion::create(name, total)?;
        if fresh {
            unsafe {
                std::ptr::write_bytes(region.as_ptr(), 0, ARENA_CTRL_BYTES);
                let ctrl = &mut *(region.as_ptr() as *mut UiaArenaControl);
                ctrl.magic = ARENA_MAGIC;
                ctrl.active_slot = AtomicU32::new(0);
                ctrl.generation = AtomicU64::new(0);
                ctrl.hwnd = AtomicU64::new(0);
                ctrl.slot_len = [AtomicU32::new(0), AtomicU32::new(0)];
            }
        }
        let arena = Self { region };
        if arena.control().magic != ARENA_MAGIC {
            return Err(ProtoError::Ipc("UiaShmArena magic mismatch".into()));
        }
        Ok(arena)
    }

    fn control(&self) -> &UiaArenaControl {
        unsafe { &*(self.region.as_ptr() as *const UiaArenaControl) }
    }

    fn slot_ptr(&self, idx: usize) -> *mut u8 {
        unsafe {
            self.region
                .as_ptr()
                .add(ARENA_CTRL_BYTES + idx * MAX_ARENA_SLOT_BYTES)
        }
    }

    /// Writes `nodes` into the inactive SHM slot, then atomically flips `active_slot`.
    pub fn publish_nodes(&self, hwnd: i64, nodes: &[UiaCompactNode]) -> Result<u64, ProtoError> {
        let encoded = postcard::to_allocvec(nodes).map_err(|e| ProtoError::Codec(e.to_string()))?;
        if encoded.len() > MAX_ARENA_SLOT_BYTES {
            return Err(ProtoError::BufferTooSmall {
                expected: encoded.len(),
                actual: MAX_ARENA_SLOT_BYTES,
            });
        }
        let ctrl = self.control();
        let active = ctrl.active_slot.load(Ordering::Acquire) as usize & 1;
        let back = 1 - active;
        unsafe {
            std::ptr::copy_nonoverlapping(encoded.as_ptr(), self.slot_ptr(back), encoded.len());
        }
        ctrl.slot_len[back].store(encoded.len() as u32, Ordering::Release);
        ctrl.hwnd.store(hwnd as u64, Ordering::Release);
        let next_gen = ctrl.generation.fetch_add(1, Ordering::AcqRel) + 1;
        ctrl.active_slot.store(back as u32, Ordering::Release);
        Ok(next_gen)
    }

    /// Reads the currently active UIA graph arena snapshot (`(generation, hwnd, nodes)`).
    pub fn read_active(&self) -> Result<(u64, i64, Vec<UiaCompactNode>), ProtoError> {
        let ctrl = self.control();
        let active = ctrl.active_slot.load(Ordering::Acquire) as usize & 1;
        let generation = ctrl.generation.load(Ordering::Acquire);
        let hwnd = ctrl.hwnd.load(Ordering::Acquire) as i64;
        let len =
            (ctrl.slot_len[active].load(Ordering::Acquire) as usize).min(MAX_ARENA_SLOT_BYTES);
        if len == 0 {
            return Ok((generation, hwnd, Vec::new()));
        }
        let slice = unsafe { std::slice::from_raw_parts(self.slot_ptr(active), len) };
        let nodes: Vec<UiaCompactNode> =
            postcard::from_bytes(slice).map_err(|e| ProtoError::Codec(e.to_string()))?;
        Ok((generation, hwnd, nodes))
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
    fn uia_shm_arena_double_buffer_swap() {
        let name = format!("Local\\SkyStrikeArenaTest-{}", std::process::id());
        let arena = UiaShmArena::create_or_open(&name).unwrap();
        let nodes = vec![
            UiaCompactNode {
                id: 1,
                role: UiaRole::Button,
                flags: node_flags::ENABLED,
                bounds: [10, 20, 110, 50],
                name: "Export".into(),
            },
            UiaCompactNode {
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
}
