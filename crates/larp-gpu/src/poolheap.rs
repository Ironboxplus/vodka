//! The title's alias pool on the host: its resources' host copies share
//! memory where the title has them share physical pages.
//!
//! The title's render targets, the other textures its passes write and its
//! pass-lifetime buffers lie in one reservation, the alias pool, whose
//! address pages show few physical pages: resources whose passes do not
//! overlap are given the same pages.
//! A drive as a Series S had 1,739 MiB of addresses over 360 MiB of pages.
//! A host copy of memory of its own for each resource holds what the
//! addresses come to, not what the pages do: 1,072 MiB for the 530
//! resources used in one run, 1,645 for all 644.
//!
//! Here the pool's resources are placed in one heap, and two of them
//! overlap in it only if the title has them share a physical page. That
//! restriction is what makes the title's own records enough: the title
//! takes a resource into use by a barrier from the undefined layout, with
//! the discard flag or a clear behind it for a texture, and at that barrier
//! puts every resource that shares a page with it back to undefined
//! (`crate::barriers` passes them unchanged), which is what D3D12 asks of
//! resources that share memory. Two resources the title does not have
//! share get no such barriers between them, however far apart their passes
//! are, so they never overlap here. The title's pages cannot be followed
//! page by page: it gives a resource pages that are not next to each
//! other, and a placed resource is one range of its heap. So the layer
//! packs them itself under the restriction, which came to 387 MiB for
//! those 530 resources and 476 for the 644.
//!
//! **The members** are the title's objects at addresses in the pool
//! ([`member`], at `crate::resource` `create_at_address`; [`gone`] at their
//! end). The title places the pool and creates every object of it before
//! any is used, at start-up and again at a frame reset, where it frees the
//! reservation and takes a new one.
//!
//! **The layout** of a reservation is made at the first host copy asked
//! for in it ([`texture`], [`buffer`]): each member's size and alignment
//! from the device, the physical pages under it from `larp_hle`
//! (`crate::regions::pool_pages`), the members packed largest first at the
//! lowest offset where everything they would overlap shares a page with
//! them, and a heap of what that comes to. A host whose heaps hold one kind
//! of resource gets a heap for targets, one for other textures and one for
//! buffers. A member made after the layout, or whose description is not
//! the one laid out, gets memory of its own as before (counted).
//!
//! A placed resource holds its heap (private data), so a layout whose
//! reservation the title freed is dropped here and its heap goes with the
//! last resource in it.
//!
//! Sharing is for a card that has no room for a host copy each
//! (`crate::cardmem::share_pool`); with room, nothing here is used.
//!
//! Lock order: [`STATE`] is taken under a texture's own lock
//! (`crate::resource` `hosted`); a buffer's copy asks for its place with no
//! lock of `crate::shadow`'s held. Under it only the reservations' lock
//! (`crate::regions`) is taken, and `larp_hle`'s table of pages is
//! asked without waiting for it. A place is fixed per member and nothing
//! is reserved by asking: a copy made and let go unused (another thread's
//! was stored first) leaves nothing behind.

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::{
    D3D12_FEATURE_D3D12_OPTIONS, D3D12_FEATURE_DATA_D3D12_OPTIONS, D3D12_HEAP_DESC, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES, D3D12_HEAP_FLAG_NONE,
    D3D12_HEAP_FLAGS, D3D12_HEAP_PROPERTIES, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESIDENCY_PRIORITY_HIGH, D3D12_RESIDENCY_PRIORITY_MINIMUM,
    D3D12_RESOURCE_DESC,
    D3D12_RESOURCE_DIMENSION_BUFFER, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    D3D12_RESOURCE_HEAP_TIER_2, ID3D12Device1, ID3D12Heap, ID3D12Object, ID3D12Pageable, ID3D12Resource,
};
use windows::core::Interface;

const PAGE: usize = 64 << 10;

/// A title object at an address of the pool.
struct Member {
    /// The object (several may be made at one address; the last is the
    /// member).
    object: usize,
    /// The end of its title memory.
    end: usize,
    /// Its host copy's description (a buffer's: its bytes on 64 KiB), and
    /// the formats a texture's host copy is made castable to
    /// (`crate::formatviews::casts_for`).
    desc: D3D12_RESOURCE_DESC,
    casts: Box<[u32]>,
}

/// Where a member's host copy lies.
struct Place {
    heap: usize,
    offset: u64,
    desc: D3D12_RESOURCE_DESC,
}

/// A reservation's layout.
struct Layout {
    range: (usize, usize),
    /// Which placement of the pool it is of
    /// (`crate::regions::pool_placements`).
    placement: u64,
    heaps: Vec<ID3D12Heap>,
    places: HashMap<usize, Place>,
}

#[derive(Default)]
struct State {
    /// By address.
    members: BTreeMap<usize, Member>,
    layouts: Vec<Layout>,
    /// Reservations (with their placement) no heap could be made for: not
    /// tried again.
    refused: Vec<(usize, usize, u64)>,
}
// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for State {}

static STATE: Mutex<Option<State>> = Mutex::new(None);

fn state() -> std::sync::MutexGuard<'static, Option<State>> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

// Since the start.
const LAID_OUT: usize = 0;
const PLACED_TEXTURES: usize = 1;
const PLACED_BUFFERS: usize = 2;
/// A host copy asked for at a pool address that the layout does not have
/// (made after it), and one whose description is not the one laid out.
const LATE: usize = 3;
const UNLIKE: usize = 4;
/// The pages could not be asked without waiting; a heap was refused; a
/// placement was refused (the caller then makes the copy on its own).
const BUSY: usize = 5;
const NO_HEAP: usize = 6;
const REFUSED: usize = 7;
const COUNTS: usize = 8;
static COUNT: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];
/// Of the layout made last: members, the bytes of a host copy each, the
/// heaps' bytes.
static LAST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// The title made `object`, of host description `desc`, at `[address,
/// end)` (a buffer's: its bytes on 64 KiB): a member, if the address is in
/// the pool.
/// `casts`: the formats a texture's host copy is made castable to.
pub(crate) fn member(object: usize, address: usize, end: usize, desc: D3D12_RESOURCE_DESC, casts: Box<[u32]>) {
    if crate::regions::pool_range_of(address).is_none() {
        return;
    }
    state().get_or_insert_with(State::default).members.insert(address, Member { object, end, desc, casts });
}

/// `object` at `address` ended.
pub(crate) fn gone(object: usize, address: usize) {
    let mut g = state();
    let Some(s) = g.as_mut() else { return };
    if s.members.get(&address).is_some_and(|m| m.object == object) {
        s.members.remove(&address);
    }
}

/// Where the host copy of the texture at `address`, of host description
/// `desc`, is placed: the heap and the offset. `None`: it is made with
/// memory of its own.
pub(crate) fn texture(address: usize, desc: &D3D12_RESOURCE_DESC) -> Option<(ID3D12Heap, u64)> {
    let found = place(address, desc);
    if found.is_some() {
        COUNT[PLACED_TEXTURES].fetch_add(1, Relaxed);
    }
    found
}

/// As [`texture`], for the host copy of the buffer at `address` of `size`
/// bytes (on 64 KiB).
pub(crate) fn buffer(address: usize, size: u64) -> Option<(ID3D12Heap, u64)> {
    let found = place(address, &buffer_desc(size));
    if found.is_some() {
        COUNT[PLACED_BUFFERS].fetch_add(1, Relaxed);
    }
    found
}

/// A placement the host refused: the caller made the copy on its own.
pub(crate) fn refused() {
    COUNT[REFUSED].fetch_add(1, Relaxed);
}

/// `resource`, placed in `heap`, holds it until the host destroys it.
/// `false` where it cannot be made to (said once): the caller lets the
/// resource go and makes the copy on its own.
pub(crate) fn hold(resource: &ID3D12Resource, heap: &ID3D12Heap) -> bool {
    // {8E0B2F64-6C1D-4E57-9A33-51D0C7A4E2B9}
    const KEY: windows::core::GUID = windows::core::GUID::from_u128(0x8e0b2f64_6c1d_4e57_9a33_51d0c7a4e2b9);
    // SAFETY: a plain call on a live object; the host takes a reference of
    // its own to the heap and releases it when it destroys the resource.
    match unsafe { resource.SetPrivateDataInterface(&KEY, heap) } {
        Ok(()) => {
            track(resource, heap);
            true
        }
        Err(e) => {
            static SAID: std::sync::Once = std::sync::Once::new();
            SAID.call_once(|| tracing::warn!(error = %e, "alias pool: a resource placed in its heap could not be made to hold the heap: made on its own (said once)"));
            false
        }
    }
}

/// A heap a frame reset left behind ([`left_behind`]), until the host
/// destroys it. Identified by unique monotonic `heap_id` (not raw COM pointer)
/// so COM address reuse cannot ABA-match a newly created heap.
struct Left {
    heap_id: u64,
    at: std::time::Instant,
    /// The last submission started when it was left behind, and how many
    /// of [`LET_GO_AFTER`] were done.
    started: u64,
    let_go: usize,
}

static LEFT: Mutex<Vec<Left>> = Mutex::new(Vec::new());
/// The host copies placed in a layout's heap that the host has not
/// destroyed, by a number each: `(heap_id, resource_raw)` (keys only: never
/// dereferenced).
static ALIVE: Mutex<Option<HashMap<u64, (u64, usize)>>> = Mutex::new(None);
/// The layouts' heaps the host has not destroyed: by unique `heap_id` -> `(raw, bytes)`,
/// plus a reverse lookup `raw -> heap_id` for live heaps so `track()` only tracks
/// alias-pool heaps (ignoring `ownedslab` heaps that reuse `poolheap::hold`).
static HEAPS_ALIVE: Mutex<Option<(HashMap<u64, (usize, u64)>, HashMap<usize, u64>)>> = Mutex::new(None);
static NEXT: AtomicU64 = AtomicU64::new(1);

/// True if a live tracked copy with COM address `raw` still belongs to alias-pool
/// heap `heap_id`. Called by `HostHeap::unmake_showing` while holding `kept[index]`'s
/// lock (so `raw` cannot die or be recycled during this check), closing raw-pointer ABA.
pub(crate) fn still_alive_on_heap(heap_id: u64, raw: usize) -> bool {
    ALIVE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|a| a.values().any(|&(hid, r)| hid == heap_id && r == raw))
}

/// When the host slots that still show a host copy in a heap left behind
/// are made null ([`let_go`]), in seconds after: once the lists recorded
/// before the frame reset have run, and again for what was made of a
/// record in between.
const LET_GO_AFTER: [u64; 6] = [2, 6, 12, 30, 60, 120];

/// `LARP_ALIAS_LET_GO=0` leaves the slots as they are.
fn let_go_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::enabled_by_default("LARP_ALIAS_LET_GO"))
}

/// Once a second (`crate::hostmem` `second`). The heaps a frame reset left
/// behind hold nothing the title has: every object of the layout was ended,
/// and what keeps a host copy, and through it the heap, is a host
/// descriptor slot that showed it and that the title neither freed nor
/// wrote again (`crate::descriptor::host` `HostHeap::kept` holds what a slot
/// shows, so that a shader's read of a slot the title left finds memory).
/// [`LET_GO_AFTER`] seconds after the reset, with every submission started
/// by then finished, those slots are made null
/// (`crate::descriptor::unmake_showing`): the host copies go, and the heap
/// with the last of them. A read of such a slot then finds zeros where it
/// found a target of the size before.
pub(crate) fn second() {
    if !let_go_enabled() {
        return;
    }
    let finished = crate::host::finished();
    let due: Vec<(u64, u64)> = {
        let mut left = LEFT.lock().unwrap_or_else(|e| e.into_inner());
        let mut due = Vec::new();
        for l in left.iter_mut() {
            if let Some(&after) = LET_GO_AFTER.get(l.let_go)
                && l.at.elapsed().as_secs() >= after
                && finished >= l.started
            {
                l.let_go += 1;
                due.push((l.heap_id, after));
            }
        }
        due
    };
    for (heap_id, after) in due {
        // Collected and the lock let go first: a copy that goes below takes
        // itself out of `ALIVE` (`Tracked::release`). `HostHeap::unmake_showing`
        // re-verifies each candidate via `still_alive_on_heap(heap_id, raw)`
        // while holding `kept[index]` to prevent COM pointer reuse ABA.
        let resources: std::collections::HashSet<usize> = ALIVE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .map_or_else(Default::default, |a| a.values().filter(|k| k.0 == heap_id).map(|k| k.1).collect());
        if resources.is_empty() {
            continue;
        }
        let slots = crate::descriptor::unmake_showing(heap_id, &resources);
        if slots > 0 {
            tracing::info!(
                "alias pool: {after} s after the title placed the pool anew a heap left behind still held {} host copies: {slots} \
                 host slots that showed one were made null (LARP_ALIAS_LET_GO=0 leaves them)",
                resources.len()
            );
        }
    }
}

/// Private data of a placed host copy or of a layout's heap, whose last
/// release, the host's when it destroys the object, takes it out of
/// [`ALIVE`] or [`HEAPS_ALIVE`]: a minimal COM object, as `crate::hostmem`'s
/// tag.
#[repr(C)]
struct Tracked {
    methods: &'static TrackedMethods,
    refs: std::sync::atomic::AtomicU32,
    id: u64,
    heap: bool,
}

#[repr(C)]
struct TrackedMethods {
    query: unsafe extern "system" fn(*mut std::ffi::c_void, *const windows::core::GUID, *mut *mut std::ffi::c_void) -> windows::core::HRESULT,
    add_ref: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32,
    release: unsafe extern "system" fn(*mut std::ffi::c_void) -> u32,
}

static TRACKED: TrackedMethods = TrackedMethods { query: Tracked::query, add_ref: Tracked::add_ref, release: Tracked::release };

impl Tracked {
    unsafe extern "system" fn query(
        this: *mut std::ffi::c_void,
        iid: *const windows::core::GUID,
        out: *mut *mut std::ffi::c_void,
    ) -> windows::core::HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller's pointers; `this` is a live `Tracked`.
        unsafe {
            if !iid.is_null() && *iid == windows::core::IUnknown::IID {
                Tracked::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut std::ffi::c_void) -> u32 {
        // SAFETY: a live `Tracked`.
        unsafe { &*this.cast::<Tracked>() }.refs.fetch_add(1, Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut std::ffi::c_void) -> u32 {
        // SAFETY: a live `Tracked`.
        let left = unsafe { &*this.cast::<Tracked>() }.refs.fetch_sub(1, std::sync::atomic::Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `attach`.
            let tracked = unsafe { Box::from_raw(this.cast::<Tracked>()) };
            if tracked.heap {
                let gone = HEAPS_ALIVE.lock().unwrap_or_else(|e| e.into_inner()).as_mut().and_then(|(by_id, by_ptr)| {
                    let removed = by_id.remove(&tracked.id);
                    if let Some((raw, _)) = removed
                        && by_ptr.get(&raw) == Some(&tracked.id)
                    {
                        by_ptr.remove(&raw);
                    }
                    removed
                });
                if let Some((_raw, bytes)) = gone {
                    let was_left = {
                        let mut left = LEFT.lock().unwrap_or_else(|e| e.into_inner());
                        left.iter().position(|l| l.heap_id == tracked.id).map(|i| left.swap_remove(i))
                    };
                    if let Some(l) = was_left {
                        tracing::info!(
                            "alias pool: a heap left behind, {} MB, went back to the system {:.0} s after the title placed the pool anew",
                            bytes >> 20,
                            l.at.elapsed().as_secs_f32()
                        );
                    }
                }
            } else if let Some(alive) = ALIVE.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                alive.remove(&tracked.id);
            }
        }
        left
    }
}

/// Gives `object` a [`Tracked`] of number `id` as private data. Returns `true`
/// if attachment succeeded.
fn attach(object: &ID3D12Object, id: u64, heap: bool) -> bool {
    // {5C1A7D0E-93B4-4F2A-8D61-2E7B40C9A3F5}
    const KEY: windows::core::GUID = windows::core::GUID::from_u128(0x5c1a7d0e_93b4_4f2a_8d61_2e7b40c9a3f5);
    let tracked = Box::into_raw(Box::new(Tracked { methods: &TRACKED, refs: std::sync::atomic::AtomicU32::new(1), id, heap }));
    // SAFETY: a COM object of ours, its first field its method table; the
    // `IUnknown` made here owns the reference it was made with.
    let unknown = unsafe { windows::core::IUnknown::from_raw(tracked.cast()) };
    // SAFETY: a plain call on a live object; the host takes a reference of
    // its own and releases it when it destroys the object. On a refusal
    // `unknown` goes here and takes the entry out again.
    unsafe { object.SetPrivateDataInterface(&KEY, &unknown) }.is_ok()
}

/// `resource`, a host copy placed in `heap`, is in [`ALIVE`] until the host
/// destroys it — only when `heap` is a tracked alias-pool heap (ignoring
/// `ownedslab` heaps that reuse `poolheap::hold`).
fn track(resource: &ID3D12Resource, heap: &ID3D12Heap) {
    let Some(heap_id) = HEAPS_ALIVE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .and_then(|(_, by_ptr)| by_ptr.get(&(heap.as_raw() as usize)).copied())
    else {
        return;
    };
    let Ok(object) = resource.cast::<ID3D12Object>() else {
        return;
    };
    let id = NEXT.fetch_add(1, Relaxed);
    ALIVE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .get_or_insert_with(HashMap::new)
        .insert(id, (heap_id, resource.as_raw() as usize));
    let _ = attach(&object, id, false);
}

/// `heap`, a layout's, is in [`HEAPS_ALIVE`] until the host destroys it.
fn track_heap(heap: &ID3D12Heap, bytes: u64) {
    let Ok(object) = heap.cast::<ID3D12Object>() else {
        return;
    };
    let id = NEXT.fetch_add(1, Relaxed);
    let raw = heap.as_raw() as usize;
    {
        let mut g = HEAPS_ALIVE.lock().unwrap_or_else(|e| e.into_inner());
        let (by_id, by_ptr) = g.get_or_insert_with(|| (HashMap::new(), HashMap::new()));
        by_id.insert(id, (raw, bytes));
        by_ptr.insert(raw, id);
    }
    let _ = attach(&object, id, true);
}

/// The heaps of `layouts`, which the title's frame reset left behind (a
/// change of the upscaler's mode or of the resolution in the world makes
/// one), are put at the lowest residency priority. A heap lives until the
/// last host copy placed in it is destroyed, and some outlive the reset: a
/// run that changed the upscaler's mode held 1,438 MB of the old pool beside
/// 1,622 MB of the new one. Made at HIGH ([`lay_out`]), such a heap stayed
/// on the card and the system moved what the frame does use to the PC's
/// memory instead: a frame a second, with no way back. At MINIMUM it is the
/// first thing the system moves off the card; [`second`] then lets go of
/// what holds it.
fn left_behind(layouts: &[Layout]) {
    let heaps: Vec<&ID3D12Heap> = layouts.iter().flat_map(|l| &l.heaps).collect();
    if heaps.is_empty() {
        return;
    }
    let dev1 = crate::host::host().and_then(|h| h.device.cast::<ID3D12Device1>().ok());
    let (at, started) = (std::time::Instant::now(), crate::host::started());
    let (mut all, mut lowered) = (0, 0);
    for heap in &heaps {
        // SAFETY: a plain query of a live heap.
        let bytes = unsafe { heap.GetDesc() }.SizeInBytes;
        all += bytes;
        if let Some(dev1) = &dev1
            && let Ok(pageable) = heap.cast::<ID3D12Pageable>()
        {
            let objects = [Some(pageable)];
            let priorities = [D3D12_RESIDENCY_PRIORITY_MINIMUM];
            // SAFETY: one live heap and its one priority.
            if unsafe { dev1.SetResidencyPriority(1, objects.as_ptr(), priorities.as_ptr()) }.is_ok() {
                lowered += 1;
            }
        }
        if let Some(heap_id) = HEAPS_ALIVE
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .and_then(|(_, by_ptr)| by_ptr.get(&(heap.as_raw() as usize)).copied())
        {
            LEFT.lock().unwrap_or_else(|e| e.into_inner()).push(Left { heap_id, at, started, let_go: 0 });
        }
    }
    tracing::info!(
        "alias pool: the title placed the pool anew: {} heap(s) of the layout before, {} MB, stay until the last host copy in them \
         goes; {lowered} put at the lowest residency priority",
        heaps.len(),
        all >> 20
    );
}

/// The description of a host buffer of `size` bytes, as
/// `Host::uav_buffer_from` makes it.
pub(crate) fn buffer_desc(size: u64) -> D3D12_RESOURCE_DESC {
    use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_TEXTURE_LAYOUT_ROW_MAJOR};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    }
}

fn same(a: &D3D12_RESOURCE_DESC, b: &D3D12_RESOURCE_DESC) -> bool {
    (a.Dimension, a.Width, a.Height, a.DepthOrArraySize, a.MipLevels, a.Format, a.SampleDesc.Count, a.SampleDesc.Quality, a.Flags)
        == (b.Dimension, b.Width, b.Height, b.DepthOrArraySize, b.MipLevels, b.Format, b.SampleDesc.Count, b.SampleDesc.Quality, b.Flags)
}

fn place(address: usize, desc: &D3D12_RESOURCE_DESC) -> Option<(ID3D12Heap, u64)> {
    let range = crate::regions::pool_range_of(address)?;
    if !crate::cardmem::share_pool() {
        return None;
    }
    let placement = crate::regions::pool_placements();
    let mut g = state();
    let s = g.as_mut()?;
    if !s.layouts.iter().any(|l| l.range == range && l.placement == placement) {
        // The layouts of placements before this one go, and of reservations
        // the title freed: their heaps stay with what is still placed in
        // them.
        let live = crate::regions::pool_ranges();
        let (kept, left): (Vec<Layout>, Vec<Layout>) =
            std::mem::take(&mut s.layouts).into_iter().partition(|l| l.placement == placement && live.contains(&l.range));
        s.layouts = kept;
        left_behind(&left);
        s.refused.retain(|r| r.2 == placement && live.contains(&(r.0, r.1)));
        if s.refused.contains(&(range.0, range.1, placement)) {
            return None;
        }
        match lay_out(&s.members, range, placement) {
            Ok(layout) => s.layouts.push(layout),
            Err(Why::Busy) => {
                COUNT[BUSY].fetch_add(1, Relaxed);
                return None;
            }
            Err(Why::NoHeap) => {
                COUNT[NO_HEAP].fetch_add(1, Relaxed);
                s.refused.push((range.0, range.1, placement));
                return None;
            }
        }
    }
    let layout = s.layouts.iter().find(|l| l.range == range && l.placement == placement)?;
    let Some(place) = layout.places.get(&address) else {
        COUNT[LATE].fetch_add(1, Relaxed);
        return None;
    };
    if !same(&place.desc, desc) {
        COUNT[UNLIKE].fetch_add(1, Relaxed);
        return None;
    }
    Some((layout.heaps[place.heap].clone(), place.offset))
}

enum Why {
    Busy,
    NoHeap,
}

/// Which heap a resource of `desc` goes in on a host whose heaps hold one
/// kind: targets, other textures, buffers.
fn kind(desc: &D3D12_RESOURCE_DESC) -> usize {
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        2
    } else if (desc.Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)).0 != 0 {
        0
    } else {
        1
    }
}

/// The layout of reservation `range`, the pool's `placement`th, for
/// `members` (module comment).
fn lay_out(members: &BTreeMap<usize, Member>, range: (usize, usize), placement: u64) -> Result<Layout, Why> {
    let host = crate::host::host().ok_or(Why::NoHeap)?;
    let pages = crate::regions::pool_pages(range.0, range.1).ok_or(Why::Busy)?;
    // (The pages come in address order.)
    let under = |from: usize, to: usize| {
        let first = pages.partition_point(|p| p.0 < from & !(PAGE - 1));
        pages[first..].iter().take_while(move |p| p.0 < to).map(|p| p.1)
    };
    struct One {
        address: usize,
        desc: D3D12_RESOURCE_DESC,
        size: u64,
        alignment: u64,
        heap: usize,
        /// Console byte span and per-page sub-ranges (`larpcity/larp#1816`).
        bytes: u64,
        spans: Vec<([usize; 2], usize, usize)>,
    }
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: a plain query into a structure of the size given.
    let one_heap = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS,
            (&raw mut options).cast(),
            size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS>() as u32,
        )
    }
    .is_ok()
        && options.ResourceHeapTier.0 >= D3D12_RESOURCE_HEAP_TIER_2.0;
    let mut ones: Vec<One> = Vec::new();
    let mut by_page: HashMap<[usize; 2], Vec<usize>> = HashMap::new();
    for (&address, m) in members.range(range.0..range.1) {
        // One the title gave no pages has no memory of the pool's.
        let mut any = false;
        for page in under(address, m.end) {
            by_page.entry(page).or_default().push(ones.len());
            any = true;
        }
        if !any {
            continue;
        }
        let (size, alignment) = if m.desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            (m.desc.Width.next_multiple_of(PAGE as u64), PAGE as u64)
        } else {
            // SAFETY: a plain query on a live device.
            let info = unsafe { host.device.GetResourceAllocationInfo(0, &[m.desc]) };
            if info.SizeInBytes == u64::MAX || info.Alignment == 0 {
                by_page.values_mut().for_each(|v| v.retain(|&i| i != ones.len()));
                continue;
            }
            // What it takes made castable, where the host says: no less
            // than that.
            let castable = castable_info(host, &m.desc, &m.casts);
            (
                info.SizeInBytes.max(castable.map_or(0, |c| c.0)),
                info.Alignment.max(castable.map_or(0, |c| c.1)).max(PAGE as u64),
            )
        };
        let first = pages.partition_point(|p| p.0 < address & !(PAGE - 1));
        let spans = pages[first..]
            .iter()
            .take_while(|p| p.0 < m.end)
            .map(|p| (p.1, address.max(p.0) - p.0, m.end.min(p.0 + PAGE) - p.0))
            .collect();
        ones.push(One {
            address,
            desc: m.desc,
            size,
            alignment,
            heap: if one_heap { 0 } else { kind(&m.desc) },
            bytes: (m.end - address) as u64,
            spans,
        });
    }
    let mut shares: Vec<Vec<bool>> = vec![vec![false; ones.len()]; ones.len()];
    for there in by_page.values() {
        for &i in there {
            for &j in there {
                shares[i][j] = i != j;
            }
        }
    }
    // Issue #215 / larpcity #1816 (hasmangreg, ivorycrayon): two alias-pool members
    // that share a console physical page usually overlap on only part of their bytes,
    // and the title reads retained bytes from the non-overlapping part even across an
    // UNDEFINED barrier. Allowing arbitrary host overlap overwrote those bytes and
    // produced bright red/blue/purple outlines along water edges and silhouettes over
    // water. Limit host overlap to each pair's common console bytes scaled to host size.
    //
    // The limit bounds how many host bytes two members overlap by, not which:
    // a host copy's byte order is the host's own (`GetResourceAllocationInfo`
    // gives a size, not a mapping), so the overlapped host bytes may hold texels
    // whose console bytes the other member never touches (issue #322).
    // `LARP_ALIAS_OVERLAP_LIMIT=strict` lets two members overlap on the host
    // only where the title backs both with exactly the same bytes, so neither
    // holds console bytes the other never shares, at a cost in memory. (A write
    // to part of one can still land on other texels of the other where their
    // host descriptions differ.)
    let mode = alias_overlap_mode();
    let spans: Vec<&[([usize; 2], usize, usize)]> = ones.iter().map(|o| o.spans.as_slice()).collect();
    let common = if mode == OverlapMode::Limit { common_bytes(&spans) } else { Vec::new() };
    let backing = if mode == OverlapMode::Strict { backing_groups(&spans) } else { Vec::new() };
    let allow = |i: usize, j: usize, overlap: u64| -> bool {
        shares[i][j]
            && may_overlap(
                mode,
                overlap,
                common.get(i).map_or(0, |c| c[j]),
                (ones[i].bytes, ones[i].size, backing.get(i).copied().flatten()),
                (ones[j].bytes, ones[j].size, backing.get(j).copied().flatten()),
            )
    };
    let heaps_n = if one_heap { 1 } else { 3 };
    let slots: Vec<Slot> =
        ones.iter().map(|o| Slot { size: o.size, alignment: o.alignment, heap: o.heap, address: o.address }).collect();
    let (offsets, placed) = pack(&slots, heaps_n, allow);
    let flags: [D3D12_HEAP_FLAGS; 3] = if one_heap {
        [D3D12_HEAP_FLAG_NONE; 3]
    } else {
        [D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS]
    };
    let mut heaps: Vec<ID3D12Heap> = Vec::new();
    let mut held = 0u64;
    for (n, there) in placed.iter().enumerate() {
        let top = there.iter().map(|p| p.1).max().unwrap_or(0).max(PAGE as u64).next_multiple_of(PAGE as u64);
        let alignment = there.iter().map(|p| ones[p.2].alignment).max().unwrap_or(PAGE as u64);
        let desc = D3D12_HEAP_DESC {
            SizeInBytes: top.next_multiple_of(alignment),
            Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Alignment: alignment,
            Flags: flags[n],
        };
        let mut heap: Option<ID3D12Heap> = None;
        // SAFETY: plain creation.
        let made = unsafe { host.device.CreateHeap(&desc, &mut heap) };
        let Some(heap) = made.as_ref().ok().and(heap) else {
            tracing::warn!(
                error = ?made.err(),
                bytes = desc.SizeInBytes,
                "alias pool: no heap for its host copies: each gets memory of its own"
            );
            return Err(Why::NoHeap);
        };
        crate::hostmem::heap(crate::hostmem::Pool::AliasPool, &heap);
        track_heap(&heap, desc.SizeInBytes);
        crate::host::name(&heap, || format!("the alias pool {:#x}+{:#x}, heap {n}", range.0, range.1 - range.0));
        // larpcity #3789 / #4650: the pool's members are the title's render targets and
        // depth buffers. Left at WDDM's default priority on cards under 10 GiB, this heap
        // (about 0.5 GiB) is the first thing the system moves to PC memory when a new heap
        // needs room, and the wait for the card then stays at ~100 ms a frame (#4650:
        // 25.9 -> 7.7 fps without it, 26.5 -> 18-20 fps with it). Keep it at HIGH, as
        // LarpCity does since v1.3.1-rc.2 (`LARP_RESIDENCY_ALIAS_POOL`, default on, `0`
        // turns it off).
        if alias_pool_high()
            && let Ok(dev1) = host.device.cast::<ID3D12Device1>()
            && let Ok(pageable) = heap.cast::<ID3D12Pageable>()
        {
            let objects = [Some(pageable)];
            let priorities = [D3D12_RESIDENCY_PRIORITY_HIGH];
            // SAFETY: single valid heap pageable and matching priority pointer.
            let _ = unsafe { dev1.SetResidencyPriority(1, objects.as_ptr(), priorities.as_ptr()) };
        }
        held += desc.SizeInBytes;
        heaps.push(heap);
    }
    let own: u64 = ones.iter().map(|o| o.size).sum();
    COUNT[LAID_OUT].fetch_add(1, Relaxed);
    LAST[0].store(ones.len() as u64, Relaxed);
    LAST[1].store(own, Relaxed);
    LAST[2].store(held, Relaxed);
    tracing::debug!(
        "alias pool: {:#x}+{:#x} laid out on the host: {} members of {} with pages under them, {} MB with memory of its \
         own each, {} MB in {} heap(s), members overlapping only where the title has them share a page",
        range.0,
        range.1 - range.0,
        ones.len(),
        members.range(range.0..range.1).count(),
        own >> 20,
        held >> 20,
        heaps.len(),
    );
    let places = ones
        .iter()
        .enumerate()
        .map(|(i, o)| (o.address, Place { heap: o.heap, offset: offsets[i], desc: o.desc }))
        .collect();
    Ok(Layout { range, placement, heaps, places })
}

/// The size and alignment of a texture of `desc` made castable to `casts`,
/// where there are any and the host has the call that says.
fn castable_info(host: &crate::host::Host, desc: &D3D12_RESOURCE_DESC, casts: &[u32]) -> Option<(u64, u64)> {
    use windows::Win32::Graphics::Direct3D12::{D3D12_MIP_REGION, D3D12_RESOURCE_DESC1, ID3D12Device12};
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
    use windows::core::Interface;
    if casts.is_empty() {
        return None;
    }
    let device: ID3D12Device12 = host.device.cast().ok()?;
    let desc1 = D3D12_RESOURCE_DESC1 {
        Dimension: desc.Dimension,
        Alignment: desc.Alignment,
        Width: desc.Width,
        Height: desc.Height,
        DepthOrArraySize: desc.DepthOrArraySize,
        MipLevels: desc.MipLevels,
        Format: desc.Format,
        SampleDesc: desc.SampleDesc,
        Layout: desc.Layout,
        Flags: desc.Flags,
        SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
    };
    let formats: Vec<DXGI_FORMAT> = casts.iter().map(|&f| DXGI_FORMAT(f as i32)).collect();
    let (count, list) = (formats.len() as u32, formats.as_ptr());
    // SAFETY: one description, its one list of `count` formats.
    let info = unsafe { device.GetResourceAllocationInfo3(0, 1, &desc1, Some(&count), Some(&list), None) };
    (info.SizeInBytes != u64::MAX && info.Alignment != 0).then_some((info.SizeInBytes, info.Alignment))
}

/// The diagnostics report's line.
#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    let c: [u64; COUNTS] = std::array::from_fn(|i| COUNT[i].load(Relaxed));
    let members = state().as_ref().map_or(0, |s| s.members.len());
    tracing::debug!(
        "memory of the alias pool, shared on the host (on: {}): {members} title objects in it now; layouts made {}, the last \
         of {} members, {} MB with memory of its own each, {} MB in its heaps; host copies placed in a heap since the start: \
         {} textures, {} buffers; made with memory of their own: {} not in the layout (made after it), {} of another \
         description than laid out, {} whose placement the host refused (each expected 0); layouts put off because the \
         pages' table was busy {}, heaps refused {}",
        u8::from(crate::cardmem::share_pool()),
        c[LAID_OUT],
        LAST[0].load(Relaxed),
        LAST[1].load(Relaxed) >> 20,
        LAST[2].load(Relaxed) >> 20,
        c[PLACED_TEXTURES],
        c[PLACED_BUFFERS],
        c[LATE],
        c[UNLIKE],
        c[REFUSED],
        c[BUSY],
        c[NO_HEAP],
    );
}

/// Whether the alias pool's heaps are kept at `D3D12_RESIDENCY_PRIORITY_HIGH`
/// (`LARP_RESIDENCY_ALIAS_POOL`: unset or anything but `0` is on), on every card.
fn alias_pool_high() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var_os("LARP_RESIDENCY_ALIAS_POOL")
            .is_none_or(|v| v.to_str().map(str::trim) != Some("0"));
        tracing::info!(on, "alias pool: heaps at HIGH residency priority (LARP_RESIDENCY_ALIAS_POOL)");
        on
    })
}

/// How far two alias-pool members that share a console page may overlap on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OverlapMode {
    /// Anywhere (`LARP_ALIAS_OVERLAP_LIMIT=0`, the layout before issue #215).
    Pages,
    /// By no more than their common console bytes scaled to host size (default;
    /// issue #215 / larpcity #1816).
    Limit,
    /// Only where the title backs both with exactly the same bytes
    /// (`LARP_ALIAS_OVERLAP_LIMIT=strict`, issue #322).
    Strict,
}

fn overlap_mode_from(value: Option<&str>) -> OverlapMode {
    match value.map(str::trim) {
        Some("0") => OverlapMode::Pages,
        Some(v) if v.eq_ignore_ascii_case("strict") => OverlapMode::Strict,
        _ => OverlapMode::Limit,
    }
}

/// `LARP_ALIAS_OVERLAP_LIMIT`: unset or anything else is [`OverlapMode::Limit`],
/// `0` is [`OverlapMode::Pages`], `strict` is [`OverlapMode::Strict`].
fn alias_overlap_mode() -> OverlapMode {
    static MODE: std::sync::OnceLock<OverlapMode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| {
        let value = std::env::var_os("LARP_ALIAS_OVERLAP_LIMIT");
        let mode = overlap_mode_from(value.as_deref().and_then(|v| v.to_str()));
        tracing::info!(
            on = mode != OverlapMode::Pages,
            ?mode,
            "alias pool: common-byte overlap limit (LARP_ALIAS_OVERLAP_LIMIT)"
        );
        mode
    })
}

/// Whether two members that share a console page may overlap by `overlap`
/// host bytes under `mode`, given their `common` console bytes and, for each,
/// its console bytes, host size and backing group ([`backing_groups`]).
fn may_overlap(
    mode: OverlapMode,
    overlap: u64,
    common: u64,
    a: (u64, u64, Option<usize>),
    b: (u64, u64, Option<usize>),
) -> bool {
    match mode {
        OverlapMode::Pages => true,
        OverlapMode::Limit => overlap <= allowed_overlap(common, a.0, a.1, b.0, b.1),
        OverlapMode::Strict => a.2.is_some() && a.2 == b.2,
    }
}

/// For members given as their console spans (physical page, first and end
/// byte within it), the console bytes each pair has in common: the
/// intersection of their byte ranges on every page both are on.
fn common_bytes(spans: &[&[([usize; 2], usize, usize)]]) -> Vec<Vec<u64>> {
    let mut on_page: HashMap<[usize; 2], Vec<(usize, usize, usize)>> = HashMap::new();
    for (i, s) in spans.iter().enumerate() {
        // Canonicalize each member's spans per page (merging overlapping or
        // duplicate mappings of the same physical page) so `common_bytes`
        // cannot double-count a page mapped twice by one member.
        let mut v: Vec<([usize; 2], usize, usize)> = s.iter().copied().filter(|&(_, lo, hi)| hi > lo).collect();
        v.sort_unstable();
        let mut merged: Vec<([usize; 2], usize, usize)> = Vec::with_capacity(v.len());
        for (page, lo, hi) in v {
            match merged.last_mut() {
                Some(last) if last.0 == page && lo <= last.2 => last.2 = last.2.max(hi),
                _ => merged.push((page, lo, hi)),
            }
        }
        for (page, lo, hi) in merged {
            on_page.entry(page).or_default().push((i, lo, hi));
        }
    }
    let mut c = vec![vec![0u64; spans.len()]; spans.len()];
    for there in on_page.values() {
        for &(i, a0, a1) in there {
            for &(j, b0, b1) in there {
                if i != j && a1.min(b1) > a0.max(b0) {
                    c[i][j] += (a1.min(b1) - a0.max(b0)) as u64;
                }
            }
        }
    }
    c
}

/// Members the title backs with exactly the same console bytes get the same
/// group (`None`: backed with none). Each member's spans are taken as the
/// set of bytes they cover, so the order of its pages and a page it has
/// twice do not matter.
fn backing_groups(spans: &[&[([usize; 2], usize, usize)]]) -> Vec<Option<usize>> {
    let mut groups: HashMap<Vec<([usize; 2], usize, usize)>, usize> = HashMap::new();
    spans
        .iter()
        .map(|s| {
            let mut v: Vec<([usize; 2], usize, usize)> = s.iter().copied().filter(|&(_, lo, hi)| hi > lo).collect();
            v.sort_unstable();
            let mut merged: Vec<([usize; 2], usize, usize)> = Vec::with_capacity(v.len());
            for (page, lo, hi) in v {
                match merged.last_mut() {
                    Some(last) if last.0 == page && lo <= last.2 => last.2 = last.2.max(hi),
                    _ => merged.push((page, lo, hi)),
                }
            }
            if merged.is_empty() {
                return None;
            }
            let next = groups.len();
            Some(*groups.entry(merged).or_insert(next))
        })
        .collect()
}

/// A member as the packing sees it.
struct Slot {
    size: u64,
    alignment: u64,
    heap: usize,
    address: usize,
}

/// Packs `slots` into `heaps` heaps, largest first, each at the lowest offset
/// (0, or the end of one placed) where every placed member it would overlap
/// lets it: `allow(i, j, overlapped bytes)`. The offsets, and per heap what was
/// placed (from, to, member).
#[allow(clippy::type_complexity)]
fn pack(slots: &[Slot], heaps: usize, allow: impl Fn(usize, usize, u64) -> bool) -> (Vec<u64>, Vec<Vec<(u64, u64, usize)>>) {
    let mut order: Vec<usize> = (0..slots.len()).collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(slots[i].size), slots[i].address));
    let mut placed: Vec<Vec<(u64, u64, usize)>> = vec![Vec::new(); heaps];
    let mut ends: Vec<Vec<u64>> = vec![vec![0]; heaps];
    let mut offsets = vec![0u64; slots.len()];
    for &i in &order {
        let one = &slots[i];
        let there = &mut placed[one.heap];
        // (The last end is past everything placed, so some offset is found.)
        let at = ends[one.heap]
            .iter()
            .map(|&end| end.next_multiple_of(one.alignment))
            .find(|&at| {
                there.iter().all(|&(from, to, j)| {
                    to <= at || from >= at + one.size || allow(i, j, to.min(at + one.size) - from.max(at))
                })
            })
            .unwrap_or(0);
        offsets[i] = at;
        there.push((at, at + one.size, i));
        let end = at + one.size;
        let ends = &mut ends[one.heap];
        if let Err(spot) = ends.binary_search(&end) {
            ends.insert(spot, end);
        }
    }
    (offsets, placed)
}

/// Maximum host byte overlap allowed between two alias-pool members that share `common`
/// console bytes, scaled to the smaller of each member's host size fraction.
fn allowed_overlap(common: u64, bytes_a: u64, size_a: u64, bytes_b: u64, size_b: u64) -> u64 {
    let scaled = |bytes: u64, size: u64| {
        (common.min(bytes) as u128 * size as u128 / bytes.max(1) as u128) as u64
    };
    scaled(bytes_a, size_a).min(scaled(bytes_b, size_b))
}

#[cfg(test)]
mod overlap_tests {
    use super::{OverlapMode, Slot, allowed_overlap, backing_groups, common_bytes, may_overlap, overlap_mode_from, pack};

    const K: usize = 1 << 10;
    type Span = ([usize; 2], usize, usize);

    fn slot(size_k: u64, address: usize) -> Slot {
        Slot { size: size_k << 10, alignment: 64 << 10, heap: 0, address }
    }

    /// Packs members given as their console spans and host sizes (KiB) the way
    /// `lay_out` does, under `mode`.
    fn lay(spans: &[Vec<Span>], sizes_k: &[u64], mode: OverlapMode) -> Vec<(u64, u64)> {
        let refs: Vec<&[Span]> = spans.iter().map(Vec::as_slice).collect();
        let n = spans.len();
        let mut shares = vec![vec![false; n]; n];
        for i in 0..n {
            for j in 0..n {
                shares[i][j] = i != j && spans[i].iter().any(|a| spans[j].iter().any(|b| a.0 == b.0));
            }
        }
        let bytes: Vec<u64> = spans.iter().map(|s| s.iter().map(|&(_, lo, hi)| (hi - lo) as u64).sum()).collect();
        let common = common_bytes(&refs);
        let groups = backing_groups(&refs);
        let slots: Vec<Slot> = sizes_k.iter().enumerate().map(|(i, &k)| slot(k, 0x1000_0000 + i * 0x100_0000)).collect();
        let (offsets, _) = pack(&slots, 1, |i, j, overlap| {
            shares[i][j]
                && may_overlap(mode, overlap, common[i][j], (bytes[i], slots[i].size, groups[i]), (bytes[j], slots[j].size, groups[j]))
        });
        offsets.iter().zip(&slots).map(|(&at, s)| (at, at + s.size)).collect()
    }

    fn overlap(a: (u64, u64), b: (u64, u64)) -> u64 {
        a.1.min(b.1).saturating_sub(a.0.max(b.0))
    }

    /// Page `n` of the pool's physical pages.
    fn page(n: usize) -> [usize; 2] {
        [0, n]
    }

    #[test]
    fn mode_parses_from_the_variable() {
        assert_eq!(overlap_mode_from(None), OverlapMode::Limit);
        assert_eq!(overlap_mode_from(Some("1")), OverlapMode::Limit);
        assert_eq!(overlap_mode_from(Some(" 0 ")), OverlapMode::Pages);
        assert_eq!(overlap_mode_from(Some("strict")), OverlapMode::Strict);
        assert_eq!(overlap_mode_from(Some("STRICT")), OverlapMode::Strict);
    }

    #[test]
    fn common_bytes_intersect_within_each_shared_page() {
        let a: Vec<Span> = vec![(page(0), 0, 64 * K), (page(1), 0, 32 * K)];
        let b: Vec<Span> = vec![(page(1), 16 * K, 64 * K), (page(2), 0, 64 * K)];
        let c = common_bytes(&[&a, &b]);
        assert_eq!(c[0][1], 16 * K as u64);
        assert_eq!(c[1][0], 16 * K as u64);
        assert_eq!(c[0][0], 0);
    }

    #[test]
    fn limit_puts_the_overlap_where_the_console_has_none() {
        // A: four pages; B: A's last page. On the console B can only ever
        // write over A's last 64 KiB; on the host the limit (64 KiB) lets B
        // sit on A's first 64 KiB, bytes the console leaves to A.
        let a: Vec<Span> = (0..4).map(|p| (page(p), 0, 64 * K)).collect();
        let b: Vec<Span> = vec![(page(3), 0, 64 * K)];
        let spans = [a, b];
        let limited = lay(&spans, &[256, 64], OverlapMode::Limit);
        assert_eq!(limited[0], (0, 256 << 10));
        assert_eq!(limited[1], (0, 64 << 10));
        let strict = lay(&spans, &[256, 64], OverlapMode::Strict);
        assert_eq!(overlap(strict[0], strict[1]), 0);
    }

    #[test]
    fn limit_refuses_more_than_the_common_bytes() {
        // B shares A's last page and has one of its own: 64 KiB in common,
        // 128 KiB of overlap at offset 0 is refused; without the limit it is not.
        let a: Vec<Span> = (0..4).map(|p| (page(p), 0, 64 * K)).collect();
        let b: Vec<Span> = vec![(page(3), 0, 64 * K), (page(4), 0, 64 * K)];
        let spans = [a, b];
        let limited = lay(&spans, &[256, 128], OverlapMode::Limit);
        assert_eq!(overlap(limited[0], limited[1]), 0);
        let pages = lay(&spans, &[256, 128], OverlapMode::Pages);
        assert_eq!(overlap(pages[0], pages[1]), 128 << 10);
    }

    #[test]
    fn strict_still_shares_members_backed_alike() {
        // Two targets the title gives the same pages and bytes, in another
        // page order, one listing a page twice.
        let a: Vec<Span> = vec![(page(5), 0, 64 * K), (page(6), 0, 64 * K)];
        let b: Vec<Span> = vec![(page(6), 0, 64 * K), (page(5), 0, 32 * K), (page(5), 32 * K, 64 * K)];
        let strict = lay(&[a, b], &[128, 128], OverlapMode::Strict);
        assert_eq!(strict[0], strict[1]);
    }

    #[test]
    fn strict_keeps_a_contained_member_apart() {
        // B's bytes are all A's, but A keeps bytes B never writes.
        let a: Vec<Span> = vec![(page(0), 0, 64 * K), (page(1), 0, 64 * K)];
        let b: Vec<Span> = vec![(page(1), 0, 64 * K)];
        let strict = lay(&[a, b], &[128, 64], OverlapMode::Strict);
        assert_eq!(overlap(strict[0], strict[1]), 0);
    }

    #[test]
    fn members_without_a_common_page_never_overlap() {
        let a: Vec<Span> = vec![(page(0), 0, 64 * K)];
        let b: Vec<Span> = vec![(page(1), 0, 64 * K)];
        for mode in [OverlapMode::Pages, OverlapMode::Limit, OverlapMode::Strict] {
            let laid = lay(&[a.clone(), b.clone()], &[64, 64], mode);
            assert_eq!(overlap(laid[0], laid[1]), 0, "{mode:?}");
        }
    }

    #[test]
    fn allowed_overlap_scales_common_console_bytes_to_host_size() {
        // 1 MiB shared out of a 4 MiB (host 4 MiB) and 2 MiB (host 3 MiB) member -> min(1 MiB, 1.5 MiB) = 1 MiB.
        assert_eq!(allowed_overlap(1 << 20, 4 << 20, 4 << 20, 2 << 20, 3 << 20), 1 << 20);
        // Zero common bytes allows zero host overlap even if pages touch.
        assert_eq!(allowed_overlap(0, 4 << 20, 4 << 20, 2 << 20, 2 << 20), 0);
        // Full overlap caps at the smaller member's host size.
        assert_eq!(allowed_overlap(2 << 20, 4 << 20, 4 << 20, 2 << 20, 2 << 20), 2 << 20);
    }
}
