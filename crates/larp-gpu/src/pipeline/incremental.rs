//! Zero-cascade incremental shader & pipeline cache controller (v3) for VODKA.
//!
//! Replaces monolithic whole-source (`larp_shader::sources`) and whole-binary
//! (`exe_hash`) cache invalidation with:
//! 1. **Hot-First Tiered Promotion** (`PASS_VERSION` global mandatory fixes vs
//!    `HOT_PASS_VERSION` performance optimizations applied immediately to active
//!    `drawn-pipelines.txt` + compute + quad shaders while keeping ~81k cold
//!    never-drawn pipelines at `Warm::Skip` with zero recompile).
//! 2. **On-Demand Static GFX10 Container Classification** (`classify_programs_static`)
//!    so previously unseen cold shaders resolve their exact capability vector
//!    instead of falling back to `ALL_CAPABILITY_BITS`.
//! 3. **`by_hash::rules_for` Change Detection** gated behind an O(1) aggregate
//!    `rules_sources_fingerprint()`.
//! 4. **True Content-Hash Early Cutoff** (`try_early_cutoff`) using canonical
//!    `HostShader` output hashes (`shader_cache::content_hash16`) to bypass
//!    downstream D3D12 PSO compilation when shader outputs did not change.
//! 5. **Per-shader replacement fingerprinting** (`diff_replacements`) and local
//!    explicit overrides (`recompile-targets.txt`).
//!
//! Default ON (`LARP_INCREMENTAL_CACHE=0` or `strict` restores strict
//! whole-build invalidation).

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use larp_shader::emit::HostShader;
use larp_shader::native::StageIo;
use larp_shader::{Container, FourCC, HwStage, NativeProgram, RootType};

const INDEX_FILE: &str = "incremental-index-v1.bin";
const INDEX_MAGIC: &[u8; 8] = b"VICINC01";
const INDEX_VERSION: u32 = 3;
const TARGETS_FILE: &str = "recompile-targets.txt";

// --- Shader variant codes (matching shader_cache converters) ---
pub(crate) const VARIANT_NORMAL: u8 = 0;
pub(crate) const VARIANT_BASE_UNPROMOTED: u8 = 1;
pub(crate) const VARIANT_QUAD_MASKED: u8 = 2;
pub(crate) const VARIANT_QUAD_UNPROMOTED: u8 = 3;

// --- Shader feature bitset (64 bits) ---
// Stage bits (0..=3)
pub(crate) const FEAT_STAGE_VERTEX: u64 = 1 << 0;
pub(crate) const FEAT_STAGE_PIXEL: u64 = 1 << 1;
pub(crate) const FEAT_STAGE_COMPUTE: u64 = 1 << 2;
pub(crate) const FEAT_STAGE_MESH: u64 = 1 << 3;
const ALL_STAGE_BITS: u64 = FEAT_STAGE_VERTEX | FEAT_STAGE_PIXEL | FEAT_STAGE_COMPUTE | FEAT_STAGE_MESH;

// Capability bits (4..=23)
pub(crate) const FEAT_USED_FP16: u64 = 1 << 4;
pub(crate) const FEAT_USED_BFE: u64 = 1 << 5;
pub(crate) const FEAT_USED_LDS: u64 = 1 << 6;
pub(crate) const FEAT_USED_WAVE64_CROSS_HALF: u64 = 1 << 7;
pub(crate) const FEAT_USED_DIRECT_CONSTANTS: u64 = 1 << 8;
pub(crate) const FEAT_USED_MESH_ALLOC_REQ: u64 = 1 << 9;
pub(crate) const FEAT_USED_BUFFER_USHORT: u64 = 1 << 10;
pub(crate) const FEAT_USED_RAYQUERY: u64 = 1 << 11;
pub(crate) const FEAT_USED_QUAD_MASK: u64 = 1 << 12;
pub(crate) const FEAT_USED_STATIC_SAMPLERS: u64 = 1 << 13;
pub(crate) const FEAT_USED_MEMORY_VM: u64 = 1 << 14;
pub(crate) const FEAT_USED_DIV_SCALE: u64 = 1 << 15;
pub(crate) const FEAT_USED_CMP_CLASS: u64 = 1 << 16;
pub(crate) const FEAT_USED_CNDMASK: u64 = 1 << 17;
pub(crate) const FEAT_USED_MESH_FOLDABLE: u64 = 1 << 18;
pub(crate) const FEAT_USED_TABLE_LOADS: u64 = 1 << 19;
pub(crate) const FEAT_USED_BACKWARD_BRANCH: u64 = 1 << 20;
pub(crate) const FEAT_USED_BRANCH_CFG: u64 = 1 << 21;
pub(crate) const FEAT_USED_MUL24: u64 = 1 << 22;
pub(crate) const FEAT_USED_NORM_UNPACK: u64 = 1 << 23;

/// Schema marker bit set once full v3 static GFX10 classification has run.
/// Never hashed into pass digests.
const FEAT_STATIC_V3: u64 = 1 << 63;

/// All non-stage capability bits (fail-closed fallback only when container
/// decoding fails).
const ALL_CAPABILITY_BITS: u64 = (!0xFu64) & !FEAT_STATIC_V3;

/// Global (All-tier) mandatory pass version table.
///
/// Bumping a bit here invalidates BOTH hot and cold pipelines whose shaders use
/// that feature (reserve for correctness/crash fixes). Kept at `0` so ~81k cold
/// never-drawn pipelines stay 100% `Warm::Skip`.
pub(crate) const PASS_VERSION: [u16; 64] = [0; 64];

/// Hot-First performance optimization pass version table.
///
/// Applied immediately to active gameplay shaders (`drawn-pipelines.txt` +
/// compute + `quad-pipelines.txt`) and when `LARP_PREWARM_MODE=all` is asked,
/// while leaving ~81k cold never-drawn graphics pipelines at `Warm::Skip`.
///
/// Version promotion is monotonic via `PASS_VERSION[b].max(HOT_PASS_VERSION[b])`.
pub(crate) const HOT_PASS_VERSION: [u16; 64] = [0; 64];

// --- Pipeline root-signature / state feature bitset (32 bits) ---
pub(crate) const ROOT_STAGE_MESH: u32 = 1 << 0;
pub(crate) const ROOT_STAGE_VERTEX: u32 = 1 << 1;
pub(crate) const ROOT_STAGE_PIXEL: u32 = 1 << 2;
pub(crate) const ROOT_STAGE_COMPUTE: u32 = 1 << 3;
pub(crate) const ROOT_HAS_STATIC_SAMPLERS: u32 = 1 << 5;
pub(crate) const ROOT_USES_SLOT_STRIDES: u32 = 1 << 6;
pub(crate) const ROOT_USES_SLOT_SHIFTS: u32 = 1 << 7;
pub(crate) const ROOT_USES_PROMOTED: u32 = 1 << 8;
pub(crate) const ROOT_USES_LEAN: u32 = 1 << 9;

/// Per-feature pipeline root-signature/state version table.
pub(crate) const ROOT_VERSION: [u16; 32] = [0; 32];

/// Diagnostics counters for observability.
pub(crate) static EARLY_CUTOFF_HITS: AtomicU64 = AtomicU64::new(0);
pub(crate) static DIRTY_PIPELINES: AtomicU64 = AtomicU64::new(0);

/// `LARP_PREWARM_MODE`:
/// - `Hot` (default): prewarm compute, quad-mask variants, and previously drawn
///   graphics pipelines (`drawn-pipelines.txt`); cold never-drawn pipelines stay
///   at `Warm::Skip` if clean or compile lazily on first draw.
/// - `All`: prewarm every listed pipeline (`vodka prewarm --all` or `LARP_PREWARM_MODE=all`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PrewarmMode {
    Hot,
    All,
}

/// Whether zero-cascade incremental cache reuse is enabled (default ON).
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_enabled(std::env::var("LARP_INCREMENTAL_CACHE").ok().as_deref());
        tracing::info!(on, "pipeline incremental cache (LARP_INCREMENTAL_CACHE)");
        on
    })
}

fn parse_enabled(value: Option<&str>) -> bool {
    let Some(raw) = value.map(str::trim).filter(|v| !v.is_empty()) else {
        return true;
    };
    !matches!(
        raw.to_ascii_lowercase().as_str(),
        "0" | "off" | "false" | "no" | "strict"
    )
}

/// Returns the active prewarm mode (`LARP_PREWARM_MODE`).
pub(crate) fn prewarm_mode(force_all: bool) -> PrewarmMode {
    static MODE: OnceLock<PrewarmMode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_prewarm_mode(std::env::var("LARP_PREWARM_MODE").ok().as_deref(), force_all);
        tracing::info!(?mode, force_all, "pipelines: prewarm mode (LARP_PREWARM_MODE)");
        mode
    })
}

fn parse_prewarm_mode(value: Option<&str>, force_all: bool) -> PrewarmMode {
    match value.map(str::trim).filter(|v| !v.is_empty()) {
        Some(v) if v.eq_ignore_ascii_case("all") || v.eq_ignore_ascii_case("full") => PrewarmMode::All,
        Some(v) if v.eq_ignore_ascii_case("hot") || v.eq_ignore_ascii_case("drawn") => PrewarmMode::Hot,
        Some(other) => {
            tracing::warn!(value = other, "LARP_PREWARM_MODE: expected hot|drawn|all|full; using default");
            if force_all { PrewarmMode::All } else { PrewarmMode::Hot }
        }
        None => {
            if force_all { PrewarmMode::All } else { PrewarmMode::Hot }
        }
    }
}

pub(crate) fn stage_bit_of_name(stage: &str) -> u64 {
    match stage {
        "vertex" => FEAT_STAGE_VERTEX,
        "pixel" => FEAT_STAGE_PIXEL,
        "compute" => FEAT_STAGE_COMPUTE,
        "mesh" => FEAT_STAGE_MESH,
        _ => 0,
    }
}

pub(crate) fn stage_code_of_name(stage: &str) -> u8 {
    match stage {
        "vertex" => 1,
        "pixel" => 2,
        "compute" => 3,
        "mesh" => 4,
        _ => 0,
    }
}

pub(crate) fn stage_bit_of_hw(stage: HwStage) -> u64 {
    match stage {
        HwStage::Vs => FEAT_STAGE_VERTEX,
        HwStage::Ps => FEAT_STAGE_PIXEL,
        HwStage::Cs => FEAT_STAGE_COMPUTE,
        HwStage::Ms => FEAT_STAGE_MESH,
        _ => 0,
    }
}

pub(crate) fn root_stage_bit_of_name(stage: &str) -> u32 {
    match stage {
        "mesh" => ROOT_STAGE_MESH,
        "vertex" => ROOT_STAGE_VERTEX,
        "pixel" => ROOT_STAGE_PIXEL,
        "compute" => ROOT_STAGE_COMPUTE,
        _ => 0,
    }
}

pub(crate) fn feature_version_digest(features: u64, versions: &[u16; 64]) -> u64 {
    feature_version_digest_tiered(features, versions, &[0; 64], false)
}

pub(crate) fn feature_version_digest_tiered(
    features: u64,
    global: &[u16; 64],
    hot: &[u16; 64],
    is_hot: bool,
) -> u64 {
    let mut mask = features & !FEAT_STATIC_V3;
    let mut any_nonzero = false;
    let mut h = blake3::Hasher::new();
    h.update(b"SFV1");
    while mask != 0 {
        let bit = mask.trailing_zeros() as usize;
        let ver = if is_hot {
            global[bit].max(hot[bit])
        } else {
            global[bit]
        };
        if ver != 0 {
            any_nonzero = true;
            h.update(&[bit as u8]);
            h.update(&ver.to_le_bytes());
        }
        mask &= mask - 1;
    }
    if !any_nonzero {
        return 0;
    }
    let out = h.finalize();
    u64::from_le_bytes(out.as_bytes()[..8].try_into().unwrap())
}

pub(crate) fn effective_pass_digest(features: u64, is_hot: bool) -> u64 {
    feature_version_digest_tiered(features, &PASS_VERSION, &HOT_PASS_VERSION, is_hot)
}

pub(crate) fn root_version_digest(features: u32, versions: &[u16; 32]) -> u64 {
    let mut mask = features;
    let mut any_nonzero = false;
    let mut h = blake3::Hasher::new();
    h.update(b"RFV1");
    while mask != 0 {
        let bit = mask.trailing_zeros() as usize;
        let ver = versions[bit];
        if ver != 0 {
            any_nonzero = true;
            h.update(&[bit as u8]);
            h.update(&ver.to_le_bytes());
        }
        mask &= mask - 1;
    }
    if !any_nonzero {
        return 0;
    }
    let out = h.finalize();
    u64::from_le_bytes(out.as_bytes()[..8].try_into().unwrap())
}

pub(crate) fn parse_hash16(hex: &str) -> Option<u64> {
    if hex.len() != 16 || !hex.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f' | b'A'..=b'F')) {
        return None;
    }
    u64::from_str_radix(hex, 16).ok()
}

pub(crate) fn container_hash64(container: &[u8]) -> u64 {
    let digest = blake3::hash(container);
    u64::from_be_bytes(digest.as_bytes()[..8].try_into().unwrap())
}

pub(crate) fn rules_hash8(container: &[u8]) -> [u8; 8] {
    if container.is_empty() {
        return [0u8; 8];
    }
    let full = larp_shader::emit::rules_for(container);
    let mut out = [0u8; 8];
    out.copy_from_slice(&full[..8]);
    out
}

pub(crate) fn combine_shader_outputs(content_hashes: &[[u8; 16]]) -> [u8; 16] {
    let mut h = blake3::Hasher::new();
    h.update(b"VODKA-PIP-OUT-V1");
    for sh in content_hashes {
        h.update(sh);
    }
    let digest = h.finalize();
    let mut out = [0u8; 16];
    out.copy_from_slice(&digest.as_bytes()[..16]);
    out
}

fn container_stage_bit(container: &[u8]) -> u64 {
    let Ok(c) = Container::parse(container) else {
        return ALL_STAGE_BITS;
    };
    let Some(dxil) = c.part(FourCC::DXIL) else {
        return ALL_STAGE_BITS;
    };
    let Ok(programs) = larp_shader::native_programs(dxil.data) else {
        return ALL_STAGE_BITS;
    };
    programs
        .iter()
        .map(|p| stage_bit_of_hw(p.stage))
        .find(|&b| b != 0)
        .unwrap_or(ALL_STAGE_BITS)
}

/// Pure-CPU static GFX10 classification of `programs` without invoking DXIL
/// emission or D3D12. Sets `FEAT_STATIC_V3` on clean decode; fails closed to
/// `ALL_CAPABILITY_BITS` on decode error.
pub(crate) fn classify_programs_static(programs: &[NativeProgram], quad_masked: bool) -> u64 {
    use larp_shader::gfx10::{Encoding, Fields, decode};

    let mut f = if quad_masked { FEAT_USED_QUAD_MASK } else { 0 };
    let mut any_decode_err = programs.is_empty();

    for prog in programs {
        f |= stage_bit_of_hw(prog.stage);
        if prog.wave64 {
            f |= FEAT_USED_WAVE64_CROSS_HALF;
        }
        if prog.layout.iter().any(|p| matches!(p.root, RootType::Table { .. })) {
            f |= FEAT_USED_TABLE_LOADS;
        }
        if prog.layout.iter().any(|p| p.root == RootType::ImmediateSampler)
            || prog.used.iter().any(|u| u.root == RootType::ImmediateSampler)
        {
            f |= FEAT_USED_STATIC_SAMPLERS;
        }
        if prog
            .used
            .iter()
            .any(|u| u.root == RootType::Table && u.kind == larp_shader::ResourceType::Cbv)
        {
            f |= FEAT_USED_DIRECT_CONSTANTS;
        }
        let mut prog_uses_lds = false;
        let mut prog_uses_lane_sync = false;
        match decode(&prog.code) {
            Ok(insts) => {
                for inst in &insts {
                    if inst.encoding == Encoding::Ds {
                        f |= FEAT_USED_LDS;
                        prog_uses_lds = true;
                    }
                    if matches!(inst.encoding, Encoding::Flat | Encoding::Global) {
                        f |= FEAT_USED_MEMORY_VM;
                    }
                    if inst.encoding == Encoding::Vop3p {
                        f |= FEAT_USED_FP16;
                    }
                    if let Some(name) = inst.name() {
                        if name.ends_with("_f16") || name.contains("_f16_") {
                            f |= FEAT_USED_FP16;
                        }
                        if name.starts_with("v_bfe_") || name.starts_with("s_bfe_") {
                            f |= FEAT_USED_BFE;
                        }
                        if name == "s_sendmsg"
                            && let Fields::Sopp { imm } = inst.fields(prog.wave64)
                            && (imm & 0xF) == 9
                        {
                            f |= FEAT_USED_MESH_ALLOC_REQ;
                        }
                        if name.starts_with("v_writelane")
                            || name.starts_with("v_permlane")
                            || name.starts_with("ds_swizzle")
                            || name.starts_with("ds_bpermute")
                            || name.starts_with("ds_permute")
                        {
                            prog_uses_lane_sync = true;
                        }
                        if name == "s_branch" || name.starts_with("s_cbranch") {
                            if name.starts_with("s_cbranch") {
                                f |= FEAT_USED_BRANCH_CFG;
                            }
                            if let Fields::Sopp { imm } = inst.fields(prog.wave64)
                                && (imm as i16) < 0
                            {
                                f |= FEAT_USED_BACKWARD_BRANCH;
                            }
                        }
                        if name.starts_with("buffer_load_ushort") || name.starts_with("buffer_load_sshort") {
                            f |= FEAT_USED_BUFFER_USHORT;
                        }
                        if name.starts_with("image_bvh") {
                            f |= FEAT_USED_RAYQUERY;
                        }
                        if name.starts_with("v_div_scale") || name.starts_with("v_div_fmas") {
                            f |= FEAT_USED_DIV_SCALE;
                        }
                        if name.starts_with("v_cmp_class") {
                            f |= FEAT_USED_CMP_CLASS;
                        }
                        if name.starts_with("v_cndmask") {
                            f |= FEAT_USED_CNDMASK;
                        }
                        if name.ends_with("_i24") || name.ends_with("_u24") {
                            f |= FEAT_USED_MUL24;
                        }
                        if name.starts_with("v_cvt_f32_u32")
                            || name.starts_with("v_cvt_f32_i32")
                            || name.starts_with("v_cvt_f32_ubyte")
                        {
                            f |= FEAT_USED_NORM_UNPACK;
                        }
                    }
                }
                if let StageIo::Ms(ms) = &prog.io
                    && ms.topology == 2
                    && ms.lds_bytes == 0
                    && ms.threads > 32
                    && ms.threads <= 128
                    && ms.threads % 32 == 0
                    && !prog_uses_lds
                    && !prog_uses_lane_sync
                {
                    f |= FEAT_USED_MESH_FOLDABLE;
                }
            }
            Err(_) => {
                any_decode_err = true;
                f |= ALL_CAPABILITY_BITS;
            }
        }
    }

    if !any_decode_err {
        f |= FEAT_STATIC_V3;
    }
    f
}

pub(crate) fn classify_container_static(container: &[u8], quad_masked: bool) -> u64 {
    let Ok(c) = Container::parse(container) else {
        return ALL_STAGE_BITS | ALL_CAPABILITY_BITS | if quad_masked { FEAT_USED_QUAD_MASK } else { 0 };
    };
    let Some(dxil) = c.part(FourCC::DXIL) else {
        return ALL_STAGE_BITS | ALL_CAPABILITY_BITS | if quad_masked { FEAT_USED_QUAD_MASK } else { 0 };
    };
    let Ok(programs) = larp_shader::native_programs(dxil.data) else {
        return ALL_STAGE_BITS | ALL_CAPABILITY_BITS | if quad_masked { FEAT_USED_QUAD_MASK } else { 0 };
    };
    let mut f = classify_programs_static(&programs, quad_masked);
    if larp_shader::emit::sites::listed(container_hash64(container)) {
        f |= FEAT_USED_RAYQUERY;
    }
    f
}

pub(crate) fn classify_shader_features(
    host: &HostShader,
    programs: &[NativeProgram],
    quad_masked: bool,
) -> u64 {
    use larp_shader::emit::SLOT_MEMORY;
    use larp_shader::emit::sites::{SLOT_RTAS, is_rtas_slot};

    let mut f = stage_bit_of_hw(host.stage) | classify_programs_static(programs, quad_masked);
    if !host.constant_reads.is_empty() {
        f |= FEAT_USED_DIRECT_CONSTANTS;
    }
    if !host.static_samplers.is_empty() {
        f |= FEAT_USED_STATIC_SAMPLERS;
    }
    if host.root_srvs.iter().any(|&s| s == SLOT_MEMORY) || host.root_uavs.iter().any(|&s| s == SLOT_MEMORY) {
        f |= FEAT_USED_MEMORY_VM;
    }
    if host.root_srvs.iter().any(|&s| is_rtas_slot(s) || s == SLOT_RTAS) {
        f |= FEAT_USED_RAYQUERY;
    }
    f
}

pub(crate) fn classify_root_features(stage_names: &[&str], host_shaders: &[&HostShader]) -> u32 {
    use larp_shader::emit::{SLOT_SHIFTS, SLOT_STRIDES};
    let mut f = 0u32;
    for &s in stage_names {
        f |= root_stage_bit_of_name(s);
    }
    let mut any_promoted = false;
    for h in host_shaders {
        if !h.static_samplers.is_empty() {
            f |= ROOT_HAS_STATIC_SAMPLERS;
        }
        if h.root_srvs.contains(&SLOT_STRIDES) {
            f |= ROOT_USES_SLOT_STRIDES;
        }
        if h.root_srvs.contains(&SLOT_SHIFTS) {
            f |= ROOT_USES_SLOT_SHIFTS;
        }
        if !h.promoted_cbvs.is_empty()
            || !h.promoted_srvs.is_empty()
            || !h.promoted_table_srvs.is_empty()
            || !h.promoted_samplers.is_empty()
            || !h.promoted_table_uavs.is_empty()
        {
            any_promoted = true;
        }
    }
    if any_promoted {
        f |= ROOT_USES_PROMOTED;
    }
    f
}

/// Local explicit recompile target rules (`recompile-targets.txt`).
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct Targets {
    pub(crate) by_hash: HashMap<u64, u32>,
    pub(crate) by_stage: HashMap<u64, u32>,
    pub(crate) all_rev: u32,
}

impl Targets {
    pub(crate) fn parse(text: &str) -> Self {
        let mut out = Self::default();
        for raw in text.lines() {
            let line = raw.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let mut parts = line.split_whitespace();
            let Some(selector) = parts.next() else { continue };
            let rev = parts
                .find_map(|tok| tok.strip_prefix("rev=").and_then(|v| v.parse::<u32>().ok()))
                .unwrap_or(1)
                .max(1);
            if selector.eq_ignore_ascii_case("all") {
                out.all_rev = out.all_rev.max(rev);
            } else if let Some(stage_name) = selector.strip_prefix("stage:") {
                let bit = stage_bit_of_name(&stage_name.to_ascii_lowercase());
                if bit != 0 {
                    let entry = out.by_stage.entry(bit).or_insert(0);
                    *entry = (*entry).max(rev);
                }
            } else if let Some(h) = parse_hash16(selector) {
                let entry = out.by_hash.entry(h).or_insert(0);
                *entry = (*entry).max(rev);
            }
        }
        out
    }

    pub(crate) fn rev_for(&self, shader_hash: u64, stage_mask: u64) -> u32 {
        let h_rev = self.by_hash.get(&shader_hash).copied().unwrap_or(0);
        let s_rev = self
            .by_stage
            .iter()
            .filter(|&(&bit, _)| stage_mask & bit != 0)
            .map(|(_, &rev)| rev)
            .max()
            .unwrap_or(0);
        self.all_rev.max(h_rev).max(s_rev)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.all_rev == 0 && self.by_hash.is_empty() && self.by_stage.is_empty()
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ShaderEntry {
    pub(crate) used_features: u64,
    pub(crate) pass_digest: u64,
    pub(crate) global_pass_digest: u64,
    pub(crate) output_hash: [u8; 16],
    pub(crate) rules_hash: [u8; 8],
    pub(crate) target_rev: u32,
    pub(crate) tier: u8,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PipelineRootEntry {
    pub(crate) used_root_features: u32,
    pub(crate) root_digest: u64,
    pub(crate) shader_outputs_hash: [u8; 16],
}

#[derive(Debug, Default, PartialEq, Eq)]
struct DiskIndex {
    baseline_build: [u8; 32],
    env_identity: [u8; 32],
    global_rules_fp: [u8; 8],
    replacements: HashMap<(u64, u8), [u8; 16]>,
    shaders: HashMap<(u64, u8), ShaderEntry>,
    pipelines: HashMap<[u8; 16], PipelineRootEntry>,
    hot_shaders: HashSet<u64>,
}

impl DiskIndex {
    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            8 + 4
                + 64
                + 8
                + 16
                + self.replacements.len() * 25
                + self.shaders.len() * 62
                + self.pipelines.len() * 44
                + self.hot_shaders.len() * 8,
        );
        out.extend_from_slice(INDEX_MAGIC);
        out.extend_from_slice(&INDEX_VERSION.to_le_bytes());
        out.extend_from_slice(&self.baseline_build);
        out.extend_from_slice(&self.env_identity);
        out.extend_from_slice(&self.global_rules_fp);

        let mut reps: Vec<((u64, u8), [u8; 16])> = self.replacements.iter().map(|(&k, &v)| (k, v)).collect();
        reps.sort_unstable_by_key(|(k, _)| *k);
        out.extend_from_slice(&(reps.len() as u32).to_le_bytes());
        for ((h, sc), fp) in reps {
            out.extend_from_slice(&h.to_le_bytes());
            out.push(sc);
            out.extend_from_slice(&fp);
        }

        let mut shs: Vec<((u64, u8), ShaderEntry)> = self.shaders.iter().map(|(&k, &v)| (k, v)).collect();
        shs.sort_unstable_by_key(|(k, _)| *k);
        out.extend_from_slice(&(shs.len() as u32).to_le_bytes());
        for ((h, var), e) in shs {
            out.extend_from_slice(&h.to_le_bytes());
            out.push(var);
            out.extend_from_slice(&e.used_features.to_le_bytes());
            out.extend_from_slice(&e.pass_digest.to_le_bytes());
            out.extend_from_slice(&e.global_pass_digest.to_le_bytes());
            out.extend_from_slice(&e.output_hash);
            out.extend_from_slice(&e.rules_hash);
            out.extend_from_slice(&e.target_rev.to_le_bytes());
            out.push(e.tier);
        }

        let mut pips: Vec<([u8; 16], PipelineRootEntry)> = self.pipelines.iter().map(|(&k, &v)| (k, v)).collect();
        pips.sort_unstable_by_key(|(k, _)| *k);
        out.extend_from_slice(&(pips.len() as u32).to_le_bytes());
        for (k, e) in pips {
            out.extend_from_slice(&k);
            out.extend_from_slice(&e.used_root_features.to_le_bytes());
            out.extend_from_slice(&e.root_digest.to_le_bytes());
            out.extend_from_slice(&e.shader_outputs_hash);
        }

        let mut hots: Vec<u64> = self.hot_shaders.iter().copied().collect();
        hots.sort_unstable();
        out.extend_from_slice(&(hots.len() as u32).to_le_bytes());
        for h in hots {
            out.extend_from_slice(&h.to_le_bytes());
        }
        out
    }

    fn decode(bytes: &[u8]) -> Option<Self> {
        let mut at = 0usize;
        let take = |at: &mut usize, n: usize| -> Option<&[u8]> {
            let end = at.checked_add(n)?;
            let slice = bytes.get(*at..end)?;
            *at = end;
            Some(slice)
        };
        if take(&mut at, 8)? != INDEX_MAGIC {
            return None;
        }
        let ver = u32::from_le_bytes(take(&mut at, 4)?.try_into().ok()?);
        if ver != INDEX_VERSION {
            return None;
        }
        let baseline_build: [u8; 32] = take(&mut at, 32)?.try_into().ok()?;
        let env_identity: [u8; 32] = take(&mut at, 32)?.try_into().ok()?;
        let global_rules_fp: [u8; 8] = take(&mut at, 8)?.try_into().ok()?;

        let rep_count = u32::from_le_bytes(take(&mut at, 4)?.try_into().ok()?) as usize;
        let mut replacements = HashMap::with_capacity(rep_count.min(4096));
        for _ in 0..rep_count {
            let h = u64::from_le_bytes(take(&mut at, 8)?.try_into().ok()?);
            let sc = take(&mut at, 1)?[0];
            let fp: [u8; 16] = take(&mut at, 16)?.try_into().ok()?;
            replacements.insert((h, sc), fp);
        }

        let sh_count = u32::from_le_bytes(take(&mut at, 4)?.try_into().ok()?) as usize;
        let mut shaders = HashMap::with_capacity(sh_count.min(65536));
        for _ in 0..sh_count {
            let h = u64::from_le_bytes(take(&mut at, 8)?.try_into().ok()?);
            let var = take(&mut at, 1)?[0];
            let used_features = u64::from_le_bytes(take(&mut at, 8)?.try_into().ok()?);
            let pass_digest = u64::from_le_bytes(take(&mut at, 8)?.try_into().ok()?);
            let global_pass_digest = u64::from_le_bytes(take(&mut at, 8)?.try_into().ok()?);
            let output_hash: [u8; 16] = take(&mut at, 16)?.try_into().ok()?;
            let rules_hash: [u8; 8] = take(&mut at, 8)?.try_into().ok()?;
            let target_rev = u32::from_le_bytes(take(&mut at, 4)?.try_into().ok()?);
            let tier = take(&mut at, 1)?[0];
            shaders.insert(
                (h, var),
                ShaderEntry {
                    used_features,
                    pass_digest,
                    global_pass_digest,
                    output_hash,
                    rules_hash,
                    target_rev,
                    tier,
                },
            );
        }

        let pip_count = u32::from_le_bytes(take(&mut at, 4)?.try_into().ok()?) as usize;
        let mut pipelines = HashMap::with_capacity(pip_count.min(131072));
        for _ in 0..pip_count {
            let k: [u8; 16] = take(&mut at, 16)?.try_into().ok()?;
            let used_root_features = u32::from_le_bytes(take(&mut at, 4)?.try_into().ok()?);
            let root_digest = u64::from_le_bytes(take(&mut at, 8)?.try_into().ok()?);
            let shader_outputs_hash: [u8; 16] = take(&mut at, 16)?.try_into().ok()?;
            pipelines.insert(
                k,
                PipelineRootEntry {
                    used_root_features,
                    root_digest,
                    shader_outputs_hash,
                },
            );
        }

        let hot_count = u32::from_le_bytes(take(&mut at, 4)?.try_into().ok()?) as usize;
        let mut hot_shaders = HashSet::with_capacity(hot_count.min(65536));
        for _ in 0..hot_count {
            let h = u64::from_le_bytes(take(&mut at, 8)?.try_into().ok()?);
            hot_shaders.insert(h);
        }

        Some(DiskIndex {
            baseline_build,
            env_identity,
            global_rules_fp,
            replacements,
            shaders,
            pipelines,
            hot_shaders,
        })
    }
}

fn hex16(text: &str) -> Option<[u8; 16]> {
    let digits = text.as_bytes();
    if digits.len() != 32 {
        return None;
    }
    let nibble = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        _ => None,
    };
    let mut bytes = [0u8; 16];
    for (byte, pair) in bytes.iter_mut().zip(digits.chunks_exact(2)) {
        *byte = (nibble(pair[0])? << 4) | nibble(pair[1])?;
    }
    Some(bytes)
}

fn write_whole(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_file_name(format!("{INDEX_FILE}.{}.tmp", std::process::id()));
    let written = File::create(&tmp)
        .and_then(|mut file| {
            file.write_all(bytes)?;
            file.sync_data()
        })
        .and_then(|()| std::fs::rename(&tmp, path));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

struct Runtime {
    path: PathBuf,
    targets: Targets,
    env_matches_disk: bool,
    has_saved_global_nonzero: AtomicBool,
    has_saved_hot_nonzero: AtomicBool,
    promote_all: AtomicBool,
    rules_sources_changed: bool,
    current_rules_fp: [u8; 8],
    hot_shaders: RwLock<HashSet<u64>>,
    /// Hot shaders marked during the live session (`mark_hot_shaders`), preserved
    /// across `reconcile_hot_shaders` so live draws are never wiped by `listed()`.
    runtime_hot: RwLock<HashSet<u64>>,
    /// Memoized `rules_hash8` by 64-bit container hash so `listed()` avoids
    /// repeatedly zlib-decompressing shared cold shaders when rules sources change.
    rules_cache: RwLock<HashMap<u64, [u8; 8]>>,
    dirty_replacements: HashSet<(u64, u8)>,
    current_replacements: HashMap<(u64, u8), [u8; 16]>,
    replacements_committed: AtomicBool,
    index: Mutex<(DiskIndex, bool)>,
}

static STATE: OnceLock<Runtime> = OnceLock::new();
static FLUSHING: Mutex<()> = Mutex::new(());

fn diff_replacements(
    saved: &HashMap<(u64, u8), [u8; 16]>,
    current: &HashMap<(u64, u8), [u8; 16]>,
) -> HashSet<(u64, u8)> {
    let mut dirty = HashSet::new();
    for (&k, &fp) in current {
        if saved.get(&k) != Some(&fp) {
            dirty.insert(k);
        }
    }
    for &k in saved.keys() {
        if !current.contains_key(&k) {
            dirty.insert(k);
        }
    }
    dirty
}

fn load_targets(blobs_entries_dir: &Path) -> Targets {
    let path = std::env::var_os("LARP_RECOMPILE_TARGETS")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            blobs_entries_dir
                .parent()
                .unwrap_or(blobs_entries_dir)
                .join(TARGETS_FILE)
        });
    match std::fs::read_to_string(&path) {
        Ok(text) => {
            let targets = Targets::parse(&text);
            if !targets.is_empty() {
                tracing::info!(
                    path = %path.display(),
                    hashes = targets.by_hash.len(),
                    stages = targets.by_stage.len(),
                    all_rev = targets.all_rev,
                    "pipeline incremental cache: loaded recompile targets"
                );
            }
            targets
        }
        Err(_) => Targets::default(),
    }
}

pub(crate) fn ensure_loaded() {
    if !enabled() || STATE.get().is_some() {
        return;
    }
    let Some(dir) = super::blobs::entries_dir() else {
        return;
    };
    let env_id = super::manifest::env_identity_for_dir(dir);
    let _ = load(dir, *crate::shader_cache::strict_build(), env_id);
}

pub(crate) fn set_promote_all(all: bool) {
    if let Some(rt) = STATE.get() {
        rt.promote_all.store(all, Relaxed);
    }
}

/// Replaces the persisted `hot_shaders` set with the exact set of genuinely
/// hot shaders identified by `listed()` (`drawn-pipelines.txt` + compute + quad
/// variants), cleaning up any cold shaders previously marked during `--all`.
pub(crate) fn reconcile_hot_shaders(mut exact_hot: HashSet<u64>) {
    let Some(rt) = STATE.get() else { return };
    if exact_hot.is_empty() {
        return;
    }
    {
        let live = rt.runtime_hot.read().unwrap_or_else(|e| e.into_inner());
        exact_hot.extend(live.iter().copied());
    }
    {
        let mut hot = rt.hot_shaders.write().unwrap_or_else(|e| e.into_inner());
        if *hot == exact_hot {
            return;
        }
        *hot = exact_hot.clone();
    }
    let mut guard = rt.index.lock().unwrap_or_else(|e| e.into_inner());
    if guard.0.hot_shaders != exact_hot {
        guard.0.hot_shaders = exact_hot;
        guard.1 = true;
    }
}

pub(crate) fn mark_hot_shaders(shaders: &[Arc<super::Shader>]) {
    let Some(rt) = STATE.get() else { return };
    let mut to_add = Vec::new();
    {
        let hot = rt.hot_shaders.read().unwrap_or_else(|e| e.into_inner());
        let live = rt.runtime_hot.read().unwrap_or_else(|e| e.into_inner());
        for s in shaders {
            if let Some(h) = parse_hash16(&s.hash)
                && (!hot.contains(&h) || !live.contains(&h))
            {
                to_add.push(h);
            }
        }
    }
    if to_add.is_empty() {
        return;
    }
    {
        let mut live = rt.runtime_hot.write().unwrap_or_else(|e| e.into_inner());
        for &h in &to_add {
            live.insert(h);
        }
    }
    {
        let mut hot = rt.hot_shaders.write().unwrap_or_else(|e| e.into_inner());
        for &h in &to_add {
            hot.insert(h);
        }
    }
    let mut guard = rt.index.lock().unwrap_or_else(|e| e.into_inner());
    let mut changed = false;
    for h in to_add {
        if guard.0.hot_shaders.insert(h) {
            changed = true;
        }
    }
    if changed {
        guard.1 = true;
    }
}

fn is_shader_hot_in(rt: &Runtime, shader_hash: u64) -> bool {
    rt.promote_all.load(Relaxed)
        || rt
            .hot_shaders
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .contains(&shader_hash)
}

fn rules_hash8_cached(rt: &Runtime, shader_hash: u64, container: &[u8]) -> [u8; 8] {
    if container.is_empty() {
        return [0u8; 8];
    }
    if let Some(&cached) = rt.rules_cache.read().unwrap_or_else(|e| e.into_inner()).get(&shader_hash) {
        return cached;
    }
    let h = rules_hash8(container);
    rt.rules_cache
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .insert(shader_hash, h);
    h
}

/// Initializes the incremental dependency index beside `warm-manifest-v1.bin`.
/// Returns whether the non-exe environment identity matches the on-disk cache
/// (gating cross-build `warm-manifest-v1.bin` reuse in `manifest::load`).
pub(crate) fn load(entries_dir: &Path, strict_baseline: [u8; 32], current_env_identity: [u8; 32]) -> bool {
    if !enabled() {
        return false;
    }
    if let Some(rt) = STATE.get() {
        return rt.env_matches_disk;
    }
    let path = entries_dir.join(INDEX_FILE);
    let current_replacements = crate::shader_replace::active_fingerprints();
    let targets = load_targets(entries_dir);
    let current_rules_fp = larp_shader::emit::rules_sources_fingerprint();

    let (disk, dirty, dirty_replacements, bootstrapped, env_matches_disk, rules_changed) =
        match std::fs::read(&path).ok().and_then(|b| DiskIndex::decode(&b)) {
            Some(disk) if disk.env_identity == current_env_identity => {
                let dirty_reps = diff_replacements(&disk.replacements, &current_replacements);
                let rules_changed = disk.global_rules_fp != [0u8; 8] && disk.global_rules_fp != current_rules_fp;
                let is_dirty = !dirty_reps.is_empty() || rules_changed || disk.global_rules_fp == [0u8; 8];
                (disk, is_dirty, dirty_reps, false, true, rules_changed)
            }
            Some(_) => {
                let disk = DiskIndex {
                    baseline_build: strict_baseline,
                    env_identity: current_env_identity,
                    global_rules_fp: current_rules_fp,
                    replacements: current_replacements.clone(),
                    shaders: HashMap::new(),
                    pipelines: HashMap::new(),
                    hot_shaders: HashSet::new(),
                };
                tracing::info!("pipeline incremental cache: environment settings changed, resetting cross-env reuse");
                (disk, true, HashSet::new(), true, false, false)
            }
            None => {
                let disk = DiskIndex {
                    baseline_build: strict_baseline,
                    env_identity: current_env_identity,
                    global_rules_fp: current_rules_fp,
                    replacements: current_replacements.clone(),
                    shaders: HashMap::new(),
                    pipelines: HashMap::new(),
                    hot_shaders: HashSet::new(),
                };
                (disk, true, HashSet::new(), true, false, false)
            }
        };

    let has_saved_global_nonzero = disk
        .shaders
        .values()
        .any(|e| e.target_rev != 0 || e.global_pass_digest != 0)
        || disk.pipelines.values().any(|e| e.root_digest != 0);
    let has_saved_hot_nonzero = disk.shaders.values().any(|e| e.pass_digest != 0);
    let hot_shaders = disk.hot_shaders.clone();

    tracing::info!(
        bootstrapped,
        env_matches_disk,
        rules_changed,
        shaders = disk.shaders.len(),
        pipelines = disk.pipelines.len(),
        hot_shaders = hot_shaders.len(),
        replacements = current_replacements.len(),
        dirty_replacements = dirty_replacements.len(),
        targets_active = !targets.is_empty(),
        "pipeline incremental cache: ready"
    );

    let _ = STATE.set(Runtime {
        path,
        targets,
        env_matches_disk,
        has_saved_global_nonzero: AtomicBool::new(has_saved_global_nonzero),
        has_saved_hot_nonzero: AtomicBool::new(has_saved_hot_nonzero),
        promote_all: AtomicBool::new(false),
        rules_sources_changed: rules_changed,
        current_rules_fp,
        hot_shaders: RwLock::new(hot_shaders),
        runtime_hot: RwLock::new(HashSet::new()),
        rules_cache: RwLock::new(HashMap::new()),
        dirty_replacements,
        current_replacements,
        replacements_committed: AtomicBool::new(bootstrapped),
        index: Mutex::new((disk, dirty)),
    });
    STATE.get().is_some_and(|rt| rt.env_matches_disk)
}

/// Resolves the incremental shader cache build key and whether `container` is
/// in the hot tier atomically from a single `hot_shaders` read.
pub(crate) fn resolve_shader_build_key_with_tier(
    container: &[u8],
    variant: u8,
    force_hot: Option<bool>,
    strict_build: impl FnOnce() -> &'static [u8; 32],
) -> ([u8; 32], bool) {
    if !enabled() {
        return (*strict_build(), false);
    }
    if STATE.get().is_none() && crate::host::host_if_initialized().is_some() {
        ensure_loaded();
    }
    let baseline = match STATE.get() {
        Some(rt) => rt.index.lock().unwrap_or_else(|e| e.into_inner()).0.baseline_build,
        None => *strict_build(),
    };

    let shader_hash = container_hash64(container);
    let stage_bit = container_stage_bit(container);
    let quad_bit = if variant == VARIANT_QUAD_MASKED { FEAT_USED_QUAD_MASK } else { 0 };

    let (used_features, target_rev, is_hot) = match STATE.get() {
        Some(rt) => {
            let rev = rt.targets.rev_for(shader_hash, stage_bit);
            let is_hot = force_hot.unwrap_or_else(|| is_shader_hot_in(rt, shader_hash));
            let saved_features = rt
                .index
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .0
                .shaders
                .get(&(shader_hash, variant))
                .map(|e| e.used_features);
            let features = match saved_features {
                Some(f) if (f & FEAT_STATIC_V3) != 0 => f | stage_bit | quad_bit,
                Some(old_f) => old_f | classify_container_static(container, variant == VARIANT_QUAD_MASKED) | stage_bit | quad_bit,
                None => classify_container_static(container, variant == VARIANT_QUAD_MASKED) | stage_bit | quad_bit,
            };
            (features, rev, is_hot)
        }
        None => (
            classify_container_static(container, variant == VARIANT_QUAD_MASKED) | stage_bit | quad_bit,
            0,
            force_hot.unwrap_or(false),
        ),
    };

    let pass_digest = effective_pass_digest(used_features, is_hot);
    if pass_digest == 0 && target_rev == 0 {
        return (baseline, is_hot);
    }

    let mut h = blake3::Hasher::new();
    h.update(b"VODKA-INC-SHADER-V1");
    h.update(&baseline);
    h.update(&pass_digest.to_le_bytes());
    h.update(&target_rev.to_le_bytes());
    (*h.finalize().as_bytes(), is_hot)
}

pub(crate) fn note_shader_translated(
    shader_hash: u64,
    variant: u8,
    container: &[u8],
    host: &HostShader,
    programs: &[NativeProgram],
) {
    let Some(rt) = STATE.get() else { return };
    let quad_masked = variant == VARIANT_QUAD_MASKED;
    let used_features = classify_shader_features(host, programs, quad_masked);
    let stage_bit = stage_bit_of_hw(host.stage);
    let is_hot = is_shader_hot_in(rt, shader_hash);
    let pass_digest = effective_pass_digest(used_features, is_hot);
    let global_pass_digest = feature_version_digest(used_features, &PASS_VERSION);
    let target_rev = rt.targets.rev_for(shader_hash, stage_bit);
    let output_hash = crate::shader_cache::content_hash16(host);
    let rules_hash = rules_hash8_cached(rt, shader_hash, container);
    let tier = u8::from(is_hot);

    let mut guard = rt.index.lock().unwrap_or_else(|e| e.into_inner());
    let next = ShaderEntry {
        used_features,
        pass_digest,
        global_pass_digest,
        output_hash,
        rules_hash,
        target_rev,
        tier,
    };
    if let Some(prev) = guard.0.shaders.get(&(shader_hash, variant)).copied() {
        if prev == next {
            return;
        }
        if prev.output_hash == output_hash
            && (prev.pass_digest != pass_digest
                || prev.target_rev != target_rev
                || (prev.rules_hash != [0u8; 8] && prev.rules_hash != rules_hash))
        {
            EARLY_CUTOFF_HITS.fetch_add(1, Relaxed);
        }
    }
    if next.target_rev != 0 || next.global_pass_digest != 0 {
        rt.has_saved_global_nonzero.store(true, Relaxed);
    }
    if next.pass_digest != 0 {
        rt.has_saved_hot_nonzero.store(true, Relaxed);
    }
    guard.0.shaders.insert((shader_hash, variant), next);
    guard.1 = true;
}

pub(crate) fn note_pipeline_root(
    key_hex: &str,
    stage_names: &[&str],
    host_shaders: &[&HostShader],
    content_hashes: &[[u8; 16]],
    lean: bool,
) {
    let Some(rt) = STATE.get() else { return };
    let Some(key) = hex16(key_hex) else { return };
    let mut used_root_features = classify_root_features(stage_names, host_shaders);
    if lean {
        used_root_features |= ROOT_USES_LEAN;
    }
    let root_digest = root_version_digest(used_root_features, &ROOT_VERSION);
    let shader_outputs_hash = combine_shader_outputs(content_hashes);
    let next = PipelineRootEntry {
        used_root_features,
        root_digest,
        shader_outputs_hash,
    };
    let mut guard = rt.index.lock().unwrap_or_else(|e| e.into_inner());
    if guard.0.pipelines.get(&key).copied() == Some(next) {
        return;
    }
    if next.root_digest != 0 {
        rt.has_saved_global_nonzero.store(true, Relaxed);
    }
    guard.0.pipelines.insert(key, next);
    guard.1 = true;
}

/// True Early Cutoff for warming pipelines marked dirty by a pass, rule, or
/// target change: translates/loads only the pipeline's shaders and compares
/// their combined canonical output hash against the saved manifest pipeline's
/// `shader_outputs_hash`. When identical (and root version unchanged), returns
/// `true` so `Pending::make` skips `HostPipeline::new` and D3D12 PSO compilation.
pub(crate) fn try_early_cutoff(
    key_hex: &str,
    shaders: &[Arc<super::Shader>],
    is_quad: bool,
    _is_hot: bool,
) -> bool {
    let Some(rt) = STATE.get() else { return false };
    let Some(key) = hex16(key_hex) else { return false };
    let saved_root = {
        let guard = rt.index.lock().unwrap_or_else(|e| e.into_inner());
        guard.0.pipelines.get(&key).copied()
    };
    let Some(saved_root) = saved_root else {
        return false;
    };
    if saved_root.shader_outputs_hash == [0u8; 16] {
        return false;
    }
    let want_root_digest = root_version_digest(saved_root.used_root_features, &ROOT_VERSION);
    if want_root_digest != saved_root.root_digest {
        return false;
    }
    let saved_lean = (saved_root.used_root_features & ROOT_USES_LEAN) != 0;
    let want_lean = super::host::pipeline_uses_lean_guard(shaders);
    if want_lean != saved_lean
        && (want_lean || super::host::nvidia_material_guard_matches(shaders))
    {
        return false;
    }
    let lean = want_lean || saved_lean;
    let mut content_hashes = Vec::with_capacity(shaders.len());
    for s in shaders {
        let translated = if lean {
            s.unpromoted_translated(is_quad && s.stage == "pixel")
        } else if is_quad && s.stage == "pixel" {
            s.quad_translated()
        } else {
            s.translated()
        };
        let Some(t) = translated else {
            return false;
        };
        let hash = if t.content_hash != [0u8; 16] {
            t.content_hash
        } else {
            crate::shader_cache::content_hash16(&t.host)
        };
        content_hashes.push(hash);
    }
    if content_hashes.len() != shaders.len() || content_hashes.is_empty() {
        return false;
    }
    let now_outputs_hash = combine_shader_outputs(&content_hashes);
    if now_outputs_hash == saved_root.shader_outputs_hash {
        EARLY_CUTOFF_HITS.fetch_add(1, Relaxed);
        true
    } else {
        false
    }
}

pub(crate) fn is_pipeline_dirty(
    key_hex: &str,
    shaders: &[Arc<super::Shader>],
    is_quad: bool,
    is_hot: bool,
) -> bool {
    if !enabled() {
        return false;
    }
    let Some(rt) = STATE.get() else {
        return false;
    };
    let any_global_pass_bump = PASS_VERSION.iter().any(|&v| v != 0);
    let any_hot_pass_bump = HOT_PASS_VERSION.iter().any(|&v| v != 0);
    let any_root_bump = ROOT_VERSION.iter().any(|&v| v != 0);
    let use_hot = is_hot || rt.promote_all.load(Relaxed);
    let has_any_pass_bump = any_global_pass_bump || (use_hot && any_hot_pass_bump);

    let want_lean = super::host::pipeline_uses_lean_guard(shaders);
    let lean_revert_check = !want_lean
        && larp_shader::emit::host_nvidia()
        && super::host::nvidia_material_flicker_explicit_off()
        && super::host::nvidia_material_guard_matches(shaders);
    let nvidia_hot_float = use_hot
        && larp_shader::emit::host_nvidia()
        && !larp_shader::emit::host_float_explicitly_set();
    if rt.dirty_replacements.is_empty()
        && rt.targets.is_empty()
        && !has_any_pass_bump
        && !any_root_bump
        && !rt.rules_sources_changed
        && !rt.has_saved_global_nonzero.load(Relaxed)
        && !(use_hot && rt.has_saved_hot_nonzero.load(Relaxed))
        && !nvidia_hot_float
        && !want_lean
        && !lean_revert_check
    {
        return false;
    }

    // Snapshot saved shader/pipeline metadata under the lock, then release
    // `rt.index` BEFORE running GFX10 static decoding or `rules_hash8`.
    let parsed_shaders: Vec<(Option<u64>, u8, u64, u8)> = shaders
        .iter()
        .map(|s| {
            let h = parse_hash16(&s.hash);
            let sc = stage_code_of_name(s.stage);
            let sb = stage_bit_of_name(s.stage);
            let primary_variant = if is_quad && s.stage == "pixel" {
                VARIANT_QUAD_MASKED
            } else {
                VARIANT_NORMAL
            };
            (h, sc, sb, primary_variant)
        })
        .collect();
    let pip_key = hex16(key_hex);
    let (saved_entries, saved_root) = {
        let guard = rt.index.lock().unwrap_or_else(|e| e.into_inner());
        let disk = &guard.0;
        let se: Vec<Option<ShaderEntry>> = parsed_shaders
            .iter()
            .map(|&(h, _, _, var)| h.and_then(|h| disk.shaders.get(&(h, var)).copied()))
            .collect();
        let sr = pip_key.and_then(|k| disk.pipelines.get(&k).copied());
        (se, sr)
    };

    let saved_lean = saved_root.is_some_and(|r| (r.used_root_features & ROOT_USES_LEAN) != 0);
    if (want_lean && !saved_lean) || (lean_revert_check && saved_lean) {
        DIRTY_PIPELINES.fetch_add(1, Relaxed);
        return true;
    }
    if nvidia_hot_float
        && (saved_root.is_none() || saved_entries.iter().any(|e| e.is_some_and(|e| e.tier == 0)))
    {
        DIRTY_PIPELINES.fetch_add(1, Relaxed);
        return true;
    }
    let mut dirty = false;
    let mut pending_static_updates: Vec<((u64, u8), u64, [u8; 8])> = Vec::new();
    for ((s, &(h_opt, sc, sb, primary_variant)), saved_entry) in shaders.iter().zip(&parsed_shaders).zip(saved_entries) {
        let Some(h) = h_opt else {
            dirty = true;
            break;
        };
        if rt.dirty_replacements.contains(&(h, sc)) {
            dirty = true;
            break;
        }
        let saved_rev = saved_entry.map_or(0, |e| e.target_rev);
        let want_rev = rt.targets.rev_for(h, sb);
        if want_rev != saved_rev {
            dirty = true;
            break;
        }
        let mut computed_rules: Option<[u8; 8]> = None;
        if rt.rules_sources_changed && !s.container.is_empty() {
            let now_rules = rules_hash8_cached(rt, h, &s.container);
            computed_rules = Some(now_rules);
            let prev_rules = saved_entry.map_or([0u8; 8], |e| e.rules_hash);
            if prev_rules == [0u8; 8] {
                if now_rules != [0u8; 8] {
                    dirty = true;
                    break;
                }
            } else if prev_rules != now_rules {
                dirty = true;
                break;
            }
        }
        let saved_digest = match saved_entry {
            Some(e) if use_hot => e.pass_digest,
            Some(e) => e.global_pass_digest,
            None => 0,
        };
        if has_any_pass_bump || saved_digest != 0 {
            let quad_bit = if primary_variant == VARIANT_QUAD_MASKED {
                FEAT_USED_QUAD_MASK
            } else {
                0
            };
            let features = match saved_entry {
                Some(e) if (e.used_features & FEAT_STATIC_V3) != 0 => e.used_features | sb | quad_bit,
                other => {
                    let static_f = if !s.container.is_empty() {
                        classify_container_static(&s.container, primary_variant == VARIANT_QUAD_MASKED)
                    } else {
                        ALL_CAPABILITY_BITS
                    };
                    let merged = other.map_or(0, |e| e.used_features) | static_f | sb | quad_bit;
                    if !s.container.is_empty() {
                        let rhash = computed_rules.unwrap_or_else(|| rules_hash8_cached(rt, h, &s.container));
                        pending_static_updates.push(((h, primary_variant), merged, rhash));
                    }
                    merged
                }
            };
            let want_digest = if use_hot {
                effective_pass_digest(features, true)
            } else {
                feature_version_digest(features, &PASS_VERSION)
            };
            if want_digest != saved_digest {
                dirty = true;
                break;
            }
        }
    }

    if !dirty && (any_root_bump || rt.has_saved_global_nonzero.load(Relaxed)) && pip_key.is_some() {
        let saved_rd = saved_root.map_or(0, |e| e.root_digest);
        let root_feats = match saved_root {
            Some(e) => e.used_root_features,
            None => {
                let mut rf = 0u32;
                for s in shaders {
                    rf |= root_stage_bit_of_name(s.stage);
                }
                rf | ROOT_HAS_STATIC_SAMPLERS | ROOT_USES_SLOT_STRIDES | ROOT_USES_SLOT_SHIFTS
            }
        };
        let want_rd = root_version_digest(root_feats, &ROOT_VERSION);
        if want_rd != saved_rd {
            dirty = true;
        }
    }

    if !pending_static_updates.is_empty() {
        let mut guard = rt.index.lock().unwrap_or_else(|e| e.into_inner());
        for (k, merged_features, rhash) in pending_static_updates {
            let entry = guard.0.shaders.entry(k).or_default();
            let next_features = entry.used_features | merged_features;
            let update_rules = entry.rules_hash == [0u8; 8] && rhash != [0u8; 8];
            if entry.used_features != next_features || update_rules {
                entry.used_features = next_features;
                if update_rules {
                    entry.rules_hash = rhash;
                }
                guard.1 = true;
            }
        }
    }

    if dirty {
        DIRTY_PIPELINES.fetch_add(1, Relaxed);
    }
    dirty
}

pub(crate) fn flush(commit_replacements: bool) -> Option<io::Result<usize>> {
    let rt = STATE.get()?;
    let _one = FLUSHING.lock().unwrap_or_else(|e| e.into_inner());
    let (bytes, count) = {
        let mut guard = rt.index.lock().unwrap_or_else(|e| e.into_inner());
        if commit_replacements && !rt.replacements_committed.load(Relaxed) {
            guard.0.replacements = rt.current_replacements.clone();
            guard.0.global_rules_fp = rt.current_rules_fp;
            guard.1 = true;
            rt.replacements_committed.store(true, Relaxed);
        } else if commit_replacements && guard.0.global_rules_fp != rt.current_rules_fp {
            guard.0.global_rules_fp = rt.current_rules_fp;
            guard.1 = true;
        }
        if !guard.1 {
            return None;
        }
        guard.1 = false;
        (guard.0.encode(), guard.0.shaders.len())
    };
    match write_whole(&rt.path, &bytes) {
        Ok(()) => {
            tracing::debug!(
                shaders = count,
                dirty_pipelines = DIRTY_PIPELINES.load(Relaxed),
                early_cutoff_hits = EARLY_CUTOFF_HITS.load(Relaxed),
                "pipeline incremental cache: index saved"
            );
            Some(Ok(count))
        }
        Err(e) => {
            rt.index.lock().unwrap_or_else(|e| e.into_inner()).1 = true;
            Some(Err(e))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feature_digest_only_changes_for_matching_bits() {
        let mut v = [0u16; 64];
        assert_eq!(feature_version_digest(FEAT_STAGE_PIXEL | FEAT_USED_FP16, &v), 0);
        v[4] = 1; // FEAT_USED_FP16
        assert_eq!(feature_version_digest(FEAT_STAGE_PIXEL, &v), 0);
        assert_ne!(feature_version_digest(FEAT_STAGE_PIXEL | FEAT_USED_FP16, &v), 0);
        assert_eq!(
            feature_version_digest(FEAT_STAGE_PIXEL | FEAT_USED_FP16 | FEAT_STATIC_V3, &v),
            feature_version_digest(FEAT_STAGE_PIXEL | FEAT_USED_FP16, &v),
        );
    }

    #[test]
    fn tiered_hot_promotion_is_monotonic() {
        let global = [0u16; 64];
        let mut hot = [0u16; 64];
        hot[3] = 2; // FEAT_STAGE_MESH
        assert_eq!(feature_version_digest_tiered(FEAT_STAGE_MESH, &global, &hot, false), 0);
        let d_hot = feature_version_digest_tiered(FEAT_STAGE_MESH, &global, &hot, true);
        assert_ne!(d_hot, 0);
        let mut promoted = [0u16; 64];
        promoted[3] = 2;
        assert_eq!(feature_version_digest_tiered(FEAT_STAGE_MESH, &promoted, &hot, true), d_hot);
    }

    #[test]
    fn disk_index_v3_round_trips() {
        let mut idx = DiskIndex {
            baseline_build: [0x11; 32],
            env_identity: [0x22; 32],
            global_rules_fp: [0x33; 8],
            ..DiskIndex::default()
        };
        idx.replacements.insert((0xdeadbeef_cafebabe, 2), [0x44; 16]);
        idx.shaders.insert(
            (0x12345678_9abcdef0, VARIANT_NORMAL),
            ShaderEntry {
                used_features: FEAT_STAGE_MESH | FEAT_USED_MESH_FOLDABLE | FEAT_STATIC_V3,
                pass_digest: 77,
                global_pass_digest: 0,
                output_hash: [0x55; 16],
                rules_hash: [0x66; 8],
                target_rev: 2,
                tier: 1,
            },
        );
        idx.pipelines.insert(
            [0x77; 16],
            PipelineRootEntry {
                used_root_features: ROOT_STAGE_MESH | ROOT_HAS_STATIC_SAMPLERS,
                root_digest: 0,
                shader_outputs_hash: [0x88; 16],
            },
        );
        idx.hot_shaders.insert(0x12345678_9abcdef0);
        let enc = idx.encode();
        let dec = DiskIndex::decode(&enc).expect("v3 decodes");
        assert_eq!(dec, idx);
    }

    #[test]
    fn targets_parse_and_diff_replacements_work() {
        let t = Targets::parse("# comment\nstage:mesh rev=3\n0123456789abcdef rev=5\n");
        assert_eq!(t.rev_for(0x0123456789abcdef, FEAT_STAGE_PIXEL), 5);
        assert_eq!(t.rev_for(0x9999999999999999, FEAT_STAGE_MESH), 3);
        assert_eq!(t.rev_for(0x9999999999999999, FEAT_STAGE_PIXEL), 0);

        let mut a = HashMap::new();
        let mut b = HashMap::new();
        a.insert((1, 2), [1; 16]);
        b.insert((1, 2), [1; 16]);
        b.insert((2, 3), [2; 16]);
        let dirty = diff_replacements(&a, &b);
        assert_eq!(dirty.len(), 1);
        assert!(dirty.contains(&(2, 3)));
    }
}
