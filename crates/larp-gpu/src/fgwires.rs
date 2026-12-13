//! Wire meshes (chain-link fences) in DLSS frame generation's frames.
//!
//! Frame generation is given one depth and one motion vector a render pixel. A mesh's wires are thinner than two of
//! them, so through a mesh neighbouring pixels are wire and background in turn, each with its own depth and its own
//! motion, and where the two move apart (a pan past a fence in front of anything farther) the generated frames
//! break up: what is behind the mesh is smeared into the wires. Given a depth with the wires taken out of it inside
//! a mesh ([`Context::prepare`]), frame generation carries what is behind the mesh as one surface (the error behind
//! the wires fell by a third, measured on the title's frames). Done to every thin thing it broke up cables and palm
//! fronds, so it is done only where thin texels are dense.
//!
//! Port of larpcity/larp#4323 (`fgwires`, mjnhbg3), the depth part only: VODKA's DLSS frame generation is
//! Streamline's, which makes and shows its frames itself, so larp's redraw of the wires over NGX's frames has
//! nothing to draw on.
//! The copy of the title's depth is left as it is: the depth for frame generation is a texture of ours, written on
//! the list that tags it (`crate::dlssfg`, which Streamline copies there).
//!
//! The passes are three a frame at render size, each working on a tile of texels and those around it in
//! groupshared memory. The masks between them are a bit a texel.
//!
//! `LARP_FG_WIRES=1` turns it on (off unless set, as in larp). Off, nothing of this module is made or recorded and
//! frame generation is given the title's depth as before. The shaders are compiled by `D3DCompile` when the first context
//! is made; a failure there makes no context, said once, and frame generation goes on without this.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use crate::host::transition;

const SOURCE: &str = include_str!("fgwires.hlsl");

/// The passes, by the shader's PASS number.
const THIN: usize = 0;
const BOX: usize = 1;
const MESH: usize = 2;
const PASSES: usize = 3;

/// The side of the square of texels each pass's thread group does (`TILE` in the shader): a mask's word wide.
const TILE: u32 = 32;

/// Descriptors in one pass's table: t0-t1, then u0.
const SRVS: u32 = 2;
const UAVS: u32 = 1;
const TABLE: u32 = SRVS + UAVS;

/// Tables in our heap, used as a ring: each lasts until its list has run. A frame takes 4.
const TABLES: u32 = 256;

/// The constants' 32-bit values (`Constants` in the shader).
const CONSTANTS: u32 = 9;

const F_DEPTH_INVERTED: u32 = 1;

// The box pass's modes.
const DENSITY: u32 = 0;
const LEAST: u32 = 1;

/// The widest square the box and mesh passes count over: texels each side of its middle (`BOX_MOST` in the shader).
const BOX_MOST: i32 = 12;

/// The state our textures are in between the passes that write them: a shader's read outside the pixel stage, which
/// is also what the depth copy rests in (`crate::dlssfg` `INPUT_REST`).
const REST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

/// `LARP_FG_WIRES`: off unless set to an on word (`1`, `on`, `true`, `yes` or larp's `depth`).
fn enabled_of(value: Option<&std::ffi::OsStr>) -> bool {
    value.is_some_and(|v| matches!(v.to_string_lossy().trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes" | "depth"))
}

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = enabled_of(std::env::var_os("LARP_FG_WIRES").as_deref());
        tracing::info!(on, "frame generation: wire meshes taken out of its depth (LARP_FG_WIRES)");
        on
    })
}

/// A mesh's area from the thin texels: where more than 15% of the 25x25 texels around are thin (texels each side,
/// what the count is multiplied by, what that must be above); less the parts no 21x21 square fits in (a cable, a
/// railing, a tree's edge are thin and are no mesh); widened by two texels, which with the opening's own widening
/// is one by 25x25.
const DENSE: (i32, f32, f32) = (12, 1.0 / 625.0, 0.15);
const OPENED: i32 = 10;
const WIDENED: i32 = 12;
const _: () = assert!(DENSE.0 <= BOX_MOST && OPENED <= BOX_MOST && WIDENED <= BOX_MOST);

/// `Constants` in the shader.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Constants {
    rsz: [u32; 2],
    near: f32,
    far: f32,
    flags: u32,
    radius: i32,
    mode: u32,
    scale: f32,
    above: f32,
}
const _: () = assert!(size_of::<Constants>() == CONSTANTS as usize * 4);

/// A frame's depth, as [`crate::dlssfg`] has it.
pub(crate) struct Guides<'a> {
    /// Our copy of the title's, in [`REST`]; left in it.
    pub depth: &'a ID3D12Resource,
    /// The part of it in use.
    pub render: [u32; 2],
    /// The two plane distances, in either order.
    pub planes: [f32; 2],
    pub depth_inverted: bool,
}

/// The root signature, the pipelines and the heap, made once for the run.
struct Shared {
    root: ID3D12RootSignature,
    pipelines: Vec<ID3D12PipelineState>,
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Shared {}
// SAFETY: as above.
unsafe impl Sync for Shared {}

fn shared(device: &ID3D12Device) -> Result<&'static Shared, String> {
    static SHARED: OnceLock<Result<Shared, String>> = OnceLock::new();
    SHARED.get_or_init(|| Shared::new(device)).as_ref().map_err(Clone::clone)
}

/// One pass's code.
fn compile(pass: usize) -> Result<Vec<u8>, String> {
    let source = format!("#define PASS {pass}\n#define TILE {TILE}\n{SOURCE}");
    crate::host::compile(&source, windows::core::s!("main"), windows::core::s!("cs_5_1"))
        .map_err(|e| format!("its pass {pass} did not compile ({e})"))
}

impl Shared {
    fn new(device: &ID3D12Device) -> Result<Shared, String> {
        let range = |kind, count, at| D3D12_DESCRIPTOR_RANGE {
            RangeType: kind,
            NumDescriptors: count,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: at,
        };
        let ranges = [range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, SRVS, 0), range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, UAVS, SRVS)];
        let params = [
            crate::host::root_param_constants(0, CONSTANTS),
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: ranges.len() as u32,
                        pDescriptorRanges: ranges.as_ptr(),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
            ..Default::default()
        };
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: the description points at the live parameters and ranges; the blob's bytes are used before it is
        // dropped; plain heap creation.
        let (root, views) = unsafe {
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
                .map_err(|e| format!("its root signature ({e})"))?;
            let blob = blob.ok_or("its root signature (no blob)")?;
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            let root: ID3D12RootSignature =
                device.CreateRootSignature(0, bytes).map_err(|e| format!("its root signature ({e})"))?;
            let views: ID3D12DescriptorHeap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: TABLE * TABLES,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .map_err(|e| format!("its heap ({e})"))?;
            (root, views)
        };
        let started = std::time::Instant::now();
        let mut pipelines = Vec::with_capacity(PASSES);
        for pass in 0..PASSES {
            let code = compile(pass)?;
            // SAFETY: the description points at the live code and root signature through the call.
            let pso = unsafe {
                device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                    ..Default::default()
                })
            }
            .map_err(|e| format!("its pass {pass}'s pipeline ({e})"))?;
            pipelines.push(pso);
        }
        tracing::info!(ms = started.elapsed().as_millis() as u64, "frame generation: the wire meshes' {PASSES} passes compiled");
        // SAFETY: plain queries of a live heap and device.
        unsafe {
            Ok(Shared {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: device.GetDescriptorHandleIncrementSize(kind),
                views,
                root,
                pipelines,
                next: AtomicU32::new(0),
            })
        }
    }

    /// Records one pass over `size`: `inputs` at t0 on and `outputs` at u0 on, each with the format it is seen in.
    /// The inputs are in the state of a shader's read, the outputs in that of unordered access.
    #[allow(clippy::too_many_arguments)]
    fn pass(
        &self,
        device: &ID3D12Device,
        list: &ID3D12GraphicsCommandList,
        pass: usize,
        constants: &Constants,
        inputs: &[(&ID3D12Resource, DXGI_FORMAT)],
        outputs: &[(&ID3D12Resource, DXGI_FORMAT)],
        size: [u32; 2],
    ) {
        let slot = self.next.fetch_add(1, Relaxed) % TABLES * TABLE;
        let cpu = |at: u32| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: self.cpu + ((slot + at) * self.step) as usize };
        // A place nothing is bound at holds a null view: what an earlier use of the table left there may be gone.
        for at in 0..SRVS {
            let bound = inputs.get(at as usize);
            let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: bound.map_or(DXGI_FORMAT_R8_UNORM, |(_, format)| *format),
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
                },
            };
            // SAFETY: a live resource or none, and a slot of our heap.
            unsafe { device.CreateShaderResourceView(bound.map(|(resource, _)| *resource), Some(&desc), cpu(at)) };
        }
        for at in 0..UAVS {
            let bound = outputs.get(at as usize);
            let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: bound.map_or(DXGI_FORMAT_R8_UNORM, |(_, format)| *format),
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV { MipSlice: 0, PlaneSlice: 0 } },
            };
            // SAFETY: as above.
            unsafe {
                device.CreateUnorderedAccessView(bound.map(|(resource, _)| *resource), None::<&ID3D12Resource>, Some(&desc), cpu(SRVS + at));
            }
        }
        // SAFETY: an open list with our heap and root signature set ([`Context::prepare`]); our pipeline; the table
        // written above; resources that live until the list has run (the context's and the caller's, kept by the
        // caller until then).
        unsafe {
            list.SetPipelineState(&self.pipelines[pass]);
            list.SetComputeRoot32BitConstants(0, CONSTANTS, (constants as *const Constants).cast(), 0);
            list.SetComputeRootDescriptorTable(1, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: self.gpu + u64::from(slot * self.step) });
            list.Dispatch(size[0].div_ceil(TILE), size[1].div_ceil(TILE), 1);
        }
    }
}

/// A texture of ours of `size` and `format`, written by our passes, at rest.
fn texture(device: &ID3D12Device, size: [u32; 2], format: DXGI_FORMAT, what: &str) -> Result<ID3D12Resource, String> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size[0].max(1)),
        Height: size[1].max(1),
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: plain creation of a texture.
    unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, REST, None, &mut made) }
        .map_err(|e| format!("{what} could not be made ({e})"))?;
    let made = made.ok_or_else(|| format!("{what} could not be made"))?;
    crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, &made);
    Ok(made)
}

fn described(texture: &ID3D12Resource) -> ([u32; 2], DXGI_FORMAT) {
    // SAFETY: a live resource.
    let desc = unsafe { texture.GetDesc() };
    ([desc.Width.min(u64::from(u32::MAX)) as u32, desc.Height], desc.Format)
}

/// The format a shader reads a depth texture of `format` through.
fn read_format(format: DXGI_FORMAT) -> DXGI_FORMAT {
    match format {
        DXGI_FORMAT_D32_FLOAT | DXGI_FORMAT_R32_TYPELESS => DXGI_FORMAT_R32_FLOAT,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT | DXGI_FORMAT_R32G8X24_TYPELESS => DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
        DXGI_FORMAT_D24_UNORM_S8_UINT | DXGI_FORMAT_R24G8_TYPELESS => DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
        DXGI_FORMAT_D16_UNORM | DXGI_FORMAT_R16_TYPELESS => DXGI_FORMAT_R16_UNORM,
        other => other,
    }
}

/// The passes' textures, for a depth texture of one size.
pub(crate) struct Context {
    shared: &'static Shared,
    /// The size of the title's depth texture, and of every texture of ours.
    render: [u32; 2],
    /// The thin texels (then the opened area), and the dense ones: masks.
    masks: [ID3D12Resource; 2],
    /// The depth frame generation is given.
    depth: ID3D12Resource,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Context {}
// SAFETY: as above.
unsafe impl Sync for Context {}

/// A mask, a bit a texel: bit i of the word at (x, y) is texel (32 x + i, y).
const MASK: DXGI_FORMAT = DXGI_FORMAT_R32_UINT;
const DEPTH_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R32_FLOAT;

impl Context {
    /// A context for a depth texture like `depth`.
    pub(crate) fn make(device: &ID3D12Device, depth: &ID3D12Resource) -> Result<Context, String> {
        let shared = shared(device)?;
        let (render, _) = described(depth);
        let mask = |what| texture(device, [render[0].div_ceil(32), render[1]], MASK, what);
        Ok(Context {
            shared,
            render,
            masks: [mask("the thin texels")?, mask("the dense texels")?],
            depth: texture(device, render, DEPTH_FORMAT, "frame generation's depth")?,
        })
    }

    /// Whether the context is for a depth texture like `depth`.
    pub(crate) fn fits(&self, depth: &ID3D12Resource) -> bool {
        described(depth).0 == self.render
    }

    /// The depth frame generation is given, after [`Self::prepare`] on the same list: in [`REST`].
    pub(crate) fn depth(&self) -> &ID3D12Resource {
        &self.depth
    }

    /// Records on `list` the meshes found in the frame's depth and the depth without their wires. Err: the frame
    /// does not fit; nothing is recorded. Leaves the list's descriptor heap and compute root signature ours.
    pub(crate) fn prepare(&self, device: &ID3D12Device, list: &ID3D12GraphicsCommandList, g: &Guides) -> Result<(), String> {
        let base = self.constants(g)?;
        let (_, depth_format) = described(g.depth);
        let depth_in = (g.depth, read_format(depth_format));
        let [thin, dense] = &self.masks;
        let shared = self.shared;
        // A pass that writes textures of ours, each at rest before and after it.
        let run = |pass: usize, constants: &Constants, inputs: &[(&ID3D12Resource, DXGI_FORMAT)], output: (&ID3D12Resource, DXGI_FORMAT)| {
            // SAFETY: an open list; our texture at rest.
            unsafe { list.ResourceBarrier(&[transition(output.0, REST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]) };
            shared.pass(device, list, pass, constants, inputs, &[output], g.render);
            // SAFETY: an open list; our texture as the barrier above left it.
            unsafe { list.ResourceBarrier(&[transition(output.0, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, REST)]) };
        };
        let (radius, scale, above) = DENSE;
        // SAFETY: an open list; our heap and root signature, live for the run.
        unsafe {
            list.SetDescriptorHeaps(&[Some(shared.views.clone())]);
            list.SetComputeRootSignature(&shared.root);
        }
        run(THIN, &base, &[depth_in], (thin, MASK));
        run(BOX, &Constants { radius, mode: DENSITY, scale, above, ..base }, &[(thin, MASK)], (dense, MASK));
        // The thin texels are not read again: the opened area takes their texture.
        run(BOX, &Constants { radius: OPENED, mode: LEAST, ..base }, &[(dense, MASK)], (thin, MASK));
        run(MESH, &Constants { radius: WIDENED, ..base }, &[(thin, MASK), depth_in], (&self.depth, DEPTH_FORMAT));
        Ok(())
    }

    /// What every pass of a frame is told. Err: the frame's size or planes are none the passes can work with.
    fn constants(&self, g: &Guides) -> Result<Constants, String> {
        let within = |part: [u32; 2], whole: [u32; 2]| part[0] != 0 && part[1] != 0 && part[0] <= whole[0] && part[1] <= whole[1];
        if !within(g.render, self.render) {
            return Err(format!(
                "the frame (render {}x{}) does not fit its textures ({}x{})",
                g.render[0], g.render[1], self.render[0], self.render[1]
            ));
        }
        let (near, far) = (g.planes[0].min(g.planes[1]), g.planes[0].max(g.planes[1]));
        if !(near > 0.0 && far > near) {
            return Err(format!("the frame's planes ({} and {}) are no camera's", g.planes[0], g.planes[1]));
        }
        Ok(Constants { rsz: g.render, near, far, flags: if g.depth_inverted { F_DEPTH_INVERTED } else { 0 }, ..Default::default() })
    }
}

pub(crate) fn said_failed(why: &str) {
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Relaxed) {
        tracing::warn!("frame generation: wire meshes are left as they are: {why} (said once)");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn off_unless_the_switch_turns_it_on() {
        let of = |v: &str| enabled_of(Some(std::ffi::OsStr::new(v)));
        assert!(!enabled_of(None));
        for off in ["", "0", "off", "false", "no", " OFF ", "both"] {
            assert!(!of(off), "{off:?}");
        }
        for on in ["1", "on", "true", "yes", " On ", "depth"] {
            assert!(of(on), "{on:?}");
        }
    }

    /// The area's rules are the ones measured on the title's frames: a change here is a change of what was
    /// measured, not a tidy-up.
    #[test]
    fn a_meshs_area_is_dense_thin_texels_opened_and_widened() {
        // 25x25 texels, more than 15% of them thin.
        let (radius, scale, above) = DENSE;
        assert_eq!((radius * 2 + 1, scale, above), (25, 1.0 / 625.0, 0.15));
        // Opened by 21x21: the erosion, and a widening of 21x21 and then 5x5, which is one of 25x25.
        assert_eq!(OPENED * 2 + 1, 21);
        assert_eq!(WIDENED * 2 + 1, 21 + 5 - 1);
        // The shader's tiles are as wide as the squares need.
        assert!(SOURCE.contains(&format!("#define BOX_MOST {BOX_MOST}")));
    }

    #[test]
    fn every_pass_compiles() {
        for pass in 0..PASSES {
            let code = compile(pass).unwrap_or_else(|why| panic!("{why}"));
            assert!(!code.is_empty());
        }
    }
}
