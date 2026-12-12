"""WGPU planar-YUV renderer.

Three single-channel textures (Y, U, V) at full canvas resolution, one
fragment shader doing BT.709 *full-range* YUV→RGB, one full-screen
triangle. That's all.

Each tile's planes get written into a horizontal slice of the textures
via `upload_tile`; we don't allocate or compose a CPU-side full-canvas
buffer. Apple's HEVC RExt 4:4:4 source stays 4:4:4 end-to-end.

Letterboxing: `draw` scales the decoded content (`content_dims`) by a
single uniform factor to fit the target surface, then centers it, so the
on-screen aspect always matches the decoded aspect — the image is never
stretched. Bars appear (centered, symmetric) whenever the window aspect
differs from the content aspect; the window fills completely when they
match. This covers both cases: (a) the window resized to an aspect the
canvas doesn't share, and (b) the host fell back to a real frame smaller
than the advertised canvas (encoded into the top-left with the rest left
as unwritten black padding, which `uv_scale` also crops out of sampling).
"""
from __future__ import annotations

import logging
import os

import numpy as np
import wgpu

# Opt-in cursor-overlay diagnostics. Set ISS_CURSOR_DEBUG=1 to log, on a
# throttle, why the overlay did or didn't draw each frame.
_CURSOR_DEBUG = os.environ.get("ISS_CURSOR_DEBUG") == "1"

# Upscale filter for the video. "sharp" (default) = sharp-bilinear: crisp
# texel edges when the stream is magnified (pixel-exact at integer ratios such
# as a 1x host shown on a 2x Retina window). "linear" = plain bilinear (the
# previous, softer behaviour). No effect at 1:1 or when downscaling.
_SHARP_UPSCALE = os.environ.get("ISS_SCALE_FILTER", "sharp").lower() != "linear"


def _sharpen_amount() -> "float | None":
    """ISS_SHARPEN: edge sharpening strength, 0 (off) to 1 (strongest).
    ~0.3–0.6 tightens 1x host text shown on a Retina window; higher values
    also make compression noise more visible. None when unset (or invalid):
    the renderer then picks `_auto_sharpen` from the live magnification."""
    raw = os.environ.get("ISS_SHARPEN", "").strip()
    if not raw:
        return None
    try:
        return min(1.0, max(0.0, float(raw)))
    except ValueError:
        log.warning("ignoring ISS_SHARPEN=%r (expected a number 0..1)", raw)
        return None


# Default sharpening when ISS_SHARPEN is unset: on only while the stream is
# magnified (e.g. a 1x / 100% host on a Retina window, 2 screen px per host
# px), where macOS's greyscale anti-aliasing ramps get doubled in width and
# text reads soft. 1:1 and downscaled views are left untouched.
_AUTO_SHARPEN = 0.3
_AUTO_SHARPEN_MIN_MAGNIFY = 1.5


def _auto_sharpen(magnify_x: float, magnify_y: float) -> float:
    if min(magnify_x, magnify_y) >= _AUTO_SHARPEN_MIN_MAGNIFY:
        return _AUTO_SHARPEN
    return 0.0


log = logging.getLogger(__name__)


WGSL = """
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

// uv_scale maps the viewport's [0,1] sampling range onto just the
// decoded-content sub-region of the LUMA texture, cropping out any black
// padding the encoder left when the real frame is smaller than the
// allocated canvas. (1,1) = sample the whole texture.
// chroma_scale is uv_scale shrunk by the chroma subsample ratio (== uv_scale
// for 4:4:4; half for 4:2:0). H.264/AVC is 4:2:0, so its half-res chroma is
// written into the top-left of the full-size U/V textures; chroma_scale makes
// the shader sample just that sub-region and the bilinear sampler upsamples
// chroma to luma resolution — no CPU 4:2:0→4:4:4 upsample needed.
// uv_offset shifts the sampling origin so we can show an arbitrary sub-rect of
// the canvas (not just the top-left content crop): used to present ONE host
// monitor out of a combined multi-display canvas (--display N). Default (0,0)
// samples from the top-left, i.e. the whole content — unchanged behavior.
struct Uniforms {
    uv_scale: vec2<f32>,
    uv_offset: vec2<f32>,
    chroma_scale: vec2<f32>,
    chroma_offset: vec2<f32>,
    // Screen px per luma / chroma texel, for sharp_uv. (1,1) = plain bilinear.
    luma_sharp: vec2<f32>,
    chroma_sharp: vec2<f32>,
    // x = edge sharpening amount 0..1 (0 = off); y/zw unused padding.
    sharpen: vec4<f32>,
};
@group(0) @binding(4) var<uniform> U: Uniforms;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VsOut {
    // One triangle that covers the viewport. UV maps so the visible
    // area [0,1]x[0,1] aligns with the texture.
    let xy = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    let uv = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 1.0),
        vec2<f32>(2.0, 1.0),
        vec2<f32>(0.0, -1.0),
    );
    var o: VsOut;
    o.pos = vec4<f32>(xy[i], 0.0, 1.0);
    o.uv = uv[i];
    return o;
}

@group(0) @binding(0) var y_tex: texture_2d<f32>;
@group(0) @binding(1) var u_tex: texture_2d<f32>;
@group(0) @binding(2) var v_tex: texture_2d<f32>;
@group(0) @binding(3) var samp: sampler;

// Sharp-bilinear upscale. `s` = screen pixels per texel on each axis. Inside
// each texel the sample snaps to the texel centre (exact source value, like
// nearest); only the outermost ~1 screen pixel at each texel boundary blends
// to the neighbour (like bilinear). At an exact integer ratio (e.g. a 1x host
// on a 2x Retina window) every fragment centre lands in a flat region, so the
// result is pixel-exact nearest; at fractional ratios edges stay crisp without
// nearest's uneven, shimmering stroke widths. s <= 1 (1:1 or downscale) is a
// no-op: plain bilinear, identical to the previous behaviour.
fn sharp_uv(uv: vec2<f32>, dims: vec2<f32>, s: vec2<f32>) -> vec2<f32> {
    let k = max(s, vec2<f32>(1.0, 1.0));
    let texel = uv * dims;
    let d = fract(texel) - 0.5;
    let region = vec2<f32>(0.5, 0.5) - 0.5 / k;
    let f = (d - clamp(d, -region, region)) * k + 0.5;
    return (floor(texel) + f) / dims;
}

// Edge sharpening on luma: a local contrast stretch at SOURCE texel spacing
// (so a magnified stream is sharpened once per host pixel). Takes the min/max
// over a radius-2 cross and pushes the pixel along an S-curve within that
// range, steepening the grey anti-aliasing ramps of 1x host text toward the
// adjacent ink/paper. The result never leaves [min, max], so there is no
// halo/ringing; a low-range gate leaves flat areas and faint compression noise
// alone. (CAS-style sharpeners skip full-contrast edges, i.e. exactly black
// text on white, which is why this is not CAS.) `amount` 0 = off; the branch
// is uniform since U is a uniform buffer.
fn sharpen_luma(t: texture_2d<f32>, sp: sampler, uv: vec2<f32>, c: f32,
                amount: f32) -> f32 {
    if (amount <= 0.0) {
        return c;
    }
    let px = 1.0 / vec2<f32>(textureDimensions(t));
    let dx = vec2<f32>(px.x, 0.0);
    let dy = vec2<f32>(0.0, px.y);
    let a = textureSampleLevel(t, sp, uv - dx, 0.0).r;
    let b = textureSampleLevel(t, sp, uv + dx, 0.0).r;
    let d = textureSampleLevel(t, sp, uv - dy, 0.0).r;
    let e = textureSampleLevel(t, sp, uv + dy, 0.0).r;
    let a2 = textureSampleLevel(t, sp, uv - 2.0 * dx, 0.0).r;
    let b2 = textureSampleLevel(t, sp, uv + 2.0 * dx, 0.0).r;
    let d2 = textureSampleLevel(t, sp, uv - 2.0 * dy, 0.0).r;
    let e2 = textureSampleLevel(t, sp, uv + 2.0 * dy, 0.0).r;
    let mn = min(min(min(c, a), min(b, d)), min(min(e, a2), min(b2, min(d2, e2))));
    let mx = max(max(max(c, a), max(b, d)), max(max(e, a2), max(b2, max(d2, e2))));
    let range = mx - mn;
    if (range < 1e-3) {
        return c;
    }
    let x = clamp((c - mn) / range, 0.0, 1.0);
    let s1 = x * x * (3.0 - 2.0 * x);
    let s2 = s1 * s1 * (3.0 - 2.0 * s1);
    // amount 0..0.5 blends toward one smoothstep, 0.5..1 toward two.
    let k = clamp(amount, 0.0, 1.0) * 2.0;
    let curve = select(mix(s1, s2, k - 1.0), mix(x, s1, k), k <= 1.0);
    let gate = smoothstep(0.04, 0.16, range);
    return mn + mix(x, curve, gate) * range;
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    let luv = sharp_uv(in.uv * U.uv_scale + U.uv_offset,
                       vec2<f32>(textureDimensions(y_tex)), U.luma_sharp);
    let cuv = sharp_uv(in.uv * U.chroma_scale + U.chroma_offset,
                       vec2<f32>(textureDimensions(u_tex)), U.chroma_sharp);
    let y  = sharpen_luma(y_tex, samp, luv,
                      textureSample(y_tex, samp, luv).r, U.sharpen.x);
    let cb = textureSample(u_tex, samp, cuv).r - 0.5;
    let cr = textureSample(v_tex, samp, cuv).r - 0.5;
    let r = y + 1.5748   * cr;
    let g = y - 0.187324 * cb - 0.468124 * cr;
    let b = y + 1.8556   * cb;
    return vec4<f32>(r, g, b, 1.0);
}
"""


# Biplanar variant: chroma comes from ONE rg8unorm texture carrying the
# interleaved UV plane verbatim (Apple nv24 `v is None` passthrough — the
# native VideoToolbox decoder and libav's nv24 path both emit it). Texel
# .r = Cb (U), .g = Cr (V). Deinterleaving here — a free GPU texture fetch —
# instead of on the CPU removes the single biggest cost in the live decode
# pipeline (~half a core at 4-tile/60fps). Same
# BT.709 full-range matrix and uv_scale crop as the planar shader.
WGSL_BIPLANAR = """
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};
// Shares planar geometry, including subsampled chroma coordinates.
struct Uniforms {
    uv_scale: vec2<f32>,
    uv_offset: vec2<f32>,
    chroma_scale: vec2<f32>,
    chroma_offset: vec2<f32>,
    // Screen px per luma / chroma texel, for sharp_uv. (1,1) = plain bilinear.
    luma_sharp: vec2<f32>,
    chroma_sharp: vec2<f32>,
    // x = edge sharpening amount 0..1 (0 = off); y/zw unused padding.
    sharpen: vec4<f32>,
};
@group(0) @binding(3) var<uniform> U: Uniforms;

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VsOut {
    let xy = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    let uv = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 1.0),
        vec2<f32>(2.0, 1.0),
        vec2<f32>(0.0, -1.0),
    );
    var o: VsOut;
    o.pos = vec4<f32>(xy[i], 0.0, 1.0);
    o.uv = uv[i];
    return o;
}

@group(0) @binding(0) var y_tex: texture_2d<f32>;
@group(0) @binding(1) var uv_tex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;

// Sharp-bilinear upscale. `s` = screen pixels per texel on each axis. Inside
// each texel the sample snaps to the texel centre (exact source value, like
// nearest); only the outermost ~1 screen pixel at each texel boundary blends
// to the neighbour (like bilinear). At an exact integer ratio (e.g. a 1x host
// on a 2x Retina window) every fragment centre lands in a flat region, so the
// result is pixel-exact nearest; at fractional ratios edges stay crisp without
// nearest's uneven, shimmering stroke widths. s <= 1 (1:1 or downscale) is a
// no-op: plain bilinear, identical to the previous behaviour.
fn sharp_uv(uv: vec2<f32>, dims: vec2<f32>, s: vec2<f32>) -> vec2<f32> {
    let k = max(s, vec2<f32>(1.0, 1.0));
    let texel = uv * dims;
    let d = fract(texel) - 0.5;
    let region = vec2<f32>(0.5, 0.5) - 0.5 / k;
    let f = (d - clamp(d, -region, region)) * k + 0.5;
    return (floor(texel) + f) / dims;
}

// Edge sharpening on luma: a local contrast stretch at SOURCE texel spacing
// (so a magnified stream is sharpened once per host pixel). Takes the min/max
// over a radius-2 cross and pushes the pixel along an S-curve within that
// range, steepening the grey anti-aliasing ramps of 1x host text toward the
// adjacent ink/paper. The result never leaves [min, max], so there is no
// halo/ringing; a low-range gate leaves flat areas and faint compression noise
// alone. (CAS-style sharpeners skip full-contrast edges, i.e. exactly black
// text on white, which is why this is not CAS.) `amount` 0 = off; the branch
// is uniform since U is a uniform buffer.
fn sharpen_luma(t: texture_2d<f32>, sp: sampler, uv: vec2<f32>, c: f32,
                amount: f32) -> f32 {
    if (amount <= 0.0) {
        return c;
    }
    let px = 1.0 / vec2<f32>(textureDimensions(t));
    let dx = vec2<f32>(px.x, 0.0);
    let dy = vec2<f32>(0.0, px.y);
    let a = textureSampleLevel(t, sp, uv - dx, 0.0).r;
    let b = textureSampleLevel(t, sp, uv + dx, 0.0).r;
    let d = textureSampleLevel(t, sp, uv - dy, 0.0).r;
    let e = textureSampleLevel(t, sp, uv + dy, 0.0).r;
    let a2 = textureSampleLevel(t, sp, uv - 2.0 * dx, 0.0).r;
    let b2 = textureSampleLevel(t, sp, uv + 2.0 * dx, 0.0).r;
    let d2 = textureSampleLevel(t, sp, uv - 2.0 * dy, 0.0).r;
    let e2 = textureSampleLevel(t, sp, uv + 2.0 * dy, 0.0).r;
    let mn = min(min(min(c, a), min(b, d)), min(min(e, a2), min(b2, min(d2, e2))));
    let mx = max(max(max(c, a), max(b, d)), max(max(e, a2), max(b2, max(d2, e2))));
    let range = mx - mn;
    if (range < 1e-3) {
        return c;
    }
    let x = clamp((c - mn) / range, 0.0, 1.0);
    let s1 = x * x * (3.0 - 2.0 * x);
    let s2 = s1 * s1 * (3.0 - 2.0 * s1);
    // amount 0..0.5 blends toward one smoothstep, 0.5..1 toward two.
    let k = clamp(amount, 0.0, 1.0) * 2.0;
    let curve = select(mix(s1, s2, k - 1.0), mix(x, s1, k), k <= 1.0);
    let gate = smoothstep(0.04, 0.16, range);
    return mn + mix(x, curve, gate) * range;
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    let uv = sharp_uv(in.uv * U.uv_scale + U.uv_offset,
                      vec2<f32>(textureDimensions(y_tex)), U.luma_sharp);
    let y  = sharpen_luma(y_tex, samp, uv,
                      textureSample(y_tex, samp, uv).r, U.sharpen.x);
    let cuv = sharp_uv(in.uv * U.chroma_scale + U.chroma_offset,
                       vec2<f32>(textureDimensions(uv_tex)), U.chroma_sharp);
    let c  = textureSample(uv_tex, samp, cuv);
    let cb = c.r - 0.5;
    let cr = c.g - 0.5;
    let r = y + 1.5748   * cr;
    let g = y - 0.187324 * cb - 0.468124 * cr;
    let b = y + 1.8556   * cb;
    return vec4<f32>(r, g, b, 1.0);
}
"""


# Cursor overlay: a single alpha-blended quad sampling an RGBA cursor
# pixmap, positioned in NDC by a uniform rect. Drawn over the video in the
# same pass so the host's separately-sent (enc 1104) cursor is rendered
# crisp on the client instead of relying on the local OS cursor.
WGSL_CURSOR = """
struct CurU { rect: vec4<f32>, };   // (x0, y0, x1, y1) in NDC; y0=top
@group(0) @binding(0) var<uniform> C: CurU;
@group(0) @binding(1) var cur_tex: texture_2d<f32>;
@group(0) @binding(2) var cur_samp: sampler;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs(@builtin(vertex_index) i: u32) -> VOut {
    // Triangle strip: TL, BL, TR, BR.
    let xs = array<f32, 4>(C.rect.x, C.rect.x, C.rect.z, C.rect.z);
    let ys = array<f32, 4>(C.rect.y, C.rect.w, C.rect.y, C.rect.w);
    let us = array<f32, 4>(0.0, 0.0, 1.0, 1.0);
    let vs_ = array<f32, 4>(0.0, 1.0, 0.0, 1.0);
    var o: VOut;
    o.pos = vec4<f32>(xs[i], ys[i], 0.0, 1.0);
    o.uv = vec2<f32>(us[i], vs_[i]);
    return o;
}

@fragment
fn fs(in: VOut) -> @location(0) vec4<f32> {
    // Straight alpha; the pipeline blend state composites over the video.
    return textureSample(cur_tex, cur_samp, in.uv);
}
"""


WGSL_RGB = WGSL[:WGSL.index("@group(0) @binding(0) var y_tex")] + """
@group(0) @binding(0) var rgb_tex: texture_2d<f32>;
@group(0) @binding(3) var samp: sampler;
@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    return textureSample(rgb_tex, samp, in.uv * U.uv_scale + U.uv_offset);
}
"""


def _pack_rgba(rgb: np.ndarray, rgba: np.ndarray) -> None:
    """Pack into owned staging memory without requiring OpenCV for playback."""
    try:
        import cv2
    except ImportError:
        rgba[..., :3] = rgb
        rgba[..., 3] = 255
    else:
        cv2.cvtColor(rgb, cv2.COLOR_RGB2RGBA, dst=rgba)


class Renderer:
    """Build once, call `upload_tile` per fresh tile, then `draw`."""

    def __init__(
        self, device: wgpu.GPUDevice, surface_format: wgpu.TextureFormat,
        canvas_w: int, canvas_h: int,
    ) -> None:
        self._device = device
        self._w = canvas_w
        self._h = canvas_h
        self._enhanced = False
        self._rgb_tex = None
        self._rgb_pipeline = None
        self._rgb_staging = None

        # Real decoded-content extent within the canvas textures, grown as
        # tiles upload. 0 until the first tile lands (content_dims then
        # falls back to the full canvas). Lets draw() crop the black texture
        # padding and letterbox the real frame.
        self._content_w = 0
        self._content_h = 0
        # Diagnostics: last uv_scale written + per-tile upload extents, so the
        # render-geom trace can show WHERE decoded rows actually land (the outer
        # surface/canvas dims look healthy even when tile packing is wrong).
        self._dbg_uv = (1.0, 1.0)
        self._dbg_tiles: dict = {}
        self._expected_tiles = 1

        # Two chroma layouts are supported and chosen per session from the
        # first uploaded tile (see `upload_tile`):
        #   * planar    — Y + separate U + V, three r8unorm textures (the
        #                 software / yuv444p fallback path).
        #   * biplanar  — Y r8unorm + one rg8unorm UV texture carrying the
        #                 host's interleaved chroma verbatim, deinterleaved in
        #                 the shader (Apple nv24 passthrough, the hot path —
        #                 the native VideoToolbox decoder emits it directly).
        # The planar texture set is built up front (~5 bytes/px canvas,
        # trivial) so `draw` can render the pre-cleared canvas before any
        # tile lands; the biplanar pipeline is built lazily on the first
        # nv24 tile (see `_ensure_biplanar`).
        self._mode: "str | None" = None
        # Chroma subsample ratio (chroma_width/width, chroma_height/height),
        # captured from the first tile. (1,1) for 4:4:4 (HEVC), (0.5,0.5) for
        # 4:2:0 (H.264/AVC). draw() multiplies uv_scale by this to get the
        # shader's chroma_scale, so half-res chroma sampled correctly.
        self._chroma_ratio: tuple[float, float] = (1.0, 1.0)
        # Edge sharpening strength (0 = off), from ISS_SHARPEN.
        self._sharpen = _sharpen_amount()

        self._allocate_canvas(canvas_w, canvas_h)

        sampler = device.create_sampler(
            mag_filter=wgpu.FilterMode.linear,
            min_filter=wgpu.FilterMode.linear,
        )
        # 64-byte uniform: 6× vec2 (uv_scale, uv_offset, chroma_scale,
        # chroma_offset, luma_sharp, chroma_sharp) + vec4 sharpen
        # (x = sharpen amount). Updated per-draw. Shared by the planar (reads all four)
        # and biplanar (reads uv_scale + uv_offset) pipelines — the shared
        # layout is why offset follows scale rather than trailing the chroma
        # pair. Default = full-content crop from the origin (offsets 0).
        self._uniform_buf = device.create_buffer(
            size=64,
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
        )
        device.queue.write_buffer(
            self._uniform_buf, 0,
            np.array([1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0,
                      1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0],
                     dtype=np.float32).tobytes(),
        )
        # Optional display crop: a sub-rect of the canvas (in canvas texels) to
        # present instead of the full content — used to show ONE host monitor
        # from a combined multi-display canvas (--display N). None = full
        # content (default). (x, y, w, h).
        self._src_rect: "tuple[int, int, int, int] | None" = None
        tex_entry = {
            "visibility": wgpu.ShaderStage.FRAGMENT,
            "texture": {"sample_type": wgpu.TextureSampleType.float, "view_dimension": "2d"},
        }
        uniform_entry = {"visibility": wgpu.ShaderStage.FRAGMENT,
                         "buffer": {"type": wgpu.BufferBindingType.uniform}}
        uniform_resource = {"buffer": self._uniform_buf, "offset": 0, "size": 64}
        # Captured for the lazy nv24 (biplanar) pipeline build — see
        # _ensure_biplanar. It's deferred until the first nv24 tile so platforms
        # that only ever hit the planar yuv444p path (every non-Mac build, where
        # libav emits yuv444p) never compile WGSL_BIPLANAR — whose nv24 shader
        # some GPU backends (notably d3d on Windows) can't translate.
        self._surface_format = surface_format
        self._sampler = sampler
        self._tex_entry = tex_entry
        self._uniform_entry = uniform_entry
        self._uniform_resource = uniform_resource

        # ── planar pipeline: Y + U + V (3× r8unorm) ─────────────────────
        planar_shader = device.create_shader_module(code=WGSL)
        planar_layout = device.create_bind_group_layout(entries=[
            {"binding": 0, **tex_entry},
            {"binding": 1, **tex_entry},
            {"binding": 2, **tex_entry},
            {"binding": 3, "visibility": wgpu.ShaderStage.FRAGMENT, "sampler": {}},
            {"binding": 4, **uniform_entry},
        ])
        self._pipeline_planar = device.create_render_pipeline(
            layout=device.create_pipeline_layout(bind_group_layouts=[planar_layout]),
            vertex={"module": planar_shader, "entry_point": "vs"},
            fragment={
                "module": planar_shader, "entry_point": "fs",
                "targets": [{"format": surface_format}],
            },
            primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
        )
        self._planar_layout = planar_layout
        self._bind_planar = device.create_bind_group(
            layout=planar_layout,
            entries=[
                {"binding": 0, "resource": self._y_tex.create_view()},
                {"binding": 1, "resource": self._u_tex.create_view()},
                {"binding": 2, "resource": self._v_tex.create_view()},
                {"binding": 3, "resource": sampler},
                {"binding": 4, "resource": uniform_resource},
            ],
        )

        # nv24 (biplanar) pipeline is built lazily on the first nv24 tile —
        # see _ensure_biplanar. Stays None on platforms that never see nv24.
        self._pipeline_biplanar = None
        self._bind_biplanar = None

        # ── cursor overlay ──────────────────────────────────────────────
        # The host sends the cursor separately (enc 1104) and we render it
        # here as a small alpha-blended quad over the video, so it stays
        # crisp and the local OS cursor can be hidden. Texture + bind group
        # are (re)built each time the shape changes; position/size come from
        # a per-draw uniform. Until the first cursor pixmap arrives,
        # `_cursor_tex` is None and the overlay draw is skipped.
        self._cursor_tex = None
        self._cursor_bind_group = None
        self._cur_w = self._cur_h = 0
        self._cur_hx = self._cur_hy = 0
        self._cursor_pos: "tuple[int, int] | None" = None  # pointer, canvas texels
        # Calibration multiplier for the cursor sprite (default 1.0,
        # ISS_CURSOR_SCALE). The base on-screen size is computed in draw() by
        # scaling the sprite with the video's uniform letterbox factor (1
        # sprite pixel = 1 content texel), so the cursor tracks the zoomed
        # content rather than staying frozen at native size.
        self._cursor_scale = 1.0
        self._cursor_sampler = device.create_sampler(
            mag_filter=wgpu.FilterMode.nearest,
            min_filter=wgpu.FilterMode.linear,
        )
        self._cursor_uniform_buf = device.create_buffer(
            size=16,  # vec4 NDC rect
            usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST,
        )
        cur_shader = device.create_shader_module(code=WGSL_CURSOR)
        self._cursor_bind_layout = device.create_bind_group_layout(entries=[
            {"binding": 0, "visibility": wgpu.ShaderStage.VERTEX,
             "buffer": {"type": wgpu.BufferBindingType.uniform}},
            {"binding": 1, "visibility": wgpu.ShaderStage.FRAGMENT,
             "texture": {"sample_type": wgpu.TextureSampleType.float,
                         "view_dimension": "2d"}},
            {"binding": 2, "visibility": wgpu.ShaderStage.FRAGMENT, "sampler": {}},
        ])
        self._cursor_pipeline = device.create_render_pipeline(
            layout=device.create_pipeline_layout(
                bind_group_layouts=[self._cursor_bind_layout]),
            vertex={"module": cur_shader, "entry_point": "vs"},
            fragment={
                "module": cur_shader, "entry_point": "fs",
                "targets": [{
                    "format": surface_format,
                    "blend": {
                        "color": {
                            "src_factor": wgpu.BlendFactor.src_alpha,
                            "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
                            "operation": wgpu.BlendOperation.add,
                        },
                        "alpha": {
                            "src_factor": wgpu.BlendFactor.one,
                            "dst_factor": wgpu.BlendFactor.one_minus_src_alpha,
                            "operation": wgpu.BlendOperation.add,
                        },
                    },
                }],
            },
            primitive={"topology": wgpu.PrimitiveTopology.triangle_strip},
        )
        # Statistics overlay: one window-sized RGBA image drawn with the
        # cursor pipeline over the video (and under the cursor).
        self._overlay_tex = None
        self._overlay_bind_group = None
        self._overlay_size = (0, 0)
        self._overlay_uniform_buf = device.create_buffer(
            size=16, usage=wgpu.BufferUsage.UNIFORM | wgpu.BufferUsage.COPY_DST)
        device.queue.write_buffer(  # full viewport, y0 = top
            self._overlay_uniform_buf, 0, np.array([-1, 1, 1, -1], dtype=np.float32).tobytes())
        self._overlay_sampler = device.create_sampler(
            mag_filter=wgpu.FilterMode.linear, min_filter=wgpu.FilterMode.linear)
        self.last_target_size = (0, 0)

    def set_overlay_image(self, rgba: "np.ndarray | None") -> None:
        """Show an H×W×4 RGBA overlay stretched over the window; None hides it.
        MUST be called on the render thread."""
        if rgba is None:
            self._overlay_tex = self._overlay_bind_group = None
            self._overlay_size = (0, 0)
            return
        h, w = rgba.shape[:2]
        if (w, h) != self._overlay_size:
            self._overlay_tex = self._device.create_texture(
                format=wgpu.TextureFormat.rgba8unorm,
                usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
                size=(w, h, 1))
            self._overlay_bind_group = self._device.create_bind_group(
                layout=self._cursor_bind_layout,
                entries=[
                    {"binding": 0, "resource": {"buffer": self._overlay_uniform_buf,
                                                "offset": 0, "size": 16}},
                    {"binding": 1, "resource": self._overlay_tex.create_view()},
                    {"binding": 2, "resource": self._overlay_sampler},
                ])
            self._overlay_size = (w, h)
        bpr = ((w * 4 + 255) // 256) * 256  # wgpu row alignment
        data = rgba.reshape(h, w * 4)
        if bpr != w * 4:
            padded = np.zeros((h, bpr), dtype=np.uint8)
            padded[:, : w * 4] = data
            data = padded
        self._device.queue.write_texture(
            {"texture": self._overlay_tex, "origin": (0, 0, 0)},
            np.ascontiguousarray(data), {"offset": 0, "bytes_per_row": bpr}, (w, h, 1))

    def _allocate_canvas(self, canvas_w, canvas_h):
        device = self._device
        tex_kw = dict(
            format=wgpu.TextureFormat.r8unorm,
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
            size=(canvas_w, canvas_h, 1),
        )
        self._y_tex = device.create_texture(**tex_kw)
        self._u_tex = device.create_texture(**tex_kw)
        self._v_tex = device.create_texture(**tex_kw)
        self._uv_tex = device.create_texture(
            format=wgpu.TextureFormat.rg8unorm,
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
            size=(canvas_w, canvas_h, 1),
        )
        # WGPU does not guarantee initialised texture contents. On Mesa
        # i915 we observed unwritten Y/U/V regions sample as bright
        # green. Pre-fill: Y=0 + UV=128 → BT.709 full-range black.
        zeros_y = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        neutral_uv = np.full((canvas_h, canvas_w), 128, dtype=np.uint8)
        neutral_uv2 = np.full((canvas_h, canvas_w, 2), 128, dtype=np.uint8)
        device.queue.write_texture(
            {"texture": self._y_tex, "origin": (0, 0, 0)}, zeros_y,
            {"offset": 0, "bytes_per_row": canvas_w},
            (canvas_w, canvas_h, 1),
        )
        for tex in (self._u_tex, self._v_tex):
            device.queue.write_texture(
                {"texture": tex, "origin": (0, 0, 0)}, neutral_uv,
                {"offset": 0, "bytes_per_row": canvas_w},
                (canvas_w, canvas_h, 1),
            )
        device.queue.write_texture(
            {"texture": self._uv_tex, "origin": (0, 0, 0)}, neutral_uv2,
            {"offset": 0, "bytes_per_row": canvas_w * 2},
            (canvas_w, canvas_h, 1),
        )
        log.info(
            "renderer: Y r8 + (U,V r8 | UV rg8) %dx%d (%.1f MB) — pre-cleared to black",
            canvas_w, canvas_h, 5 * canvas_w * canvas_h / 1e6,
        )


    def resize(self, width, height, *, force=False):
        """Replace size-dependent resources, retaining shaders and cursor state."""
        if (width, height) == (self._w, self._h) and not force:
            return
        self._w, self._h = width, height
        self._allocate_canvas(width, height)
        self._content_w = self._content_h = 0
        self._dbg_tiles.clear()
        # The ×2 enhanced canvas is size-dependent: drop it so the next
        # upload_enhanced() reallocates at the new size.
        self._enhanced = False
        self._rgb_pipeline = self._rgb_tex = self._rgb_staging = None
        device = self._device
        self._bind_planar = device.create_bind_group(
            layout=self._planar_layout,
            entries=[
                {"binding": 0, "resource": self._y_tex.create_view()},
                {"binding": 1, "resource": self._u_tex.create_view()},
                {"binding": 2, "resource": self._v_tex.create_view()},
                {"binding": 3, "resource": self._sampler},
                {"binding": 4, "resource": self._uniform_resource},
            ])
        self._bind_biplanar = None
        if self._pipeline_biplanar is not None:
            self._ensure_biplanar()

    def _ensure_biplanar(self) -> None:
        """Lazily build the nv24 (Y r8 + interleaved-UV rg8) render pipeline on
        first use. Deferred from __init__ so platforms that only ever hit the
        planar yuv444p path never compile WGSL_BIPLANAR — some GPU backends
        (notably d3d on Windows) can't translate its nv24 shader, and failing
        there for a pipeline they'll never use is pointless. Idempotent."""
        if self._bind_biplanar is not None:
            return
        device = self._device
        if self._pipeline_biplanar is None:
            device = self._device
            biplanar_shader = device.create_shader_module(code=WGSL_BIPLANAR)
            biplanar_layout = device.create_bind_group_layout(entries=[
                {"binding": 0, **self._tex_entry},
                {"binding": 1, **self._tex_entry},
                {"binding": 2, "visibility": wgpu.ShaderStage.FRAGMENT, "sampler": {}},
                {"binding": 3, **self._uniform_entry},
            ])
            self._pipeline_biplanar = device.create_render_pipeline(
                layout=device.create_pipeline_layout(bind_group_layouts=[biplanar_layout]),
                vertex={"module": biplanar_shader, "entry_point": "vs"},
                fragment={
                    "module": biplanar_shader, "entry_point": "fs",
                    "targets": [{"format": self._surface_format}],
                },
                primitive={"topology": wgpu.PrimitiveTopology.triangle_list},
            )
            self._biplanar_layout = biplanar_layout
        biplanar_layout = self._biplanar_layout
        self._bind_biplanar = device.create_bind_group(
            layout=biplanar_layout,
            entries=[
                {"binding": 0, "resource": self._y_tex.create_view()},
                {"binding": 1, "resource": self._uv_tex.create_view()},
                {"binding": 2, "resource": self._sampler},
                {"binding": 3, "resource": self._uniform_resource},
            ],
        )

    def upload_tile(self, tile_index: int, tile, slot_height: int) -> None:
        """Write tile's Y/U/V into the canvas-tile slice at row
        `tile_index * slot_height`.

        `slot_height` should be the encoder's actual CTU-padded picture
        height (typically `tile.height`, e.g. 304 rows for a 1920×1200/
        4-tile canvas). The first 3 tiles fill `slot_height` rows each;
        the last tile is bounded by `canvas_h - tile_index * slot_height`
        so we don't overrun the texture and so the bottom CTU-padding
        rows of tile 3 (Apple Screen Sharing also doesn't render those — they're
        encoder padding past `canvas_h`) are dropped from the display.
        """
        w = tile.width
        origin_y = tile_index * slot_height
        remaining = max(0, self._h - origin_y)
        rows = min(tile.height, slot_height, remaining)
        if rows <= 0:
            return
        # Lock the chroma layout to the decoder's output on the first tile.
        # A session's decode path is stable (Apple HW / VideoToolbox → nv24
        # biplanar; the software fallback → planar yuv444p), so this never
        # flips mid-stream.
        if self._mode is None:
            self._mode = "biplanar" if tile.is_nv12_passthrough else "planar"
            self._chroma_ratio = (
                tile.chroma_width / tile.width if tile.width else 1.0,
                tile.chroma_height / tile.height if tile.height else 1.0,
            )
            if self._mode == "biplanar":
                self._ensure_biplanar()
        origin = (0, origin_y, 0)
        # Grow the real decoded-content extent so draw() can crop the
        # texture's black padding and letterbox what the encoder actually
        # filled (≤ canvas when the host fell back to a smaller resolution
        # than we advertised).
        if w > self._content_w:
            self._content_w = w
        if origin_y + rows > self._content_h:
            self._content_h = origin_y + rows
        # Diagnostics: how this tile actually landed in the texture.
        self._dbg_tiles[tile_index] = (w, tile.height, slot_height, origin_y, rows)

        # write_texture accepts padded row pitch, as on the UV path. Avoid a
        # full luma-plane repack for every hardware-decoded tile.
        self._device.queue.write_texture(
            {"texture": self._y_tex, "origin": origin},
            np.frombuffer(tile.y, dtype=np.uint8)[:tile.y_stride * rows].reshape(rows, tile.y_stride),
            {"offset": 0, "bytes_per_row": tile.y_stride},
            (w, rows, 1),
        )

        cw, ch = tile.chroma_width, tile.chroma_height
        # Same canvas-bound for chroma as for luma so the last tile's
        # padding chroma rows don't get uploaded.
        # Chroma is packed contiguously in its own subsampled canvas. Using
        # the luma origin leaves gaps for 4:2:0 and miscolors every later tile.
        chroma_origin_y = origin_y * ch // tile.height
        chroma_rows = min(ch, (rows * ch + tile.height - 1) // tile.height)
        chroma_origin = (0, chroma_origin_y, 0)
        if chroma_rows <= 0:
            return

        if tile.v is None:
            # Biplanar passthrough (Apple nv24): the interleaved UV plane goes
            # straight into the rg8unorm texture — no CPU deinterleave. The
            # source row pitch is `uv_stride` bytes (≥ 2*cw); write_texture
            # consumes 2*cw bytes/row (rg8) and skips the padding tail.
            uv = np.frombuffer(tile.u, dtype=np.uint8)
            uv = uv[: tile.uv_stride * ch].reshape(ch, tile.uv_stride)
            self._device.queue.write_texture(
                {"texture": self._uv_tex, "origin": chroma_origin},
                np.ascontiguousarray(uv[:chroma_rows]),
                {"offset": 0, "bytes_per_row": tile.uv_stride},
                (cw, chroma_rows, 1),
            )
            return

        u = np.frombuffer(tile.u, dtype=np.uint8)
        v = np.frombuffer(tile.v, dtype=np.uint8)
        if tile.uv_stride == cw:
            u = u[: cw * ch].reshape(ch, cw)
            v = v[: cw * ch].reshape(ch, cw)
        else:
            u = u[: tile.uv_stride * ch].reshape(ch, tile.uv_stride)[:, :cw]
            v = v[: tile.uv_stride * ch].reshape(ch, tile.uv_stride)[:, :cw]
        self._device.queue.write_texture(
            {"texture": self._u_tex, "origin": chroma_origin},
            np.ascontiguousarray(u[:chroma_rows]),
            {"offset": 0, "bytes_per_row": cw},
            (cw, chroma_rows, 1),
        )
        self._device.queue.write_texture(
            {"texture": self._v_tex, "origin": chroma_origin},
            np.ascontiguousarray(v[:chroma_rows]),
            {"offset": 0, "bytes_per_row": cw},
            (cw, chroma_rows, 1),
        )

    def clear_enhancement(self) -> None:
        self._enhanced = False

    def upload_enhanced(self, rgb: np.ndarray) -> None:
        """Upload a complete ×2 RGB canvas; source/cursor coordinates stay native."""
        if rgb.dtype != np.uint8 or rgb.shape != (self._h*2, self._w*2, 3):
            raise ValueError("Enhanced output does not match the current ×2 canvas")
        device = self._device
        if self._rgb_pipeline is None:
            shader = device.create_shader_module(code=WGSL_RGB)
            layout = device.create_bind_group_layout(entries=[
                {"binding":0, **self._tex_entry},
                {"binding":3, "visibility":wgpu.ShaderStage.FRAGMENT, "sampler":{}},
                {"binding":4, **self._uniform_entry},
            ])
            self._rgb_pipeline = device.create_render_pipeline(
                layout=device.create_pipeline_layout(bind_group_layouts=[layout]),
                vertex={"module":shader, "entry_point":"vs"},
                fragment={"module":shader, "entry_point":"fs", "targets":[{"format":self._surface_format}]},
                primitive={"topology":wgpu.PrimitiveTopology.triangle_list})
            self._rgb_tex = device.create_texture(
                size=(self._w*2,self._h*2,1), format="rgba8unorm",
                usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST)
            self._rgb_bind = device.create_bind_group(layout=layout, entries=[
                {"binding":0,"resource":self._rgb_tex.create_view()},
                {"binding":3,"resource":self._sampler},
                {"binding":4,"resource":self._uniform_resource}])
        if self._rgb_staging is None:
            self._rgb_staging = np.empty((self._h*2,self._w*2,4),np.uint8)
        rgba = self._rgb_staging
        _pack_rgba(rgb, rgba)
        device.queue.write_texture({"texture":self._rgb_tex}, rgba,
                                   {"bytes_per_row":self._w*2*4}, (self._w*2,self._h*2,1))
        self._enhanced = True

    def expect_tiles(self, count):
        self._expected_tiles = max(1, count)

    def content_dims(self) -> tuple[int, int]:
        """Real decoded-frame size in canvas-texel units. Equals the full
        canvas once the encoder fills it; smaller (content pinned to the
        top-left, black padding around) when the host fell back to a
        resolution below what we advertised. Falls back to the full canvas
        before the first tile arrives."""
        cw = self._content_w or self._w
        ch = self._content_h or self._h
        if len(self._dbg_tiles) < getattr(self, "_expected_tiles", 1):
            return self._w, self._h
        return (min(cw, self._w), min(ch, self._h))

    def set_source_rect(self, rect: "tuple[int, int, int, int] | None") -> None:
        """Present only `rect` (x, y, w, h, in canvas texels) of the canvas,
        scaled to fill the window — used to show ONE host monitor from a
        combined multi-display canvas. None restores the full-content view.
        The crop is clamped to the decoded content in draw()."""
        self._src_rect = rect

    def source_rect(self) -> "tuple[int, int, int, int]":
        """The effective presented sub-rect (x, y, w, h) in canvas texels —
        the display crop if set, else the full decoded content. Input mapping
        uses this to translate window coords back to canvas coords."""
        cw, ch = self.content_dims()
        if self._src_rect is None:
            return (0, 0, cw, ch)
        rx, ry, rw, rh = self._src_rect
        rx = max(0, min(rx, cw)); ry = max(0, min(ry, ch))
        rw = max(1, min(rw, cw - rx)); rh = max(1, min(rh, ch - ry))
        return (rx, ry, rw, rh)

    def set_cursor_image(self, img) -> None:
        """Upload a new cursor pixmap (`_CursorImage`: RGBA8888 + hotspot) as
        the overlay texture. `img is None` clears the overlay. MUST be called
        on the render thread (creates a GPU texture)."""
        if img is None:
            self._cursor_tex = None
            self._cursor_bind_group = None
            return
        w, h = int(img.width), int(img.height)
        if w <= 0 or h <= 0:
            self._cursor_tex = None
            self._cursor_bind_group = None
            return
        tex = self._device.create_texture(
            format=wgpu.TextureFormat.rgba8unorm,
            usage=wgpu.TextureUsage.TEXTURE_BINDING | wgpu.TextureUsage.COPY_DST,
            size=(w, h, 1),
        )
        rgba = np.frombuffer(img.rgba, dtype=np.uint8)[: w * h * 4].reshape(h, w * 4)
        # wgpu requires the source `bytes_per_row` to be a multiple of 256
        # (COPY_BYTES_PER_ROW_ALIGNMENT). A small cursor (e.g. 17px wide → 68
        # bytes/row) is unaligned, so write_texture throws and leaves the
        # overlay with no texture — the cursor never appears. Pad each row up
        # to the 256-byte stride; the copy still reads only the real w*4 bytes.
        w4 = w * 4
        bpr = ((w4 + 255) // 256) * 256
        if bpr == w4:
            data = np.ascontiguousarray(rgba)
        else:
            data = np.zeros((h, bpr), dtype=np.uint8)
            data[:, :w4] = rgba
        try:
            self._device.queue.write_texture(
                {"texture": tex, "origin": (0, 0, 0)},
                np.ascontiguousarray(data),
                {"offset": 0, "bytes_per_row": bpr},
                (w, h, 1),
            )
        except Exception as e:
            log.warning("cursor write_texture FAILED w=%d h=%d w4=%d bpr=%d "
                        "data=%r: %s", w, h, w4, bpr,
                        getattr(data, "shape", None), e)
            self._cursor_tex = None
            self._cursor_bind_group = None
            return
        self._cursor_tex = tex
        self._cur_w, self._cur_h = w, h
        self._cur_hx, self._cur_hy = int(img.hotspot_x), int(img.hotspot_y)
        self._cursor_bind_group = self._device.create_bind_group(
            layout=self._cursor_bind_layout,
            entries=[
                {"binding": 0, "resource": {"buffer": self._cursor_uniform_buf,
                                            "offset": 0, "size": 16}},
                {"binding": 1, "resource": tex.create_view()},
                {"binding": 2, "resource": self._cursor_sampler},
            ],
        )

    def set_cursor_pos(self, pos: "tuple[int, int] | None") -> None:
        """Current pointer position in canvas-texel coords (same space as the
        decoded content), or None when the pointer is off the content."""
        self._cursor_pos = pos

    def set_cursor_scale(self, scale: float) -> None:
        """Calibration multiplier for the cursor overlay (default 1.0). The
        sprite's base on-screen size is `pixmap_size * letterbox_scale` (set in
        draw, so 1 sprite pixel = 1 content texel and the cursor tracks the
        video zoom); this multiplier (ISS_CURSOR_SCALE) tunes it further."""
        self._cursor_scale = max(0.1, float(scale))

    def _sharp_factors(
        self, target_w: int, target_h: int, cw: int, ch: int,
    ) -> "tuple[tuple[float, float], tuple[float, float]]":
        """Screen px per luma texel and per chroma texel for `sharp_uv`.

        (1, 1) means plain bilinear. Chroma is only sharpened for 4:4:4:
        4:2:0 chroma is half-res by design, and hard-edging it would draw
        visible 2x2 colour blocks around coloured text, so it keeps bilinear.
        """
        if not _SHARP_UPSCALE or cw <= 0 or ch <= 0:
            return (1.0, 1.0), (1.0, 1.0)
        luma = (target_w / cw, target_h / ch)
        if self._chroma_ratio == (1.0, 1.0):
            return luma, luma
        return luma, (1.0, 1.0)

    def _effective_sharpen(
        self, target_w: int, target_h: int, cw: int, ch: int,
    ) -> float:
        """Explicit ISS_SHARPEN (including 0) wins; otherwise auto from the
        current magnification, so it follows window resizes and canvas swaps."""
        if self._sharpen is not None:
            return self._sharpen
        if cw <= 0 or ch <= 0:
            return 0.0
        return _auto_sharpen(target_w / cw, target_h / ch)

    def draw(
        self, target_view: wgpu.GPUTextureView,
        target_w: int, target_h: int,
    ) -> None:
        """Render one frame into `target_view`, an attachment of size
        `target_w × target_h` surface pixels.

        The decoded content (`content_dims` — the top-left sub-rect of the
        textures the encoder actually filled) is scaled *uniformly* to the
        largest size that fits the target, then centered. Uniform scale
        preserves the decoded aspect ratio, so the image is never stretched;
        a window that matches the content aspect fills completely, and any
        leftover shows as symmetric black bars — letterbox when the window
        is taller than the content aspect, pillarbox when wider — matching
        Apple's viewer. `uv_scale` separately crops sampling to the content
        sub-rect, so black texture padding (host fell back to a frame
        smaller than the advertised canvas) is never sampled."""
        # The presented sub-rect (crop) in canvas texels: the full decoded
        # content by default, or one host monitor when a display crop is set.
        rx, ry, cw, ch = self.source_rect()
        # uv_scale maps the viewport's [0,1] onto the crop's width/height in the
        # texture; uv_offset shifts sampling to the crop's origin. Together they
        # sample exactly the crop sub-rect (never the black padding outside the
        # decoded content). Default crop = (0,0,content) → offset 0, unchanged.
        ux = cw / self._w if self._w else 1.0
        uy = ch / self._h if self._h else 1.0
        ox = rx / self._w if self._w else 0.0
        oy = ry / self._h if self._h else 0.0
        self._dbg_uv = (round(ux, 3), round(uy, 3))
        # chroma_scale/offset = the luma values shrunk by the chroma subsample
        # ratio (== luma for 4:4:4, half for 4:2:0). The half-res chroma is
        # written into the top-left of the full-size U/V textures, so scaling
        # both the span and the offset by the ratio lands sampling on the same
        # region of content — the bilinear sampler upsamples to luma res.
        crx, cry = self._chroma_ratio
        ls, cs = self._sharp_factors(target_w, target_h, cw, ch)
        self._device.queue.write_buffer(
            self._uniform_buf, 0,
            np.array([ux, uy, ox, oy, ux * crx, uy * cry, ox * crx, oy * cry,
                      *ls, *cs, self._effective_sharpen(target_w, target_h, cw, ch),
                      0.0, 0.0, 0.0],
                     dtype=np.float32).tobytes(),
        )
        # Fill the whole window (the pre-rework baseline behavior). The window
        # is aspect-locked to the content (see app.py), so a free resize fills
        # with no distortion; when the window can't hold the aspect (maximize
        # overrides the lock) the content stretches to fill rather than showing
        # black bars. `uv_scale` (above) still crops sampling to the decoded
        # sub-rect, so texture padding is never shown (no green/black bottom).
        viewport = (0.0, 0.0, float(target_w), float(target_h))
        # Per-axis content->screen scale, for placing the cursor overlay.
        sclx = target_w / cw if cw > 0 else 1.0
        scly = target_h / ch if ch > 0 else 1.0
        encoder = self._device.create_command_encoder()
        rpass = encoder.begin_render_pass(color_attachments=[{
            "view": target_view,
            "load_op": wgpu.LoadOp.clear,
            "store_op": wgpu.StoreOp.store,
            "clear_value": (0, 0, 0, 1),
        }])
        if self._enhanced:
            rpass.set_pipeline(self._rgb_pipeline)
            rpass.set_bind_group(0, self._rgb_bind)
        elif self._mode == "biplanar":
            rpass.set_pipeline(self._pipeline_biplanar)
            rpass.set_bind_group(0, self._bind_biplanar)
        else:
            rpass.set_pipeline(self._pipeline_planar)
            rpass.set_bind_group(0, self._bind_planar)
        rpass.set_viewport(*viewport, 0.0, 1.0)
        rpass.draw(3)
        self.last_target_size = (target_w, target_h)
        if self._overlay_bind_group is not None and target_w > 0 and target_h > 0:
            rpass.set_pipeline(self._cursor_pipeline)
            rpass.set_bind_group(0, self._overlay_bind_group)
            rpass.set_viewport(0.0, 0.0, float(target_w), float(target_h), 0.0, 1.0)
            rpass.draw(4)

        # Cursor overlay: place the pixmap at the pointer (canvas texels),
        # mapped through the same letterbox transform as the video. The
        # content sub-rect maps onto `viewport` at uniform `scale`, so a
        # canvas coord c → screen px = viewport_offset + c * scale.
        _overlay_ok = (
            self._cursor_tex is not None and self._cursor_bind_group is not None
            and self._cursor_pos is not None and target_w > 0 and target_h > 0)
        if _CURSOR_DEBUG:
            self._dbg_n = getattr(self, "_dbg_n", 0) + 1
            if self._dbg_n % 30 == 0:
                log.info(
                    "cursor-overlay draw=%s tex=%s bind=%s pos=%s size=%dx%d "
                    "sprite=%dx%d scale=%.2f",
                    _overlay_ok, self._cursor_tex is not None,
                    self._cursor_bind_group is not None, self._cursor_pos,
                    target_w, target_h, self._cur_w, self._cur_h,
                    self._cursor_scale,
                )
        if _overlay_ok:
            cx, cy = self._cursor_pos
            # Content texels map onto the full window per-axis (fill). Place
            # the cursor by the per-axis scale; size the sprite by the smaller
            # axis so it stays square (never stretched). `_cursor_scale` is a
            # calibration / ISS_CURSOR_SCALE multiplier (default 1.0).
            d = min(sclx, scly) * self._cursor_scale
            # cx,cy are full-canvas texels; the presented crop starts at (rx,ry),
            # so shift into crop-local space before scaling to the window.
            px = (cx - rx) * sclx
            py = (cy - ry) * scly
            sw = self._cur_w * d
            sh = self._cur_h * d
            sx = px - self._cur_hx * d
            sy = py - self._cur_hy * d
            x0 = sx / target_w * 2.0 - 1.0
            x1 = (sx + sw) / target_w * 2.0 - 1.0
            y0 = 1.0 - sy / target_h * 2.0
            y1 = 1.0 - (sy + sh) / target_h * 2.0
            self._device.queue.write_buffer(
                self._cursor_uniform_buf, 0,
                np.array([x0, y0, x1, y1], dtype=np.float32).tobytes(),
            )
            rpass.set_pipeline(self._cursor_pipeline)
            rpass.set_bind_group(0, self._cursor_bind_group)
            rpass.set_viewport(0.0, 0.0, float(target_w), float(target_h), 0.0, 1.0)
            rpass.draw(4)

        rpass.end()
        self._device.queue.submit([encoder.finish()])


__all__ = ["Renderer", "WGSL"]
