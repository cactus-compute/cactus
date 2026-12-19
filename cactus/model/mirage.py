import math
import string
import unicodedata
from dataclasses import dataclass, fields

import numpy as np
import jax
import jax.numpy as jnp
import jax.nn.initializers as jinit
import flax.linen as nn

from .architecture import MultiHeadAttention, ZCRMSNorm, _aq, default_init
from .config import DTYPE_MAP
from .whistle import attend, decoder_config, decoder_modules

LANGUAGES = ("en", "es", "fr", "pt", "de", "it", "nl", "pl", "ru", "ar", "zh")
DEPLOY_BITS = {"embedding": 4, "mhc": 4, "default": 2}
CUTOFF = 0.3
SCALE = 1000
SNAP_STRETCH = 1.08
PAD_FILL = 128
CROP_HEIGHT = 48
CROP_WIDTH = 320
CHARSET = (string.digits + string.ascii_letters + string.punctuation + " "
           + "".join(chr(c) for c in range(0xC0, 0x180) if unicodedata.category(chr(c)).startswith("L"))
           + "€£¥°©®§¶·«»¿¡–—‘’“”…•")


@dataclass(frozen=True)
class MirageConfig:
    text: int = 8192
    dim: int = 512
    kv_heads: int = 2
    qk_dim: int = 48
    v_dim: int = 64
    dec_layers: int = 8
    taps: int = 3
    lanes: int = 4
    sites: tuple = (3, 7)
    orders: tuple = (2, 3)
    slots: int = 18432
    hashes: int = 2
    rope: float = 100000.0
    canvas: int = 512
    stem: tuple = (32, 64, 128, 256, 512)
    body_layers: int = 16
    hconv_kernel: int = 65
    mix_kernel: int = 3
    attn_layers: int = 12
    attn_heads: int = 4
    attn_kv_heads: int = 1
    attn_qk_dim: int = 32
    attn_v_dim: int = 64
    enc_rope: float = 10000.0
    registers: int = 4
    max_tokens: int = 1536
    detections: int = 64
    regions: int = 32
    reads: int = 8
    stride: int = 8
    dense_dim: int = 128
    reader_dim: int = 384
    reader_blocks: int = 4
    pad: int = 0
    eos: int = 1
    bos: int = 2
    dtype: str = "float32"
    flash: bool = True
    remat: bool = True
    scan_unroll: int = 1

    @classmethod
    def from_saved(cls, saved):
        known = {f.name for f in fields(cls)} - {"dtype", "flash", "remat", "scan_unroll"}
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in saved.items() if k in known})

    @property
    def languages(self):
        return LANGUAGES

    @property
    def detection_base(self):
        return self.text + len(LANGUAGES)

    @property
    def region_base(self):
        return self.detection_base + self.detections

    @property
    def vocab(self):
        return self.region_base + self.regions

    @property
    def heads(self):
        return self.dim // self.v_dim

    @property
    def patch(self):
        return 1 << len(self.stem)

    @property
    def grid(self):
        return self.canvas // self.patch

    @property
    def jax_dtype(self):
        return DTYPE_MAP[self.dtype]

    def tag(self, language):
        return self.text + LANGUAGES.index(language)

    def cactus(self):
        return decoder_config(self)


def rope_2d(head_dim, grid, theta):
    half = head_dim // 2
    freqs = 1.0 / (theta ** (jnp.arange(0, half, 2).astype(jnp.float32) / half))
    rows = jnp.repeat(jnp.arange(grid), grid).astype(jnp.float32)
    cols = jnp.tile(jnp.arange(grid), grid).astype(jnp.float32)
    angles = jnp.concatenate([jnp.outer(rows, freqs), jnp.outer(cols, freqs)], -1)
    return jnp.cos(angles), jnp.sin(angles)


def sinusoids_2d(dim, grid):
    quarter = dim // 4
    freqs = jnp.exp(-np.log(10000.0) / max(quarter - 1, 1) * jnp.arange(quarter))
    rows = jnp.repeat(jnp.arange(grid), grid).astype(jnp.float32)[:, None] * freqs
    cols = jnp.tile(jnp.arange(grid), grid).astype(jnp.float32)[:, None] * freqs
    return jnp.concatenate([jnp.sin(rows), jnp.cos(rows), jnp.sin(cols), jnp.cos(cols)], -1)


def stage_mask(extent, size, stride):
    rows = jnp.arange(size)[None, :] < (extent[:, 0:1] + stride - 1) // stride
    cols = jnp.arange(size)[None, :] < (extent[:, 1:2] + stride - 1) // stride
    return rows[:, :, None] & cols[:, None, :]


def _conv(x, w, stride):
    pads = ((w.shape[0] // 2, w.shape[0] // 2), (w.shape[1] // 2, w.shape[1] // 2))
    return jax.lax.conv_general_dilated(x, w.astype(x.dtype), (stride, stride), pads,
                                        dimension_numbers=("NHWC", "HWIO", "NHWC"))


def _depthwise(x, w, stride=1):
    sh, sw = stride if isinstance(stride, tuple) else (stride, stride)
    kh, kw = w.shape[:2]
    oh, ow = (x.shape[1] - 1) // sh + 1, (x.shape[2] - 1) // sw + 1
    padded = jnp.pad(x, ((0, 0), (kh // 2, kh // 2), (kw // 2, kw // 2), (0, 0)))
    taps = w[:, :, 0].astype(jnp.float32)

    def window(i, j):
        end = (x.shape[0], i + sh * (oh - 1) + 1, j + sw * (ow - 1) + 1, x.shape[3])
        return jax.lax.slice(padded, (0, i, j, 0), end, (1, sh, sw, 1))

    return sum(window(i, j).astype(jnp.float32) * taps[i, j] for i in range(kh) for j in range(kw)).astype(x.dtype)


def box_features(boxes, bands=8):
    angles = boxes[..., None] * (2.0 ** jnp.arange(bands) * math.pi)
    return jnp.concatenate([jnp.sin(angles), jnp.cos(angles)], -1).reshape(*boxes.shape[:-1], boxes.shape[-1] * 2 * bands)


def fwht(x):
    n, k = x.shape[-1], 1
    while k < n:
        y = x.reshape(x.shape[:-1] + (n // (2 * k), 2, k))
        p, q = y[..., 0, :], y[..., 1, :]
        t = jnp.asarray(np.where(np.arange(k) % 2 == 0, 1.0, -1.0), x.dtype) * q
        x = jnp.stack([p + t, p - t], axis=-1).reshape(x.shape)
        k *= 2
    return x * (n ** -0.5)


def _channel_conv(u, w, k):
    n = u.shape[-1]
    out = np.repeat(np.arange(n), k)
    src = out + np.tile(np.arange(k), n) - k // 2
    keep = (src >= 0) & (src < n)
    band = jnp.zeros((n, n), u.dtype).at[src[keep], out[keep]].set(w.reshape(-1)[np.flatnonzero(keep)].astype(u.dtype))
    return u @ band


def _norm(dt, name, x):
    return ZCRMSNorm(dtype=dt, name=name)(x)


def _dense(features, dt, name, x, dtype=None):
    return nn.Dense(features, dtype=dtype or dt, use_bias=False, kernel_init=default_init(), name=name)(x)


class HConvGLU(nn.Module):
    cfg: MirageConfig
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, x):
        n, k = x.shape[-1], self.cfg.hconv_kernel
        u = fwht(x)
        gate = _channel_conv(u, self.param("gate_conv", default_init(), (n, k)), k)
        gate = gate + self.param("gate_bias", jinit.zeros, (n,)).astype(self.dtype)
        value = _channel_conv(u, self.param("value_conv", default_init(), (n, k)), k)
        return fwht(_channel_conv(nn.gelu(gate) * value, self.param("out_conv", default_init(), (n, k)), k))


class Stem(nn.Module):
    cfg: MirageConfig
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, pixels, extent):
        c, dt = self.cfg, self.dtype
        x = (pixels.astype(jnp.float32) / 127.5 - 1.0).astype(dt)
        x = _norm(dt, "norm_0", _conv(x, self.param("w0", default_init(), (3, 3, 3, c.stem[0])), 2))
        x = x * stage_mask(extent, x.shape[1], 2)[..., None]
        stages = {2: x}
        for i in range(1, len(c.stem)):
            x = _depthwise(jax.nn.silu(x), self.param(f"dw_{i}", default_init(), (3, 3, 1, c.stem[i - 1])), 2)
            x = _norm(dt, f"norm_{i}", _dense(c.stem[i], dt, f"pw_{i}", x))
            x = x * stage_mask(extent, x.shape[1], 1 << (i + 1))[..., None]
            stages[1 << (i + 1)] = x
        fine, mid, edge = (jax.nn.silu(stages[s]) for s in (c.stride, 2 * c.stride, c.stride // 2))
        return jax.nn.silu(x), (fine, mid, edge)


class DenseHead(nn.Module):
    cfg: MirageConfig
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, enc, stages, extent):
        c, dt, d = self.cfg, self.dtype, self.cfg.dense_dim
        fine, mid, edge = stages
        b, g, f = len(enc), c.grid, fine.shape[1]

        def up(t, k):
            return jnp.repeat(jnp.repeat(t, k, 1), k, 2)

        def inside(t):
            return t * stage_mask(extent, t.shape[1], c.canvas // t.shape[1])[..., None].astype(t.dtype)

        def block(norm, dw, pw, y):
            h = _depthwise(jax.nn.silu(_norm(dt, norm, y)), self.param(dw, default_init(), (3, 3, 1, d)))
            return inside(y + _dense(d, dt, pw, h))

        coarse = _dense(d, dt, "coarse", enc[:, :g * g]).reshape(b, g, g, d)
        coarse = inside(up(coarse, mid.shape[1] // g) + _dense(d, dt, "mid", mid))
        coarse = block("neck_norm", "neck_dw", "neck_pw", coarse)
        x = inside(up(coarse, f // mid.shape[1]) + _dense(d, dt, "fine", fine))
        for i in range(3):
            x = block(f"block_norm_{i}", f"dw_{i}", f"pw_{i}", x)
        x = jax.nn.silu(_norm(dt, "final_norm", x))
        prior = jnp.array([-2.19, -2.19] + [0.0] * 8, jnp.float32)
        outside = jnp.array([-1e4, -1e4] + [0.0] * 8, jnp.float32)
        out = _dense(10, dt, "out", x.astype(jnp.float32), jnp.float32)
        out = jnp.where(stage_mask(extent, f, c.stride)[..., None], out + self.param("bias", lambda *_: prior), outside)

        def branch(prefix, name, y):
            for i in range(2):
                y = block(f"{prefix}_norm_{i}", f"{prefix}_dw_{i}", f"{prefix}_pw_{i}", y)
            y = jax.nn.silu(_norm(dt, f"{prefix}_final_norm", y))
            return _dense(32, dt, name, y.astype(jnp.float32), jnp.float32)

        x2 = inside(up(x, 2) + _dense(d, dt, "edge", edge))
        return out[..., :2], out[..., 2:6], out[..., 6:10], x, (branch("proto", "protos", x2), branch("coef", "coef", x))


class Reader(nn.Module):
    cfg: MirageConfig
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, crops):
        c, dt = self.cfg, self.dtype
        x = (crops.astype(jnp.float32) / 127.5 - 1.0).astype(dt)
        x = _norm(dt, "stage_norm_0", _conv(x, self.param("w0", default_init(), (3, 3, 3, 32)), 2))
        width = 32
        for i, (channels, stride) in enumerate(((64, (2, 2)), (128, (2, 1)), (c.reader_dim, (2, 1)))):
            x = _depthwise(jax.nn.silu(x), self.param(f"dw_{i}", default_init(), (3, 3, 1, width)), stride)
            x = _norm(dt, f"stage_norm_{i + 1}", _dense(channels, dt, f"pw_{i}", x))
            width = channels
        x = jax.nn.silu(x).mean(1)
        for i in range(c.reader_blocks):
            h = _norm(dt, f"norm_{i}", x)
            h = _depthwise(h[:, None], self.param(f"mix_{i}", default_init(), (1, 5, 1, c.reader_dim)))[:, 0]
            value, gate = jnp.split(_dense(2 * c.reader_dim, dt, f"up_{i}", h), 2, -1)
            x = x + _dense(c.reader_dim, dt, f"down_{i}", value * jax.nn.silu(gate))
        x = _norm(dt, "final_norm", x).astype(jnp.float32)
        return nn.Dense(len(CHARSET) + 1, dtype=jnp.float32, kernel_init=default_init(), name="out")(x)


class GatedConvMix(nn.Module):
    cfg: MirageConfig
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, x, grid):
        k, d = self.cfg.mix_kernel, x.shape[-1]
        g = x.reshape(len(x), grid, grid, d)

        def taps(name):
            return self.param(name, default_init(), (k, k, 1, d))

        value = _depthwise(g, taps("dw_value")) + self.param("b_value", jinit.zeros, (d,)).astype(x.dtype)
        gate = _depthwise(g, taps("dw_gate")) + self.param("b_gate", jinit.zeros, (d,)).astype(x.dtype)
        return _depthwise(value * jax.nn.silu(gate), taps("dw_down")).reshape(x.shape)


class GlobalResponseNorm(nn.Module):
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, x, valid):
        gamma = self.param("gamma", jinit.zeros, (x.shape[-1],)).astype(self.dtype)
        beta = self.param("beta", jinit.zeros, (x.shape[-1],)).astype(self.dtype)
        spread = jnp.sqrt(jnp.sum(jnp.square((x * valid).astype(jnp.float32)), axis=-2, keepdims=True) + 1e-6)
        response = (spread / (jnp.mean(spread, axis=-1, keepdims=True) + 1e-6)).astype(x.dtype)
        return x + gamma * (x * response) + beta


class BodyBlock(nn.Module):
    cfg: MirageConfig
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, x, valid, grid):
        dt = self.dtype
        x = x + GatedConvMix(self.cfg, dt, name="mix")(_norm(dt, "mix_norm", x), grid) * valid
        h = HConvGLU(self.cfg, dt, name="hconv")(_norm(dt, "hconv_norm", x))
        return x + GlobalResponseNorm(dt, name="grn")(h, valid) * valid


class AttentionBlock(nn.Module):
    cfg: MirageConfig
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(self, x, mask, valid, rope):
        c, dt = self.cfg, self.dtype
        h = MultiHeadAttention(c.attn_heads, c.attn_kv_heads, c.dim, c.attn_layers, dt, c.flash, c.attn_qk_dim,
                               c.attn_v_dim, 0, name="self_attn")(_norm(dt, "attn_norm", x), mask=mask, rope=rope)
        x = x + nn.sigmoid(self.param("attn_gate", jinit.zeros, (1,))).astype(dt) * _norm(dt, "post_attn_norm", h) * valid
        return x + HConvGLU(c, dt, name="hconv")(_norm(dt, "hconv_norm", x)) * valid


def centre_cell(corners, grid):
    middle = jnp.clip(((corners[..., :2] + corners[..., 2:]) / 2 * grid).astype(jnp.int32), 0, grid - 1)
    return middle[..., 1] * grid + middle[..., 0]


def box_pool(cells, valid, corners, grid):
    centres = (jnp.arange(grid) + 0.5) / grid
    cols = (centres[None, None] >= corners[..., 0:1]) & (centres[None, None] <= corners[..., 2:3])
    rows = (centres[None, None] >= corners[..., 1:2]) & (centres[None, None] <= corners[..., 3:4])
    centre = jax.nn.one_hot(centre_cell(corners, grid), grid * grid, dtype=jnp.float32)
    inside = (rows[..., :, None] & cols[..., None, :]).reshape(*corners.shape[:2], grid * grid)
    weights = jnp.maximum(inside.astype(jnp.float32) * valid[:, None].astype(jnp.float32), centre)
    weights = weights / weights.sum(-1, keepdims=True)
    return jnp.einsum("bkt,btd->bkd", weights.astype(cells.dtype), cells)


class Mirage(nn.Module):
    cfg: MirageConfig

    def setup(self):
        c, dt = self.cfg, self.cfg.jax_dtype
        self.stem = Stem(c, dt)
        self.body = [BodyBlock(c, dt, name=f"body_{i}") for i in range(c.body_layers)]
        self.top = [AttentionBlock(c, dt, name=f"top_{i}") for i in range(c.attn_layers)]
        self.registers = self.param("registers", default_init(), (c.registers, c.dim))
        self.enc_norm = ZCRMSNorm(dtype=dt)
        self.level_norms = [ZCRMSNorm(dtype=dt, name=f"level_norm_{i}") for i in range(c.attn_layers)]
        self.level_gates = self.param("level_gates", jinit.zeros, (c.attn_layers, c.dim))
        self.dense = DenseHead(c, dt)
        self.slot_proj = nn.Dense(c.dim, dtype=dt, use_bias=False, kernel_init=default_init())
        self.slot_pool = nn.Dense(c.dim, dtype=dt, use_bias=False, kernel_init=jinit.zeros)
        self.slot_norm = ZCRMSNorm(dtype=dt)
        self.reader = Reader(c, dt)
        self.embedding, self.stack, self.engrams = decoder_modules(c, dt)
        self.pe_gate = self.param("pe_gate", jinit.zeros, (1,))

    def ground(self, pixels, extent):
        c = self.cfg
        x, stages = self.stem(pixels, extent)
        grid = x.shape[1]
        valid = stage_mask(extent, grid, c.patch).reshape(len(x), grid * grid)
        keep = valid[..., None].astype(x.dtype)
        x = x.reshape(len(x), grid * grid, c.dim) * keep
        for block in self.body:
            x = block(x, keep, grid)
        cos, sin = rope_2d(c.attn_qk_dim, grid, c.enc_rope)
        rope = (jnp.concatenate([cos, jnp.ones((c.registers, cos.shape[1]), cos.dtype)]),
                jnp.concatenate([sin, jnp.zeros((c.registers, sin.shape[1]), sin.dtype)]))
        x = jnp.concatenate([x, jnp.broadcast_to(self.registers.astype(x.dtype), (len(x), c.registers, c.dim))], 1)
        seen = jnp.concatenate([valid, jnp.ones((len(x), c.registers), bool)], 1)
        mask = jnp.broadcast_to(seen[:, None, None, :], (len(x), 1, seen.shape[1], seen.shape[1]))
        held = seen[..., None].astype(x.dtype)
        levels = [x]
        for block in self.top:
            x = block(x, mask, held, rope)
            levels.append(x)
        cells = grid * grid
        enc = self.enc_norm(x[:, :cells])
        enc = enc + sum(norm(level[:, :cells]) * self.level_gates[i].astype(enc.dtype)
                        for i, (norm, level) in enumerate(zip(self.level_norms, levels[:-1])))
        enc = enc * held[:, :cells]
        heat, size, offset, feat, _ = self.dense(enc, stages, extent)
        return enc, valid, heat, size, offset, feat

    def slots(self, feat, boxes, count, base, enc, valid):
        c = self.cfg
        b, f, k = feat.shape[0], feat.shape[1], boxes.shape[1]
        corners = boxes.astype(jnp.float32) / SCALE
        picked = jnp.take_along_axis(feat.reshape(b, f * f, -1), centre_cell(corners, f)[..., None], 1)
        x = self.slot_proj(jnp.concatenate([picked, box_features(corners).astype(picked.dtype)], -1))
        x = x + self.slot_pool(box_pool(enc, valid, corners, c.grid))
        x = self.slot_norm(x) + self.embedding(base + jnp.arange(k))[None].astype(x.dtype) * math.sqrt(c.dim)
        used = jnp.arange(k)[None] < count[:, None]
        return x * used[..., None].astype(x.dtype), used

    def memory(self, enc, valid, extra):
        pe = sinusoids_2d(self.cfg.dim, self.cfg.grid).astype(enc.dtype)
        mem = jnp.concatenate([enc + nn.sigmoid(self.pe_gate).astype(enc.dtype) * pe, *[x.astype(enc.dtype) for x, _ in extra]], 1)
        return mem, jnp.concatenate([valid, *[used for _, used in extra]], 1)

    def logits(self, tokens, mem, mem_mask, quant=False):
        return attend(self, tokens, _aq(mem, quant), mem_mask, quant)

    def __call__(self, pixels, extent, tokens):
        c = self.cfg
        enc, valid, _, _, _, feat = self.ground(pixels, extent)
        none = jnp.zeros((len(pixels),), jnp.int32)
        extra = [self.slots(feat, jnp.zeros((len(pixels), n, 4), jnp.int32), none, base, enc, valid)
                 for n, base in ((c.detections, c.detection_base), (c.regions, c.region_base))]
        return self.logits(tokens, *self.memory(enc, valid, extra)), self.reader(jnp.zeros((1, CROP_HEIGHT, CROP_WIDTH, 3), jnp.uint8))


def peaks(heat, size, offset, k, extent, canvas):
    b, g = heat.shape[:2]
    p = jax.nn.sigmoid(heat.astype(jnp.float32))
    pooled = jax.lax.reduce_window(p, -jnp.inf, jax.lax.max, (1, 3, 3, 1), (1, 1, 1, 1), "SAME")
    inside = stage_mask(extent, g, canvas // g)[..., None]
    p = jnp.where(inside, jnp.where(p == pooled, p, 0.0), -1.0).transpose(0, 3, 1, 2).reshape(b, 2, g * g)
    score, index = jax.lax.top_k(p, k)
    wh = size.astype(jnp.float32).reshape(b, g * g, 2, 2).transpose(0, 2, 1, 3)
    shift = offset.astype(jnp.float32).reshape(b, g * g, 2, 2).transpose(0, 2, 1, 3)
    wh, shift = jnp.take_along_axis(wh, index[..., None], 2), jnp.take_along_axis(shift, index[..., None], 2)
    x, y = index % g + shift[..., 0], index // g + shift[..., 1]
    w, h = jnp.abs(wh[..., 0]), jnp.abs(wh[..., 1])
    limit = (extent.astype(jnp.float32) * (SCALE / canvas))[:, None, None, ::-1]
    boxes = jnp.clip(jnp.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], -1) * (SCALE / g), 0, jnp.tile(limit, 2))
    return boxes, score


def select(boxes, scores, k):
    boxes, scores = boxes[:, :k], scores[:, :k]
    keep = scores >= CUTOFF
    rows = ((boxes[..., 1] + boxes[..., 3]) / 2) // (SCALE / 16)
    order = jnp.argsort(jnp.where(keep, rows * 10000.0 + (boxes[..., 0] + boxes[..., 2]) / 2, jnp.inf), axis=1)
    return jnp.take_along_axis(boxes, order[..., None], 1), jnp.take_along_axis(scores, order, 1), keep.sum(1).astype(jnp.int32)


def see(cfg, params, pixels, extent):
    model = Mirage(cfg)
    enc, valid, heat, size, offset, feat = model.apply({"params": params}, pixels, extent, method=Mirage.ground)
    boxes, scores = peaks(heat, size, offset, min(max(cfg.detections, cfg.regions), heat.shape[1] * heat.shape[2]),
                          extent, cfg.canvas)
    found = [select(boxes[:, group], scores[:, group], k) for group, k in ((0, cfg.detections), (1, cfg.regions))]
    extra = [model.apply({"params": params}, feat, jnp.round(kept).astype(jnp.int32), count, base, enc, valid,
                         method=Mirage.slots)
             for (kept, _, count), base in zip(found, (cfg.detection_base, cfg.region_base))]
    return (*model.apply({"params": params}, enc, valid, extra, method=Mirage.memory), found)


def _linear_taps(s, d, area, clamp):
    inverse, at, weight = d / s, np.zeros(d, np.int64), np.zeros((d, 2), np.int64)
    scale = 1.0 / inverse
    for o in range(d):
        if area:
            x = math.floor(o * scale)
            f = np.float32((o + 1) - (x + 1) * inverse)
            f = np.float32(0.0) if f <= 0 else f - np.floor(f)
        else:
            f = np.float32((o + 0.5) * scale - 0.5)
            x = int(np.floor(f))
            f = f - np.float32(x)
        if clamp and x < 0:
            x, f = 0, np.float32(0.0)
        if clamp and x >= s - 1:
            x, f = s - 1, np.float32(0.0)
        at[o], weight[o] = x, (np.rint((np.float32(1.0) - f) * np.float32(2048.0)), np.rint(f * np.float32(2048.0)))
    return at, weight


def _resize_linear(rgb, dw, dh, area):
    sh, sw = rgb.shape[:2]
    xs, xw = _linear_taps(sw, dw, area, True)
    ys, yw = _linear_taps(sh, dh, area, False)
    src = rgb.astype(np.int64)
    rows = src[:, xs] * xw[None, :, 0, None] + src[:, np.minimum(xs + 1, sw - 1)] * xw[None, :, 1, None]
    top, bottom = rows[np.clip(ys, 0, sh - 1)] >> 4, rows[np.clip(ys + 1, 0, sh - 1)] >> 4
    out = (((top * yw[:, 0, None, None]) >> 16) + ((bottom * yw[:, 1, None, None]) >> 16) + 2) >> 2
    return np.clip(out, 0, 255).astype(np.uint8)


def _area_taps(s, d, scale):
    taps = []
    for o in range(d):
        start = o * scale
        end, cell = start + scale, min(scale, s - start)
        last = min(math.floor(end), s - 1)
        first = min(math.ceil(start), last)
        mine = [(first - 1, (first - start) / cell)] if first - start > 1e-3 else []
        mine += [(i, 1.0 / cell) for i in range(first, last)]
        mine += [(last, min(end - last, 1.0, cell) / cell)] if end - last > 1e-3 else []
        taps.append(mine)
    width = max(len(t) for t in taps)
    index = np.array([[i for i, _ in t] + [0] * (width - len(t)) for t in taps])
    weight = np.array([[w for _, w in t] + [0.0] * (width - len(t)) for t in taps], np.float32)
    return index, weight


def _resize_area(rgb, dw, dh, scale_x, scale_y):
    sh, sw = rgb.shape[:2]
    xi, xw = _area_taps(sw, dw, scale_x)
    yi, yw = _area_taps(sh, dh, scale_y)
    src, rows = rgb.astype(np.float32), np.zeros((sh, dw, 3), np.float32)
    for j in range(xi.shape[1]):
        rows = rows + src[:, xi[:, j]] * xw[None, :, j, None]
    total = np.zeros((dh, dw, 3), np.float32)
    for j in range(yi.shape[1]):
        total = total + yw[:, j, None, None] * rows[yi[:, j]]
    return np.clip(np.rint(total), 0, 255).astype(np.uint8)


def resize(rgb, dw, dh, area):
    sh, sw = rgb.shape[:2]
    if (sw, sh) == (dw, dh):
        return rgb
    scale_x, scale_y = 1.0 / (dw / sw), 1.0 / (dh / sh)
    fx, fy = round(scale_x), round(scale_y)
    whole = abs(scale_x - fx) < np.finfo(float).eps and abs(scale_y - fy) < np.finfo(float).eps
    area = area or whole and fx == fy == 2
    if not area or scale_x < 1 or scale_y < 1:
        return _resize_linear(rgb, dw, dh, area)
    if not whole:
        return _resize_area(rgb, dw, dh, scale_x, scale_y)
    total = rgb[:dh * fy, :dw * fx].astype(np.int64).reshape(dh, fy, dw, fx, 3).sum((1, 3))
    if fx == fy == 2:
        return ((total + 2) >> 2).astype(np.uint8)
    return np.clip(np.rint(total.astype(np.float32) * np.float32(1.0 / (fx * fy))), 0, 255).astype(np.uint8)


def letterbox(rgb, cfg):
    height, width = rgb.shape[:2]
    scale = min(cfg.canvas / max(width, 1), cfg.canvas / max(height, 1))

    def snap(value):
        up = min(cfg.canvas, math.ceil(value / cfg.patch) * cfg.patch)
        return up if up > 0 and up / max(value, 1e-6) <= SNAP_STRETCH else max(cfg.patch, math.floor(value / cfg.patch) * cfg.patch)

    ew, eh = snap(width * scale), snap(height * scale)
    pixels = np.full((cfg.canvas, cfg.canvas, 3), PAD_FILL, np.uint8)
    pixels[:eh, :ew] = resize(rgb, ew, eh, ew < width or eh < height)
    return pixels, np.array([eh, ew], np.int32)


def load_mirage(path):
    from .checkpoints import read_checkpoint

    ckpt = read_checkpoint(path)
    return ckpt["params"], MirageConfig.from_saved(ckpt["config"])
