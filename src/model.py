# ruff: noqa: F821, RUF016

from __future__ import annotations

import math

from exo import proc
from exo.libs.externs import expf, select

from externs import clamps, erff, fabsf, lrintf, sqrtf

INV_SQRT2 = 1.0 / math.sqrt(2.0)

CHUNK = 8
C_DIM = 40
SPEC = 1539

DUR_W = 32
DUR_BLOCKS = 3
DUR_CLIP_LO = 1.0
DUR_CLIP_HI = 80.0

AC_W = 48
AC_TOK_BLOCKS = 3
AC_FRM_BLOCKS = 5

BLOCK_K = 5
BLOCK_PAD = BLOCK_K // 2

DEC_W = 76
DEC_E = 304
DEC_R = 12
DEC_HEAD = 48
DEC_BLOCKS = 5
DEC_INP_K = 3
DEC_INP_PAD = DEC_INP_K // 2
DEC_DW_K = 7
DEC_DW_PAD = DEC_DW_K // 2
DEC_HALO = DEC_INP_PAD + DEC_BLOCKS * DEC_DW_PAD

C_DIM_P = 48
DEC_W_P = 80
DEC_R_P = 16


@proc
def quantize_per_token(
    C: size,
    P: size,
    T: size,
    x: [f32][C, T],
    out: [i8][T, P],
    scale: [f32][T],
):
    for t in seq(0, T):
        amax: f32
        amax = 0.0
        for c in seq(0, C):
            ax: f32
            ax = fabsf(x[c, t])
            amax = select(amax, ax, ax, amax)
        inv_scale: f32
        inv_scale = select(0.0, amax, 127.0 / amax, 0.0)
        scale[t] = amax / 127.0
        for c in seq(0, P):
            if c < C:
                q: i32
                q = lrintf(x[c, t] * inv_scale)
                out[t, c] = clamps(q)
            else:
                out[t, c] = 0


@proc
def linear(
    IC: size,
    P: size,
    OC: size,
    T: size,
    x: [f32][IC, T],
    weight: [i8][OC, P],
    weight_scale: [f32][OC],
    out: [f32][OC, T],
):
    x_i8: i8[T, P]
    x_scale: f32[T]
    quantize_per_token(IC, P, T, x, x_i8, x_scale)
    for o in seq(0, OC):
        for t in seq(0, T):
            dot_i32: i32
            dot_i32 = 0
            for i in seq(0, P):
                x_i32: i32
                w_i32: i32
                x_i32 = x_i8[t, i]
                w_i32 = weight[o, i]
                dot_i32 += w_i32 * x_i32
            dot_f32: f32
            dot_f32 = dot_i32
            out[o, t] = dot_f32 * x_scale[t] * weight_scale[o]


@proc
def conv1d(
    IC: size,
    P: size,
    OC: size,
    K: size,
    T: size,
    x: [f32][IC, T + K - 1],
    weight: [i8][OC, K, P],
    weight_scale: [f32][OC],
    out: [f32][OC, T],
):
    x_i8: i8[T + K - 1, P]
    x_scale: f32[T + K - 1]
    quantize_per_token(IC, P, T + K - 1, x, x_i8, x_scale)
    for o in seq(0, OC):
        for t in seq(0, T):
            acc: f32
            acc = 0.0
            for k in seq(0, K):
                dot_i32: i32
                dot_i32 = 0
                for i in seq(0, P):
                    x_i32: i32
                    w_i32: i32
                    x_i32 = x_i8[t + k, i]
                    w_i32 = weight[o, k, i]
                    dot_i32 += w_i32 * x_i32
                dot_f32: f32
                dot_f32 = dot_i32
                acc += dot_f32 * x_scale[t + k]
            out[o, t] = acc * weight_scale[o]


@proc
def depthwise_conv1d(
    C: size,
    K: size,
    T: size,
    x: [f32][C, T + K - 1],
    weight: [i8][C, K],
    weight_scale: [f32][C],
    out: [f32][C, T],
):
    x_i8: i8[T + K - 1, C]
    x_scale: f32[T + K - 1]
    quantize_per_token(C, C, T + K - 1, x, x_i8, x_scale)
    for c in seq(0, C):
        for t in seq(0, T):
            acc: f32
            acc = 0.0
            for k in seq(0, K):
                x_i32: i32
                w_i32: i32
                prod: f32
                x_i32 = x_i8[t + k, c]
                w_i32 = weight[c, k]
                prod = w_i32 * x_i32
                acc += prod * x_scale[t + k]
            out[c, t] = acc * weight_scale[c]


@proc
def layer_norm(
    C: size, T: size, x: [f32][C, T], weight: [f32][C], bias: [f32][C], C_f32: f32
):
    for t in seq(0, T):
        mean: f32
        mean = 0.0
        for c in seq(0, C):
            mean += x[c, t]
        mean = mean / C_f32
        var: f32
        var = 0.0
        for c in seq(0, C):
            var += (x[c, t] - mean) * (x[c, t] - mean)
        var = var / C_f32
        rstd: f32
        rstd = 1.0 / sqrtf(var + 1e-5)
        for c in seq(0, C):
            x[c, t] = (x[c, t] - mean) * rstd * weight[c] + bias[c]


@proc
def relu(C: size, T: size, x: [f32][C, T]):
    for c in seq(0, C):
        for t in seq(0, T):
            x[c, t] = select(x[c, t], 0.0, 0.0, x[c, t])


@proc
def gelu(C: size, T: size, x: [f32][C, T]):
    for c in seq(0, C):
        for t in seq(0, T):
            x[c, t] = 0.5 * x[c, t] * (1.0 + erff(x[c, t] * INV_SQRT2))


@proc
def add(C: size, T: size, x: [f32][C, T], other: [f32][C, T], alpha: f32):
    for c in seq(0, C):
        for t in seq(0, T):
            x[c, t] += alpha * other[c, t]


@proc
def add_bias(C: size, T: size, x: [f32][C, T], bias: [f32][C]):
    for c in seq(0, C):
        for t in seq(0, T):
            x[c, t] += bias[c]


@proc
def copy(C: size, T: size, src: [f32][C, T], dst: [f32][C, T]):
    for c in seq(0, C):
        for t in seq(0, T):
            dst[c, t] = src[c, t]


@proc
def cat(
    C: size, A: size, B: size, a: [f32][C, A], b: [f32][C, B], out: [f32][C, A + B]
):
    for c in seq(0, C):
        for t in seq(0, A):
            out[c, t] = a[c, t]
        for t in seq(0, B):
            out[c, A + t] = b[c, t]


@proc
def mask(C: size, T: size, x: [f32][C, T], offset: index, length: index):
    for t in seq(0, T):
        if offset + t < 0 or offset + t >= length:
            for c in seq(0, C):
                x[c, t] = 0.0


@proc
def sanotts_duration(
    offset: index,
    length: index,
    s_v: f32,
    x: f32[DUR_W, CHUNK],
    d: i32[CHUNK],
    c1_cache: f32[DUR_BLOCKS, DUR_W, 2 * BLOCK_PAD],
    c2_cache: f32[DUR_BLOCKS, DUR_W, 2 * BLOCK_PAD],
    c1_weight: i8[DUR_BLOCKS, DUR_W, BLOCK_K, DUR_W],
    c1_weight_scale: f32[DUR_BLOCKS, DUR_W],
    c1_bias: f32[DUR_BLOCKS, DUR_W],
    c2_weight: i8[DUR_BLOCKS, DUR_W, BLOCK_K, DUR_W],
    c2_weight_scale: f32[DUR_BLOCKS, DUR_W],
    c2_bias: f32[DUR_BLOCKS, DUR_W],
    norm_weight: f32[DUR_BLOCKS, DUR_W],
    norm_bias: f32[DUR_BLOCKS, DUR_W],
    gamma: f32[DUR_BLOCKS],
    proj_weight: i8[1, DUR_W],
    proj_weight_scale: f32[1],
    proj_bias: f32[1],
):
    h: f32[DUR_W, CHUNK]
    c_f32: f32
    c_f32 = DUR_W
    copy(DUR_W, CHUNK, x, h)
    for b in seq(0, DUR_BLOCKS):
        c1_win: f32[DUR_W, 2 * BLOCK_PAD + CHUNK]
        c2_win: f32[DUR_W, 2 * BLOCK_PAD + CHUNK]
        a: f32[DUR_W, CHUNK]
        y: f32[DUR_W, CHUNK]
        gamma_b: f32
        cat(DUR_W, 2 * BLOCK_PAD, CHUNK, c1_cache[b, :, :], h, c1_win)
        copy(
            DUR_W,
            2 * BLOCK_PAD,
            c1_win[:, CHUNK : CHUNK + 2 * BLOCK_PAD],
            c1_cache[b, :, :],
        )
        conv1d(
            DUR_W,
            DUR_W,
            DUR_W,
            BLOCK_K,
            CHUNK,
            c1_win,
            c1_weight[b, :, :, :],
            c1_weight_scale[b, :],
            a,
        )
        add_bias(DUR_W, CHUNK, a, c1_bias[b, :])
        relu(DUR_W, CHUNK, a)
        mask(DUR_W, CHUNK, a, offset - 2 * BLOCK_PAD * b - BLOCK_PAD, length)
        cat(DUR_W, 2 * BLOCK_PAD, CHUNK, c2_cache[b, :, :], a, c2_win)
        copy(
            DUR_W,
            2 * BLOCK_PAD,
            c2_win[:, CHUNK : CHUNK + 2 * BLOCK_PAD],
            c2_cache[b, :, :],
        )
        conv1d(
            DUR_W,
            DUR_W,
            DUR_W,
            BLOCK_K,
            CHUNK,
            c2_win,
            c2_weight[b, :, :, :],
            c2_weight_scale[b, :],
            y,
        )
        add_bias(DUR_W, CHUNK, y, c2_bias[b, :])
        layer_norm(DUR_W, CHUNK, y, norm_weight[b, :], norm_bias[b, :], c_f32)
        copy(DUR_W, CHUNK, c1_win[:, 0:CHUNK], h)
        gamma_b = gamma[b]
        add(DUR_W, CHUNK, h, y, gamma_b)
        mask(DUR_W, CHUNK, h, offset - 2 * BLOCK_PAD * (b + 1), length)
    log_d: f32[1, CHUNK]
    linear(DUR_W, DUR_W, 1, CHUNK, h, proj_weight, proj_weight_scale, log_d)
    add_bias(1, CHUNK, log_d, proj_bias)
    for t in seq(0, CHUNK):
        d_f32: f32
        d_f32 = lrintf(s_v * expf(log_d[0, t]))
        d_f32 = select(d_f32, DUR_CLIP_LO, DUR_CLIP_LO, d_f32)
        d[t] = select(DUR_CLIP_HI, d_f32, DUR_CLIP_HI, d_f32)


@proc
def sanotts_acoustic_tokens(
    offset: index,
    length: index,
    x: f32[AC_W, CHUNK],
    out: f32[AC_W, CHUNK],
    c1_cache: f32[AC_TOK_BLOCKS, AC_W, 2 * BLOCK_PAD],
    c2_cache: f32[AC_TOK_BLOCKS, AC_W, 2 * BLOCK_PAD],
    c1_weight: i8[AC_TOK_BLOCKS, AC_W, BLOCK_K, AC_W],
    c1_weight_scale: f32[AC_TOK_BLOCKS, AC_W],
    c1_bias: f32[AC_TOK_BLOCKS, AC_W],
    c2_weight: i8[AC_TOK_BLOCKS, AC_W, BLOCK_K, AC_W],
    c2_weight_scale: f32[AC_TOK_BLOCKS, AC_W],
    c2_bias: f32[AC_TOK_BLOCKS, AC_W],
    norm_weight: f32[AC_TOK_BLOCKS, AC_W],
    norm_bias: f32[AC_TOK_BLOCKS, AC_W],
):
    one: f32
    one = 1.0
    c_f32: f32
    c_f32 = AC_W
    copy(AC_W, CHUNK, x, out)
    for b in seq(0, AC_TOK_BLOCKS):
        c1_win: f32[AC_W, 2 * BLOCK_PAD + CHUNK]
        c2_win: f32[AC_W, 2 * BLOCK_PAD + CHUNK]
        a: f32[AC_W, CHUNK]
        y: f32[AC_W, CHUNK]
        cat(AC_W, 2 * BLOCK_PAD, CHUNK, c1_cache[b, :, :], out, c1_win)
        copy(
            AC_W,
            2 * BLOCK_PAD,
            c1_win[:, CHUNK : CHUNK + 2 * BLOCK_PAD],
            c1_cache[b, :, :],
        )
        conv1d(
            AC_W,
            AC_W,
            AC_W,
            BLOCK_K,
            CHUNK,
            c1_win,
            c1_weight[b, :, :, :],
            c1_weight_scale[b, :],
            a,
        )
        add_bias(AC_W, CHUNK, a, c1_bias[b, :])
        relu(AC_W, CHUNK, a)
        mask(AC_W, CHUNK, a, offset - 2 * BLOCK_PAD * b - BLOCK_PAD, length)
        cat(AC_W, 2 * BLOCK_PAD, CHUNK, c2_cache[b, :, :], a, c2_win)
        copy(
            AC_W,
            2 * BLOCK_PAD,
            c2_win[:, CHUNK : CHUNK + 2 * BLOCK_PAD],
            c2_cache[b, :, :],
        )
        conv1d(
            AC_W,
            AC_W,
            AC_W,
            BLOCK_K,
            CHUNK,
            c2_win,
            c2_weight[b, :, :, :],
            c2_weight_scale[b, :],
            y,
        )
        add_bias(AC_W, CHUNK, y, c2_bias[b, :])
        layer_norm(AC_W, CHUNK, y, norm_weight[b, :], norm_bias[b, :], c_f32)
        copy(AC_W, CHUNK, c1_win[:, 0:CHUNK], out)
        add(AC_W, CHUNK, out, y, one)
        mask(AC_W, CHUNK, out, offset - 2 * BLOCK_PAD * (b + 1), length)


@proc
def sanotts_acoustic_frames(
    offset: index,
    length: index,
    x: f32[AC_W, CHUNK],
    c: f32[C_DIM, CHUNK],
    c1_cache: f32[AC_FRM_BLOCKS, AC_W, 2 * BLOCK_PAD],
    c2_cache: f32[AC_FRM_BLOCKS, AC_W, 2 * BLOCK_PAD],
    c1_weight: i8[AC_FRM_BLOCKS, AC_W, BLOCK_K, AC_W],
    c1_weight_scale: f32[AC_FRM_BLOCKS, AC_W],
    c1_bias: f32[AC_FRM_BLOCKS, AC_W],
    c2_weight: i8[AC_FRM_BLOCKS, AC_W, BLOCK_K, AC_W],
    c2_weight_scale: f32[AC_FRM_BLOCKS, AC_W],
    c2_bias: f32[AC_FRM_BLOCKS, AC_W],
    norm_weight: f32[AC_FRM_BLOCKS, AC_W],
    norm_bias: f32[AC_FRM_BLOCKS, AC_W],
    out_weight: i8[C_DIM, AC_W],
    out_weight_scale: f32[C_DIM],
):
    h: f32[AC_W, CHUNK]
    one: f32
    one = 1.0
    c_f32: f32
    c_f32 = AC_W
    copy(AC_W, CHUNK, x, h)
    for b in seq(0, AC_FRM_BLOCKS):
        c1_win: f32[AC_W, 2 * BLOCK_PAD + CHUNK]
        c2_win: f32[AC_W, 2 * BLOCK_PAD + CHUNK]
        a: f32[AC_W, CHUNK]
        y: f32[AC_W, CHUNK]
        cat(AC_W, 2 * BLOCK_PAD, CHUNK, c1_cache[b, :, :], h, c1_win)
        copy(
            AC_W,
            2 * BLOCK_PAD,
            c1_win[:, CHUNK : CHUNK + 2 * BLOCK_PAD],
            c1_cache[b, :, :],
        )
        conv1d(
            AC_W,
            AC_W,
            AC_W,
            BLOCK_K,
            CHUNK,
            c1_win,
            c1_weight[b, :, :, :],
            c1_weight_scale[b, :],
            a,
        )
        add_bias(AC_W, CHUNK, a, c1_bias[b, :])
        relu(AC_W, CHUNK, a)
        mask(AC_W, CHUNK, a, offset - 2 * BLOCK_PAD * b - BLOCK_PAD, length)
        cat(AC_W, 2 * BLOCK_PAD, CHUNK, c2_cache[b, :, :], a, c2_win)
        copy(
            AC_W,
            2 * BLOCK_PAD,
            c2_win[:, CHUNK : CHUNK + 2 * BLOCK_PAD],
            c2_cache[b, :, :],
        )
        conv1d(
            AC_W,
            AC_W,
            AC_W,
            BLOCK_K,
            CHUNK,
            c2_win,
            c2_weight[b, :, :, :],
            c2_weight_scale[b, :],
            y,
        )
        add_bias(AC_W, CHUNK, y, c2_bias[b, :])
        layer_norm(AC_W, CHUNK, y, norm_weight[b, :], norm_bias[b, :], c_f32)
        copy(AC_W, CHUNK, c1_win[:, 0:CHUNK], h)
        add(AC_W, CHUNK, h, y, one)
        mask(AC_W, CHUNK, h, offset - 2 * BLOCK_PAD * (b + 1), length)
    linear(AC_W, AC_W, C_DIM, CHUNK, h, out_weight, out_weight_scale, c)


@proc
def sanotts_decoder(
    offset: index,
    length: index,
    c: f32[C_DIM, CHUNK],
    spec: f32[SPEC, CHUNK],
    inp_cache: f32[C_DIM, 2 * DEC_INP_PAD],
    dw_cache: f32[DEC_BLOCKS, DEC_W, 2 * DEC_DW_PAD],
    c_cache: f32[DEC_BLOCKS, C_DIM, DEC_DW_PAD],
    inp_weight: i8[DEC_W, DEC_INP_K, C_DIM_P],
    inp_weight_scale: f32[DEC_W],
    inp_bias: f32[DEC_W],
    dw_weight: i8[DEC_BLOCKS, DEC_W, DEC_DW_K],
    dw_weight_scale: f32[DEC_BLOCKS, DEC_W],
    cdown_weight: i8[DEC_BLOCKS, DEC_R, C_DIM_P],
    cdown_weight_scale: f32[DEC_BLOCKS, DEC_R],
    cdown_bias: f32[DEC_BLOCKS, DEC_R],
    cup_weight: i8[DEC_BLOCKS, DEC_W, DEC_R_P],
    cup_weight_scale: f32[DEC_BLOCKS, DEC_W],
    cup_bias: f32[DEC_BLOCKS, DEC_W],
    pw1_weight: i8[DEC_BLOCKS, DEC_E, DEC_W_P],
    pw1_weight_scale: f32[DEC_BLOCKS, DEC_E],
    pw1_bias: f32[DEC_BLOCKS, DEC_E],
    pw2_weight: i8[DEC_BLOCKS, DEC_W, DEC_E],
    pw2_weight_scale: f32[DEC_BLOCKS, DEC_W],
    pw2_bias: f32[DEC_BLOCKS, DEC_W],
    gamma: f32[DEC_BLOCKS],
    hdown_weight: i8[DEC_HEAD, DEC_W_P],
    hdown_weight_scale: f32[DEC_HEAD],
    hdown_bias: f32[DEC_HEAD],
    hout_weight: i8[SPEC, DEC_HEAD],
    hout_weight_scale: f32[SPEC],
    hout_bias: f32[SPEC],
):
    inp_win: f32[C_DIM, 2 * DEC_INP_PAD + CHUNK]
    h: f32[DEC_W, CHUNK]
    c_delayed: f32[C_DIM, CHUNK]
    one: f32
    one = 1.0
    cat(C_DIM, 2 * DEC_INP_PAD, CHUNK, inp_cache, c, inp_win)
    copy(
        C_DIM,
        2 * DEC_INP_PAD,
        inp_win[:, CHUNK : CHUNK + 2 * DEC_INP_PAD],
        inp_cache,
    )
    conv1d(
        C_DIM,
        C_DIM_P,
        DEC_W,
        DEC_INP_K,
        CHUNK,
        inp_win,
        inp_weight,
        inp_weight_scale,
        h,
    )
    add_bias(DEC_W, CHUNK, h, inp_bias)
    mask(DEC_W, CHUNK, h, offset - DEC_INP_PAD, length)
    copy(C_DIM, CHUNK, inp_win[:, DEC_INP_PAD : DEC_INP_PAD + CHUNK], c_delayed)
    for b in seq(0, DEC_BLOCKS):
        dw_win: f32[DEC_W, 2 * DEC_DW_PAD + CHUNK]
        c_win: f32[C_DIM, DEC_DW_PAD + CHUNK]
        a: f32[DEC_W, CHUNK]
        r: f32[DEC_R, CHUNK]
        g: f32[DEC_W, CHUNK]
        e: f32[DEC_E, CHUNK]
        y: f32[DEC_W, CHUNK]
        gamma_b: f32
        cat(C_DIM, DEC_DW_PAD, CHUNK, c_cache[b, :, :], c_delayed, c_win)
        copy(
            C_DIM,
            DEC_DW_PAD,
            c_win[:, CHUNK : CHUNK + DEC_DW_PAD],
            c_cache[b, :, :],
        )
        copy(C_DIM, CHUNK, c_win[:, 0:CHUNK], c_delayed)
        linear(
            C_DIM,
            C_DIM_P,
            DEC_R,
            CHUNK,
            c_delayed,
            cdown_weight[b, :, :],
            cdown_weight_scale[b, :],
            r,
        )
        add_bias(DEC_R, CHUNK, r, cdown_bias[b, :])
        linear(
            DEC_R,
            DEC_R_P,
            DEC_W,
            CHUNK,
            r,
            cup_weight[b, :, :],
            cup_weight_scale[b, :],
            g,
        )
        add_bias(DEC_W, CHUNK, g, cup_bias[b, :])
        cat(DEC_W, 2 * DEC_DW_PAD, CHUNK, dw_cache[b, :, :], h, dw_win)
        copy(
            DEC_W,
            2 * DEC_DW_PAD,
            dw_win[:, CHUNK : CHUNK + 2 * DEC_DW_PAD],
            dw_cache[b, :, :],
        )
        depthwise_conv1d(
            DEC_W,
            DEC_DW_K,
            CHUNK,
            dw_win,
            dw_weight[b, :, :],
            dw_weight_scale[b, :],
            a,
        )
        add(DEC_W, CHUNK, a, g, one)
        linear(
            DEC_W,
            DEC_W_P,
            DEC_E,
            CHUNK,
            a,
            pw1_weight[b, :, :],
            pw1_weight_scale[b, :],
            e,
        )
        add_bias(DEC_E, CHUNK, e, pw1_bias[b, :])
        gelu(DEC_E, CHUNK, e)
        linear(
            DEC_E,
            DEC_E,
            DEC_W,
            CHUNK,
            e,
            pw2_weight[b, :, :],
            pw2_weight_scale[b, :],
            y,
        )
        add_bias(DEC_W, CHUNK, y, pw2_bias[b, :])
        copy(DEC_W, CHUNK, dw_win[:, DEC_DW_PAD : DEC_DW_PAD + CHUNK], h)
        gamma_b = gamma[b]
        add(DEC_W, CHUNK, h, y, gamma_b)
        mask(DEC_W, CHUNK, h, offset - DEC_INP_PAD - DEC_DW_PAD * (b + 1), length)
    if offset - DEC_HALO + CHUNK > 0 and offset - DEC_HALO < length:
        hr: f32[DEC_HEAD, CHUNK]
        linear(
            DEC_W,
            DEC_W_P,
            DEC_HEAD,
            CHUNK,
            h,
            hdown_weight,
            hdown_weight_scale,
            hr,
        )
        add_bias(DEC_HEAD, CHUNK, hr, hdown_bias)
        gelu(DEC_HEAD, CHUNK, hr)
        linear(
            DEC_HEAD,
            DEC_HEAD,
            SPEC,
            CHUNK,
            hr,
            hout_weight,
            hout_weight_scale,
            spec,
        )
        add_bias(SPEC, CHUNK, spec, hout_bias)
