from __future__ import annotations

from contextlib import suppress

from exo.API_cursors import (
    AllocCursor,
    BlockCursor,
    CallCursor,
    ForCursor,
    IfCursor,
    InvalidCursor,
    LiteralCursor,
    WindowStmtCursor,
)
from exo.stdlib.scheduling import (
    SchedulingError,
    autofission,
    bind_expr,
    call_eqv,
    cut_loop,
    delete_pass,
    divide_dim,
    divide_loop,
    eliminate_dead_code,
    expand_dim,
    extract_subproc,
    fission,
    fuse,
    inline,
    inline_window,
    lift_alloc,
    reorder_loops,
    reorder_stmts,
    replace,
    resize_dim,
    reuse_buffer,
    set_memory,
    shift_loop,
    simplify,
    sink_alloc,
    stage_mem,
    unroll_buffer,
    unroll_loop,
)

import model as m
from esp32s3 import (
    PIE_ACCX,
    PIE_QR,
    SRAM_STATIC_ALIGNED_16,
    pie_rur_accx,
    pie_vld_4xf32,
    pie_vld_16xi8,
    pie_vmulas_accx_16xi8,
    pie_vmulas_accx_ld_16xi8,
    pie_vmulas_accx_ld_rhs_16xi8,
    pie_vst_4xf32,
    pie_zero_accx,
)

QT_BLOCK = 4
LN_BLOCK = 4
UNROLL = 4


def _expr(c) -> str:
    return str(c._impl._node)


def _same(a, b) -> bool:
    return a._impl._node is b._impl._node


def _find(p, pattern):
    try:
        return p.find(pattern, many=True)
    except SchedulingError:
        return []


def _loops(p, name: str):
    try:
        return p.find_loop(name, many=True)
    except SchedulingError:
        return []


def _loop_of(c):
    c = c.parent()
    while not isinstance(c, ForCursor):
        c = c.parent()
    return c


def _tensors(block):
    for s in block:
        if isinstance(s, AllocCursor) and s.is_tensor():
            yield s
        elif isinstance(s, ForCursor):
            yield from _tensors(s.body())
        elif isinstance(s, IfCursor):
            yield from _tensors(s.body())
            if isinstance(s.orelse(), BlockCursor):
                yield from _tensors(s.orelse())


def _drop_trivial_ifs(p):
    while True:
        ifs = _find(p, "if _: _")
        for c in ifs:
            with suppress(SchedulingError):
                p = simplify(eliminate_dead_code(p, c))
                break
        else:
            return simplify(delete_pass(p))


def _base_prefix(idx_str: str, var: str) -> str:
    if idx_str == var:
        return ""
    suffix = f" + {var}"
    if idx_str.endswith(suffix):
        return f"{idx_str[: -len(suffix)]} + "
    prefix = f"{var} + "
    if idx_str.startswith(prefix):
        return f"{idx_str[len(prefix) :]} + "
    raise ValueError(f"Unsupported index expression {idx_str!r} for {var!r}")


def _all_allocs_starting(p, base: str):
    out = []

    def walk(block):
        for s in block:
            if isinstance(s, AllocCursor) and (
                s.name() == base or s.name().startswith(f"{base}_")
            ):
                out.append(s)
            elif isinstance(s, ForCursor):
                walk(s.body())
            elif isinstance(s, IfCursor):
                walk(s.body())
                if isinstance(s.orelse(), BlockCursor):
                    walk(s.orelse())

    walk(p.body())
    return out


def _inline_windows(p):
    """Inline all WindowStmtCursor bindings so zero struct exo_win_* remains."""

    def first_win(block):
        for s in block:
            if isinstance(s, WindowStmtCursor):
                return s
            if isinstance(s, ForCursor):
                r = first_win(s.body())
                if r is not None:
                    return r
            elif isinstance(s, IfCursor):
                r = first_win(s.body())
                if r is not None:
                    return r
                if isinstance(s.orelse(), BlockCursor):
                    r = first_win(s.orelse())
                    if r is not None:
                        return r
        return None

    while True:
        w = first_win(p.body())
        if w is None:
            return simplify(p)
        p = inline_window(p, w)


def _hoist_before(p, target, anchor):
    while not _same(p.forward(target).next(), p.forward(anchor)):
        cur = p.forward(target)
        p = reorder_stmts(p, cur.prev().as_block().expand(0, 1))
    return p


def _hoist_after(p, target, anchor):
    while not _same(p.forward(target).prev(), p.forward(anchor)):
        cur = p.forward(target)
        p = reorder_stmts(p, cur.prev().as_block().expand(0, 1))
    return p


def _sink_before(p, target, anchor):
    while not _same(p.forward(target).next(), p.forward(anchor)):
        cur = p.forward(target)
        p = reorder_stmts(p, cur.as_block().expand(0, 1))
    return p


def _stage_reg_slice(p, block, slice_expr: str, reg_name: str):
    """Stage a length-4 slice into 4 scalar FPU register variables."""
    p = simplify(stage_mem(p, block, slice_expr, reg_name))
    while True:
        lps = [lp for lp in _loops(p, "i0") if reg_name in str(lp._impl._node)]
        if not lps:
            break
        p = unroll_loop(p, lps[0])
    p = unroll_buffer(p, _find(p, f"{reg_name} : _")[0], 0)
    return simplify(p)


def _schedule_quantize_subproc(q):
    """3-loop fissioned, spill-free, constant-stride quantize_per_token."""
    q = _inline_windows(inline(q, "quantize_per_token(_)"))

    t_loop = _loops(q, "t")[0]
    t_len = t_loop.hi().value()
    c_loops = _loops(q, "c")
    c_len = c_loops[0].hi().value()
    p_len = c_loops[1].hi().value()

    if c_len < p_len:
        q = _drop_trivial_ifs(simplify(cut_loop(q, c_loops[1], str(c_len))))
    else:
        q = _drop_trivial_ifs(q)

    # Lift amax[T] and inv_scale[T] to SRAM so we can fission across `for t`,
    # isolating __divsf3 calls from both `c` loops (eliminating all FPU spills!).
    for name in ("amax", "inv_scale"):
        alloc = _find(q, f"{name} : _")[0]
        q = expand_dim(q, alloc, str(t_len), "t")
        q = lift_alloc(q, q.forward(alloc), n_lifts=1)
        q = set_memory(q, q.forward(alloc), SRAM_STATIC_ALIGNED_16)

    t_loop = _loops(q, "t")[0]
    q = fission(q, t_loop.body()[1].after())
    t_rest = _loops(q, "t")[1]
    q = fission(q, t_rest.body()[1].after())
    q = simplify(q)

    # Loop 0 (amax): pick exact divisor <= 8 so every T (8,10,12,14) takes 1-2 passes
    # with zero scalar tail loops and all accumulators resident in FPU registers!
    t_amax = _loops(q, "t")[0]
    ablock = {8: 8, 10: 5, 12: 6, 14: 7}.get(t_len, QT_BLOCK)
    q = simplify(divide_loop(q, t_amax, ablock, ["to_a", "ti_a"], tail="cut"))
    ti_a = _loops(q, "ti_a")[0]
    q = fission(q, ti_a.body()[0].after())
    ti_a_c = _loops(q, "ti_a")[1]
    q = reorder_loops(q, ti_a_c)
    for lp in list(_loops(q, "ti_a")):
        if isinstance(lp.hi(), LiteralCursor) and lp.hi().value() == ablock:
            q = unroll_loop(q, q.forward(lp))
    to_a_body = q.find_loop("to_a").body()
    q = _stage_reg_slice(
        q,
        to_a_body[0 : ablock + 1],
        f"amax[{ablock} * to_a : {ablock} * to_a + {ablock}]",
        "amax_r",
    )
    if t_len == ablock:
        q = simplify(unroll_loop(q, q.find_loop("to_a")))

    # Loop 2 (quantize + optional zero-pad): tile t by 4, reorder c outside ti, stage 4 FPU regs.
    # Also 2-wide-vectorize any size-2 tail (T=10, T=14) so it sweeps `x` once instead of twice.
    t_quant = _loops(q, "t")[-1]
    q = simplify(divide_loop(q, t_quant, QT_BLOCK, ["to_q", "ti_q"], tail="cut"))
    ti_q = _loops(q, "ti_q")[0]
    if len(ti_q.body()) > 1:
        q = fission(q, ti_q.body()[0].after())
    ti_q_c = _loops(q, "ti_q")[0]
    q = reorder_loops(q, ti_q_c)
    for lp in list(_loops(q, "ti_q")):
        if isinstance(lp.hi(), LiteralCursor) and lp.hi().value() == QT_BLOCK:
            q = unroll_loop(q, q.forward(lp))
    to_q_body = q.find_loop("to_q").body()
    q = _stage_reg_slice(q, to_q_body[0], "inv_scale[4 * to_q : 4 * to_q + 4]", "is_r")
    tail_t_loops = [
        lp
        for lp in _loops(q, "t")
        if isinstance(lp.hi(), LiteralCursor) and lp.hi().value() == 2
    ]
    if tail_t_loops:
        tl = tail_t_loops[-1]
        if len(tl.body()) > 1:
            q = fission(q, tl.body()[0].after())
        tl_c = next(
            lp
            for lp in _loops(q, "t")
            if isinstance(lp.hi(), LiteralCursor) and lp.hi().value() == 2
        )
        q = reorder_loops(q, tl_c)
        for lp in list(_loops(q, "t")):
            if isinstance(lp.hi(), LiteralCursor) and lp.hi().value() == 2:
                q = unroll_loop(q, q.forward(lp))

    return simplify(delete_pass(q))


def _schedule_quantize_call(p, q_name: str):
    q_call = p.find("quantize_per_token(_)")
    p, q_sub = extract_subproc(p, q_call, q_name, include_asserts=True)
    q_sub = _schedule_quantize_subproc(q_sub)
    p = call_eqv(p, f"{q_name}(_)", q_sub)
    return simplify(p)


def _pie_dot(
    p,
    width: int,
    i_name: str = "i",
    acc_name: str = "dot_i32",
    unroll_t: int = 2,
    single_qx: bool = False,
    pipe_t: bool = False,
):
    """Schedule a weight-stationary T=8 dot-product subproc.

    All `reuse_buffer` calls run BEFORE `replace(..., pie_*)` so Exo's SMT
    liveness check (`Check_IsDeadAfter`) verifies every register reuse.
    When `pipe_t=True` (with `unroll_t == 2`), fuses the cross-`ti` MAC+load
    boundary inside the small 2-iter `ti` block (~30 stmts, fast & tiny RAM!).
    """
    i_loop = p.find_loop(i_name)
    p = reorder_stmts(p, i_loop.body()[0].expand(0, 1))
    i_loop = p.find_loop(i_name)
    p = reorder_stmts(p, i_loop.body()[2].expand(0, 1))

    x = p.find("x_i32 = _").rhs()
    w = p.find("w_i32 = _").rhs()
    x_row = _expr(x.idx()[0])
    w_row = ", ".join(_expr(idx) for idx in w.idx()[:-1])
    x_base = _base_prefix(_expr(x.idx()[-1]), i_name)
    w_base = _base_prefix(_expr(w.idx()[-1]), i_name)

    p = divide_loop(p, i_name, 16, ["io", "ii"], perfect=True)

    read_stmt = p.find_loop("io").next()
    while isinstance(read_stmt, AllocCursor):
        read_stmt = read_stmt.next()
    p = bind_expr(p, read_stmt.rhs(), "dot_r")
    p = set_memory(p, acc_name, PIE_ACCX)

    p = simplify(
        stage_mem(
            p,
            "for t in _: _",
            f"{w.name()}[{w_row}, {w_base}0:{w_base}{width}]",
            "qw",
        )
    )
    p = divide_dim(p, "qw", 0, 16)
    p = set_memory(p, "qw", PIE_QR)
    p = simplify(divide_loop(p, "for i0 in _: _", 16, ["i0o", "i0i"], perfect=True))
    p = replace(p, "for i0i in _: _", pie_vld_16xi8)
    p = unroll_loop(simplify(p), "for i0o in _: _")

    p = stage_mem(
        p,
        "for ii in _: _",
        f"{x.name()}[{x_row}, {x_base}16 * io : {x_base}16 * io + 16]",
        "qx",
    )
    p = set_memory(p, "qx", PIE_QR)
    p = unroll_loop(simplify(p), "for io in _: _")
    p = unroll_buffer(p, "qw", 0)

    n_chunks = width // 16
    for k in range(n_chunks - 1):
        mac = _loops(p, "ii")[k]
        nxt_alloc = mac.next()
        assert isinstance(nxt_alloc, AllocCursor) and nxt_alloc.name().startswith("qx")
        p = reorder_stmts(p, mac.as_block().expand(0, 1))

    if pipe_t and unroll_t > 1:
        t_loop = p.find_loop("t")
        p = divide_loop(p, t_loop, unroll_t, ["to", "ti"], perfect=True)
        p = simplify(unroll_loop(p, p.forward(t_loop).body()[0]))

        # Hoist ONLY the (unroll_t - 1) cross-ti (alloc, load) pairs inside `for to`!
        for ti_idx in range(unroll_t - 1):
            mac_last = _loops(p, "ii")[(ti_idx + 1) * n_chunks - 1]
            ld_next = _loops(p, "i0")[(ti_idx + 1) * n_chunks]
            alloc_next = ld_next.prev()
            assert isinstance(alloc_next, AllocCursor) and alloc_next.name().startswith(
                "qx"
            )
            p = _hoist_before(p, alloc_next, mac_last)
            p = _hoist_after(p, ld_next, mac_last)

        # SMT-verified reuse of PIE_ACCX and PIE_QR BEFORE replace!
        acc_allocs = _all_allocs_starting(p, acc_name)
        for j in range(1, len(acc_allocs)):
            p = reuse_buffer(p, p.forward(acc_allocs[0]), p.forward(acc_allocs[j]))
        qx_allocs = _all_allocs_starting(p, "qx")
        for j in range(2, len(qx_allocs)):
            p = reuse_buffer(p, p.forward(qx_allocs[j % 2]), p.forward(qx_allocs[j]))

        for _ in range(unroll_t):
            p = replace(p, f"{acc_name} = 0 #0", pie_zero_accx)
        for r_stmt in _find(p, f"_ = {acc_name}"):
            p = replace(p, p.forward(r_stmt), pie_rur_accx)
        p = replace(p, "for i0 in _: _ #0", pie_vld_16xi8)
        for _ in range(unroll_t * n_chunks - 1):
            mac = _loops(p, "ii")[0]
            p = replace(p, mac.as_block().expand(0, 1), pie_vmulas_accx_ld_16xi8)
        p = replace(p, "for ii in _: _ #0", pie_vmulas_accx_16xi8)
        return simplify(p)

    # Non-pipelined path (e.g. unroll_t=1 for P=304 tiles): SMT-verified reuse inside `for t`
    qx_allocs = _all_allocs_starting(p, "qx")
    if single_qx:
        for j in range(1, len(qx_allocs)):
            p = reuse_buffer(p, p.forward(qx_allocs[0]), p.forward(qx_allocs[j]))
        ld_instr = pie_vmulas_accx_ld_rhs_16xi8
    else:
        for j in range(2, len(qx_allocs)):
            p = reuse_buffer(p, p.forward(qx_allocs[j % 2]), p.forward(qx_allocs[j]))
        ld_instr = pie_vmulas_accx_ld_16xi8

    p = replace(p, f"{acc_name} = 0", pie_zero_accx)
    p = replace(p, f"dot_r = {acc_name}", pie_rur_accx)
    p = replace(p, "for i0 in _: _ #0", pie_vld_16xi8)
    for _ in range(n_chunks - 1):
        mac = _loops(p, "ii")[0]
        p = replace(p, mac.as_block().expand(0, 1), ld_instr)
    p = replace(p, "for ii in _: _ #0", pie_vmulas_accx_16xi8)

    if unroll_t > 1:
        p = lift_alloc(p, _all_allocs_starting(p, acc_name)[0], n_lifts=1)
        for qx_a in _all_allocs_starting(p, "qx"):
            p = lift_alloc(p, p.forward(qx_a), n_lifts=1)
        if unroll_t == 8:
            p = simplify(unroll_loop(p, "for t in _: _"))
        else:
            t_loop = p.find_loop("t")
            p = divide_loop(p, t_loop, unroll_t, ["to", "ti"], perfect=True)
            p = simplify(unroll_loop(p, p.forward(t_loop).body()[0]))
    return simplify(p)


def _pie_dot_2tap(p, width: int, is_first: bool):
    """Schedule a 2-tap weight-stationary conv1d pair (`for t in (0,8): for k in (0,2)`).

    Holds both taps' weights in `q0..q5` (P=48) or `q0..q3` (P=32), pipelines `x_i8`
    through 2 ping-pong regs across all `2 * (width // 16)` chunks, and stages
    `acc[t]` into a single scalar FPU register across both taps!
    """
    if is_first:
        p = simplify(stage_mem(p, p.find_loop("t").body()[0:2], "acc[t]", "a_t"))
    else:
        p = simplify(stage_mem(p, p.find_loop("k"), "acc[t]", "a_t"))

    i_loop = p.find_loop("i")
    p = reorder_stmts(p, i_loop.body()[0].expand(0, 1))
    i_loop = p.find_loop("i")
    p = reorder_stmts(p, i_loop.body()[2].expand(0, 1))

    x = p.find("x_i32 = _").rhs()
    w = p.find("w_i32 = _").rhs()
    x_row = _expr(x.idx()[0])
    w_prefix = ", ".join(_expr(idx) for idx in w.idx()[:-2])
    k_base = _base_prefix(_expr(w.idx()[-2]), "k")
    x_base = _base_prefix(_expr(x.idx()[-1]), "i")
    w_base = _base_prefix(_expr(w.idx()[-1]), "i")

    p = divide_loop(p, "i", 16, ["io", "ii"], perfect=True)
    read_stmt = p.find_loop("io").next()
    while isinstance(read_stmt, AllocCursor):
        read_stmt = read_stmt.next()
    p = bind_expr(p, read_stmt.rhs(), "dot_r")
    p = set_memory(p, "dot_i32", PIE_ACCX)

    p = simplify(
        stage_mem(
            p,
            "for t in _: _",
            f"{w.name()}[{w_prefix}, {k_base}0:{k_base}2, {w_base}0:{w_base}{width}]",
            "qw",
        )
    )
    p = divide_dim(p, "qw", 1, 16)
    p = set_memory(p, "qw", PIE_QR)
    p = simplify(divide_loop(p, "for i1 in _: _", 16, ["i1o", "i1i"], perfect=True))
    p = replace(p, "for i1i in _: _", pie_vld_16xi8)
    p = unroll_loop(simplify(p), "for i1o in _: _")
    p = unroll_loop(simplify(p), "for i0 in _: _")

    p = stage_mem(
        p,
        "for ii in _: _",
        f"{x.name()}[{x_row}, {x_base}16 * io : {x_base}16 * io + 16]",
        "qx",
    )
    p = set_memory(p, "qx", PIE_QR)
    p = unroll_loop(simplify(p), "for io in _: _")

    n_chunks = width // 16
    for c_idx in range(n_chunks - 1):
        mac = _loops(p, "ii")[c_idx]
        nxt_alloc = mac.next()
        assert isinstance(nxt_alloc, AllocCursor) and nxt_alloc.name().startswith("qx")
        p = reorder_stmts(p, mac.as_block().expand(0, 1))

    p = simplify(unroll_loop(p, "for k in _: _"))

    p = unroll_buffer(p, "qw", 0)
    for qa in list(_all_allocs_starting(p, "qw")):
        p = unroll_buffer(p, p.forward(qa), 0)

    # Hoist cross-tap (alloc, load) of tap 1 chunk 0 around tap 0's last MAC
    mac_last = _loops(p, "ii")[n_chunks - 1]
    ld_next = _loops(p, "i0")[n_chunks]
    alloc_next = ld_next.prev()
    assert isinstance(alloc_next, AllocCursor) and alloc_next.name().startswith("qx")
    p = _hoist_before(p, alloc_next, mac_last)
    p = _hoist_after(p, ld_next, mac_last)

    # SMT-verified reuse BEFORE replace!
    acc_allocs = _all_allocs_starting(p, "dot_i32")
    for j in range(1, len(acc_allocs)):
        p = reuse_buffer(p, p.forward(acc_allocs[0]), p.forward(acc_allocs[j]))
    qx_allocs = _all_allocs_starting(p, "qx")
    for j in range(2, len(qx_allocs)):
        p = reuse_buffer(p, p.forward(qx_allocs[j % 2]), p.forward(qx_allocs[j]))

    for _ in range(2):
        p = replace(p, "dot_i32 = 0 #0", pie_zero_accx)
    for r_stmt in _find(p, "_ = dot_i32"):
        p = replace(p, p.forward(r_stmt), pie_rur_accx)
    p = replace(p, "for i0 in _: _ #0", pie_vld_16xi8)
    for _ in range(2 * n_chunks - 1):
        mac = _loops(p, "ii")[0]
        p = replace(p, mac.as_block().expand(0, 1), pie_vmulas_accx_ld_16xi8)
    p = replace(p, "for ii in _: _ #0", pie_vmulas_accx_16xi8)
    return simplify(p)


def _stage_out_scalar(p, first_stmt, count: int, name: str = "out_v"):
    lhs_expr = (
        _expr(first_stmt.lhs())
        if hasattr(first_stmt, "lhs")
        else f"{first_stmt.name()}[{', '.join(_expr(i) for i in first_stmt.idx())}]"
    )
    blk = first_stmt.as_block().expand(0, count - 1)
    return simplify(stage_mem(p, blk, lhs_expr, name))


def _schedule_fused_linear(sub, name: str):
    """Schedule `[linear]`, `[linear, add_bias]`, or `[y, gamma_b, linear, add_bias, copy, gamma_b=..., add]`."""
    has_bias = bool(_find(sub, "add_bias(_)"))
    has_res = bool(_find(sub, "add(_)"))

    sub = inline(sub, "linear(_)")
    if has_bias:
        sub = inline(sub, "add_bias(_)")
    if has_res:
        sub = inline(sub, "copy(_)")
        sub = inline(sub, "add(_)")
    sub = _inline_windows(sub)

    for a in list(_tensors(sub.body())):
        if has_res and a.name() == "y":
            continue
        sub = set_memory(sub, sub.forward(a), SRAM_STATIC_ALIGNED_16)

    sub = _schedule_quantize_call(sub, f"{name}_quant")

    if has_res:
        # Hoist `gamma_b = gamma[b]` above `for o` so copy and add loops are adjacent
        g_assign = sub.find("gamma_b = _")
        sub = _hoist_before(sub, g_assign, sub.find_loop("o"))

    o_loop = sub.find_loop("o")
    width = sub.find_loop("i").hi().value()

    if has_bias:
        sub = fuse(sub, o_loop, o_loop.next())
        o_loop = sub.find_loop("o")
    if has_res:
        sub = fuse(sub, o_loop, o_loop.next())
        o_loop = sub.find_loop("o")
        sub = fuse(sub, o_loop, o_loop.next())
        o_loop = sub.find_loop("o")

    assign_out = next(s for s in o_loop.body()[0].body() if "dot_f32 * " in _expr(s))
    ws_expr = _expr(assign_out.rhs().rhs())
    bias_expr = _expr(o_loop.body()[1].body()[0].rhs()) if has_bias else None

    if width <= 80:
        if has_bias:
            t_lin = o_loop.body()[0]
            sub = fuse(sub, t_lin, t_lin.next())
            o_loop = sub.find_loop("o")
            t_lin = o_loop.body()[0]
            sub = _stage_out_scalar(sub, t_lin.body()[-2], 2)
        o_loop = sub.find_loop("o")
        t_lin = o_loop.body()[0]
        sub, core = extract_subproc(sub, t_lin, f"{name}_dot", include_asserts=True)
        core = stage_mem(core, "for t in _: _", ws_expr, "ws_o")
        if bias_expr is not None:
            core = stage_mem(core, "for t in _: _", bias_expr, "b_o")
        core = _pie_dot(core, width, unroll_t=2, pipe_t=True)
        sub = call_eqv(sub, f"{name}_dot(_)", core)
        sub = inline(sub, f"{name}_dot(_)")
        sub = inline(sub, f"{name}_quant(_)")
        return simplify(sub)

    # Weight-stationary 3-tile schedule for P = 304: 112 + 112 + 80
    tile = 112
    sub = expand_dim(sub, "dot_i32", "8", "t")
    sub = lift_alloc(sub, "dot_i32", n_lifts=1)
    sub = set_memory(sub, "dot_i32", SRAM_STATIC_ALIGNED_16)
    sub = autofission(sub, sub.find("dot_i32[_] = 0").after(), n_lifts=1)
    sub = autofission(sub, sub.find_loop("i").after(), n_lifts=1)

    sub = divide_loop(sub, "i", tile, ["io_t", "ii_t"], tail="cut")
    sub = autofission(sub, sub.find_loop("io_t").after(), n_lifts=1)
    sub = reorder_loops(sub, "t io_t")
    sub = cut_loop(sub, sub.find_loop("io_t"), "1")
    sub = simplify(unroll_loop(sub, sub.find_loop("io_t")))
    sub = simplify(unroll_loop(sub, sub.find_loop("io_t")))

    init_loop = sub.find("dot_i32[_] = 0").parent()
    sub = fuse(sub, init_loop, init_loop.next())

    tail_t = [lp for lp in _loops(sub, "t") if "ii_t" in str(lp._impl._node)][-1]
    sub = fuse(sub, tail_t, tail_t.next())
    if has_bias:
        tail_t = [lp for lp in _loops(sub, "t") if "ii_t" in str(lp._impl._node)][-1]
        sub = fuse(sub, tail_t, tail_t.next())
    if has_res:
        tail_t = [lp for lp in _loops(sub, "t") if "ii_t" in str(lp._impl._node)][-1]
        sub = fuse(sub, tail_t, tail_t.next())
        tail_t = [lp for lp in _loops(sub, "t") if "ii_t" in str(lp._impl._node)][-1]
        sub = fuse(sub, tail_t, tail_t.next())
        # Sink `y : f32[76, 8]` all the way into `tail_t` and shrink to 1x1 scalar FPU reg!
        y_alloc = sub.find("y : _")
        sub = _sink_before(sub, y_alloc, sub.find_loop("o"))
        sub = sink_alloc(sub, sub.forward(y_alloc))
        sub = resize_dim(sub, sub.forward(y_alloc), 0, "1", "o")
        tail_t = [lp for lp in _loops(sub, "t") if "ii_t" in str(lp._impl._node)][-1]
        sub = _sink_before(sub, sub.forward(y_alloc), tail_t)
        sub = sink_alloc(sub, sub.forward(y_alloc))
        sub = resize_dim(sub, sub.forward(y_alloc), 1, "1", "t")
        sub = simplify(sub)
        sub = unroll_buffer(sub, sub.forward(y_alloc), 0)
        sub = unroll_buffer(sub, sub.find("y_0 : _"), 0)
        tail_t = [lp for lp in _loops(sub, "t") if "ii_t" in str(lp._impl._node)][-1]
        sub = _stage_out_scalar(sub, tail_t.body()[-2], 2, "h_v")
    elif has_bias:
        tail_t = [lp for lp in _loops(sub, "t") if "ii_t" in str(lp._impl._node)][-1]
        sub = _stage_out_scalar(sub, tail_t.body()[-2], 2)
    sub = simplify(sub)

    tile_specs = [(0, 112, False, True), (1, 112, True, True), (2, 80, True, False)]
    for idx, twidth, accum, single_qx in tile_specs:
        t_cur = next(lp for lp in _loops(sub, "t") if "ii_t" in str(lp._impl._node))
        sub, tile_sub = extract_subproc(
            sub, t_cur, f"{name}_t{idx}", include_asserts=True
        )
        if not accum:
            t_body = tile_sub.find_loop("t").body()
            tile_sub = stage_mem(tile_sub, t_body[0:2], "dot_i32[t]", "part_acc")
        else:
            tile_sub = stage_mem(
                tile_sub, "for ii_t in _: _", "dot_i32[t]", "part_acc", accum=True
            )
        if idx == 2:
            tile_sub = stage_mem(tile_sub, "for t in _: _", ws_expr, "ws_o")
            if bias_expr is not None:
                tile_sub = stage_mem(tile_sub, "for t in _: _", bias_expr, "b_o")
        tile_sub = _pie_dot(
            tile_sub,
            twidth,
            i_name="ii_t",
            acc_name="part_acc",
            unroll_t=1,
            single_qx=single_qx,
        )
        sub = call_eqv(sub, f"{tile_sub.name()}(_)", tile_sub)
        sub = inline(sub, f"{tile_sub.name()}(_)")

    sub = inline(sub, f"{name}_quant(_)")
    return simplify(sub)


def _schedule_fused_conv1d(sub, name: str):
    """Schedule `[conv1d, add_bias, (relu)]` with 2-tap weight-stationary PIE + fused last-tap epilogue."""
    has_bias = bool(_find(sub, "add_bias(_)"))
    has_relu = bool(_find(sub, "relu(_)"))

    sub = inline(sub, "conv1d(_)")
    if has_bias:
        sub = inline(sub, "add_bias(_)")
    if has_relu:
        sub = inline(sub, "relu(_)")
    sub = _inline_windows(sub)

    for a in list(_tensors(sub.body())):
        sub = set_memory(sub, sub.forward(a), SRAM_STATIC_ALIGNED_16)

    sub = _schedule_quantize_call(sub, f"{name}_quant")

    o_loop = sub.find_loop("o")
    width = sub.find_loop("i").hi().value()
    k_len = sub.find_loop("k").hi().value()

    if has_bias:
        sub = fuse(sub, o_loop, o_loop.next())
        o_loop = sub.find_loop("o")
    if has_relu:
        sub = fuse(sub, o_loop, o_loop.next())
        o_loop = sub.find_loop("o")

    ws_expr = _expr(o_loop.body()[0].body()[-1].rhs().rhs())
    bias_expr = _expr(o_loop.body()[1].body()[0].rhs()) if has_bias else None

    sub = expand_dim(sub, "acc", "8", "t")
    sub = lift_alloc(sub, "acc", n_lifts=1)
    sub = set_memory(sub, "acc", SRAM_STATIC_ALIGNED_16)
    sub = autofission(sub, sub.find("acc[_] = 0.0").after(), n_lifts=1)
    sub = autofission(sub, sub.find_loop("k").after(), n_lifts=1)
    sub = reorder_loops(sub, "t k")

    # Split K (3 or 5) into pairs of 2 taps + final single tap (fused with epilogue!)
    assert k_len in (3, 5)
    n_pairs = (k_len - 1) // 2
    for p_idx in range(n_pairs):
        k_cur = _loops(sub, "k")[-1]
        sub = simplify(cut_loop(sub, k_cur, str(2 * (p_idx + 1))))
    # Unroll the final size-1 `k` loop so tap K-1 is a plain `for t` loop
    sub = simplify(unroll_loop(sub, _loops(sub, "k")[-1]))

    # Shift each 2-tap loop to seq(0, 2) and reorder `for k: for t` -> `for t: for k`
    for k_lp in list(_loops(sub, "k")):
        k_cur = sub.forward(k_lp)
        if not (isinstance(k_cur.lo(), LiteralCursor) and k_cur.lo().value() == 0):
            sub = simplify(shift_loop(sub, k_cur, 0))
            k_cur = sub.forward(k_lp)
        sub = reorder_loops(sub, k_cur)

    # Fuse `acc[t] = 0.0` into the first 2-tap loop
    init_loop = sub.find("acc[_] = 0.0").parent()
    sub = simplify(fuse(sub, init_loop, init_loop.next()))

    # Schedule each 2-tap pair (holding 2 taps of weights in Q regs + staging acc[t] in scalar!)
    for p_idx in range(n_pairs):
        t_pair = _loop_of(_loops(sub, "k")[0])
        sub, pair_sub = extract_subproc(
            sub, t_pair, f"{name}_pair{p_idx}", include_asserts=True
        )
        pair_sub = _pie_dot_2tap(pair_sub, width, is_first=(p_idx == 0))
        sub = call_eqv(sub, f"{pair_sub.name()}(_)", pair_sub)
        sub = inline(sub, f"{pair_sub.name()}(_)")

    # Fuse final tap (k = K - 1) with epilogue (* ws_o + b_o + optional relu)!
    last_t = _loop_of(sub.find_loop("i"))
    n_ep = 1
    sub = fuse(sub, last_t, last_t.next())
    if has_bias:
        last_t = _loop_of(sub.find_loop("i"))
        sub = fuse(sub, last_t, last_t.next())
        n_ep += 1
    if has_relu:
        last_t = _loop_of(sub.find_loop("i"))
        sub = fuse(sub, last_t, last_t.next())
        n_ep += 1
    if n_ep > 1:
        last_t = _loop_of(sub.find_loop("i"))
        sub = _stage_out_scalar(sub, last_t.body()[-n_ep], n_ep)
    last_t = _loop_of(sub.find_loop("i"))
    sub, last_sub = extract_subproc(sub, last_t, f"{name}_last", include_asserts=True)
    last_sub = stage_mem(last_sub, "for t in _: _", ws_expr, "ws_o")
    if bias_expr is not None:
        last_sub = stage_mem(last_sub, "for t in _: _", bias_expr, "b_o")
    last_sub = _pie_dot(last_sub, width, unroll_t=2, pipe_t=True)
    sub = call_eqv(sub, f"{last_sub.name()}(_)", last_sub)
    sub = inline(sub, f"{last_sub.name()}(_)")

    sub = inline(sub, f"{name}_quant(_)")
    return simplify(sub)


def _schedule_fused_dwconv(sub, name: str):
    """Schedule `[depthwise_conv1d, add]` (non-window, K=7 unrolled, fused residual add)."""
    sub = inline(sub, "depthwise_conv1d(_)")
    sub = inline(sub, "add(_)")
    sub = _inline_windows(sub)

    for a in list(_tensors(sub.body())):
        sub = set_memory(sub, sub.forward(a), SRAM_STATIC_ALIGNED_16)

    sub = _schedule_quantize_call(sub, f"{name}_quant")

    c_loop = sub.find_loop("c")
    sub = fuse(sub, c_loop, c_loop.next())
    c_loop = sub.find_loop("c")
    sub = fuse(sub, c_loop.body()[0], c_loop.body()[1])
    c_loop = sub.find_loop("c")
    t_loop = c_loop.body()[0]
    sub = _stage_out_scalar(sub, t_loop.body()[-2], 2)

    w_read = sub.find("w_i32 = _").rhs()
    w_prefix = ", ".join(_expr(idx) for idx in w_read.idx()[:-1])
    ws_read = sub.find("acc * _").rhs()
    sub = simplify(
        stage_mem(sub, "for t in _: _", f"{w_read.name()}[{w_prefix}, 0:7]", "w_c")
    )
    sub = simplify(stage_mem(sub, "for t in _: _", _expr(ws_read), "ws_c"))
    sub = simplify(unroll_loop(sub, sub.find_loop("i0")))
    sub = simplify(unroll_loop(sub, sub.find_loop("k")))
    sub = unroll_buffer(sub, "w_c", 0)
    sub = inline(sub, f"{name}_quant(_)")
    return simplify(sub)


def _schedule_layer_norm_subproc(sub):
    """5-loop fissioned, spill-free, constant-stride layer_norm (T=8)."""
    sub = _inline_windows(inline(sub, "layer_norm(_)"))

    for name in ("mean", "var", "rstd"):
        alloc = sub.find(f"{name} : _")
        sub = expand_dim(sub, alloc, "8", "t")
        sub = lift_alloc(sub, sub.forward(alloc), n_lifts=1)
        sub = set_memory(sub, sub.forward(alloc), SRAM_STATIC_ALIGNED_16)

    # Fission into 5 loops: [mean c-sum], [mean div], [var c-sum], [var div + rstd], [norm c-loop]
    t0 = _loops(sub, "t")[0]
    sub = fission(sub, t0.body()[1].after())
    t1 = _loops(sub, "t")[1]
    sub = fission(sub, t1.body()[0].after())
    t2 = _loops(sub, "t")[2]
    sub = fission(sub, t2.body()[1].after())
    t3 = _loops(sub, "t")[3]
    sub = fission(sub, t3.body()[1].after())
    sub = simplify(sub)

    # Tile Loop 0 (mean sum): 8-wide single pass over x (mean_r_0..7 in f1..f8, zero spills!)
    sub = simplify(
        divide_loop(sub, _loops(sub, "t")[0], 8, ["to0", "ti0"], perfect=True)
    )
    sub = fission(sub, _loops(sub, "ti0")[0].body()[0].after())
    sub = reorder_loops(sub, _loops(sub, "ti0")[1])
    for lp in list(_loops(sub, "ti0")):
        sub = unroll_loop(sub, sub.forward(lp))
    sub = _stage_reg_slice(
        sub, sub.find_loop("to0").body()[0:9], "mean[8 * to0 : 8 * to0 + 8]", "mean_r"
    )
    sub = simplify(unroll_loop(sub, sub.find_loop("to0")))

    # Tile Loop 2 (var sum): zero spills!
    sub = simplify(
        divide_loop(sub, _loops(sub, "t")[1], LN_BLOCK, ["to2", "ti2"], perfect=True)
    )
    sub = fission(sub, _loops(sub, "ti2")[0].body()[0].after())
    sub = reorder_loops(sub, _loops(sub, "ti2")[1])
    for lp in list(_loops(sub, "ti2")):
        sub = unroll_loop(sub, sub.forward(lp))
    sub = _stage_reg_slice(
        sub, sub.find_loop("to2").body()[0:5], "var[4 * to2 : 4 * to2 + 4]", "var_r"
    )
    var_c = next(
        s
        for s in sub.find_loop("to2").body()
        if isinstance(s, ForCursor) and s.name() == "c"
    )
    sub = _stage_reg_slice(sub, var_c, "mean[4 * to2 : 4 * to2 + 4]", "mean_v")

    # Tile Loop 4 (normalize): zero spills!
    sub = simplify(
        divide_loop(sub, _loops(sub, "t")[-1], LN_BLOCK, ["to4", "ti4"], perfect=True)
    )
    sub = reorder_loops(sub, _loops(sub, "ti4")[0])
    sub = unroll_loop(sub, _loops(sub, "ti4")[0])
    norm_c = next(
        s
        for s in sub.find_loop("to4").body()
        if isinstance(s, ForCursor) and s.name() == "c"
    )
    sub = _stage_reg_slice(sub, norm_c, "mean[4 * to4 : 4 * to4 + 4]", "mean_n")
    norm_c = next(
        s
        for s in sub.find_loop("to4").body()
        if isinstance(s, ForCursor) and s.name() == "c"
    )
    sub = _stage_reg_slice(sub, norm_c, "rstd[4 * to4 : 4 * to4 + 4]", "rstd_n")
    return simplify(delete_pass(sub))


def _schedule_fused_residual(sub):
    sub = inline(sub, "copy(_)")
    sub = inline(sub, "add(_)")
    sub = _inline_windows(sub)
    c0 = _loops(sub, "c")[0]
    if not isinstance(c0.next(), ForCursor):
        sub = reorder_stmts(sub, c0.as_block().expand(0, 1))
    c0 = _loops(sub, "c")[0]
    sub = fuse(sub, c0, c0.next())
    c0 = sub.find_loop("c")
    sub = fuse(sub, c0.body()[0], c0.body()[1])
    t_loop = sub.find_loop("t")
    sub = _stage_out_scalar(sub, t_loop.body()[0], 2)
    t_loop = sub.find_loop("t")
    sub = divide_loop(sub, t_loop, UNROLL, ["io", "ii"], perfect=True)
    sub = simplify(unroll_loop(sub, sub.forward(t_loop).body()[0]))
    return simplify(sub)


def _vectorize_copy_loop(sub, t_loop, tag: str):
    """Replace a 16-byte-aligned 4- or 8-float copy loop with PIE 128-bit vld/vst."""
    n = t_loop.hi().value()
    stmt = t_loop.body()[0]
    src = stmt.rhs()
    src_row = ", ".join(_expr(idx) for idx in src.idx()[:-1])
    src_base = _base_prefix(_expr(src.idx()[-1]), t_loop.name())

    if n == 4:
        sub = simplify(
            stage_mem(
                sub, t_loop, f"{src.name()}[{src_row}, {src_base}0:{src_base}4]", tag
            )
        )
        sub = set_memory(sub, tag, PIE_QR)
        sub = replace(sub, "for i0 in _: _ #0", pie_vld_4xf32)
        sub = replace(sub, sub.forward(t_loop), pie_vst_4xf32)
        return simplify(sub)

    assert n == 8
    sub = divide_loop(sub, t_loop, 4, ["vo", "vi"], perfect=True)
    vi = sub.forward(t_loop).body()[0]
    sub = simplify(
        stage_mem(
            sub,
            vi,
            f"{src.name()}[{src_row}, {src_base}4 * vo : {src_base}4 * vo + 4]",
            tag,
        )
    )
    sub = set_memory(sub, tag, PIE_QR)
    sub = replace(sub, "for i0 in _: _ #0", pie_vld_4xf32)
    sub = replace(sub, sub.forward(vi), pie_vst_4xf32)
    sub = lift_alloc(sub, tag, n_lifts=1)
    sub = simplify(unroll_loop(sub, "for vo in _: _"))
    return simplify(sub)


def _schedule_cat_copy(sub):
    """Schedule `[cat, copy, (copy)]` with constant strides; use PIE 128-bit copy when 16B-aligned."""
    sub = inline(sub, "cat(_)")
    while _find(sub, "copy(_)"):
        sub = inline(sub, "copy(_) #0")
    sub = _inline_windows(sub)
    while len(_loops(sub, "c")) > 1:
        c0 = _loops(sub, "c")[0]
        sub = fuse(sub, c0, c0.next())

    t_loops = _loops(sub, "t")
    if all(
        isinstance(lp.hi(), LiteralCursor) and lp.hi().value() in (4, 8)
        for lp in t_loops
    ):
        for idx in range(len(t_loops)):
            lp = _loops(sub, "t")[0]
            sub = _vectorize_copy_loop(sub, lp, f"qv{idx}")
    return simplify(sub)


# Note: m.gelu is kept as a single shared proc so model.c has only 1 _erff call site,
# allowing GCC -Os to inline _erff (eliminating 200k+ call8 _erff window rotations).


def _schedule_copy_16b(sub):
    sub = _inline_windows(inline(sub, "copy(_)"))
    t_lp = sub.find_loop("t")
    if isinstance(t_lp.hi(), LiteralCursor) and t_lp.hi().value() in (4, 8):
        sub = _vectorize_copy_loop(sub, t_lp, "qv0")
    return simplify(sub)


def _extract_and_schedule(p, first_cursor, count: int, name: str, sched_fn):
    blk = first_cursor.as_block().expand(0, count - 1)
    p, sub = extract_subproc(p, blk, name, include_asserts=True)
    sub = sched_fn(sub)
    p = call_eqv(p, f"{name}(_)", sub)
    return simplify(p)


def _schedule_model(p, prefix: str):
    # 1. Fuse [conv1d, add_bias, (relu)]
    for idx in range(len(_find(p, "conv1d(_)"))):
        c = _find(p, "conv1d(_)")[0]
        cnt = 1
        cur = c
        for nxt_name in ("add_bias", "relu"):
            nx = cur.next()
            if isinstance(nx, CallCursor) and nx.subproc().name() == nxt_name:
                cnt += 1
                cur = nx
            else:
                break
        sname = f"{prefix}_conv{idx}"
        p = _extract_and_schedule(
            p, c, cnt, sname, lambda s, n=sname: _schedule_fused_conv1d(s, n)
        )

    # 2. Fuse [depthwise_conv1d, add]
    for idx in range(len(_find(p, "depthwise_conv1d(_)"))):
        c = _find(p, "depthwise_conv1d(_)")[0]
        sname = f"{prefix}_dw{idx}"
        p = _extract_and_schedule(
            p, c, 2, sname, lambda s, n=sname: _schedule_fused_dwconv(s, n)
        )

    # 3. Fuse [linear, (add_bias), (copy + gamma_b + add residual for dec pw2!)]
    for idx in range(len(_find(p, "linear(_)"))):
        c = _find(p, "linear(_)")[0]
        start = c
        cnt = 1
        nx1 = c.next()
        if isinstance(nx1, CallCursor) and nx1.subproc().name() == "add_bias":
            cnt += 1
            nx2 = nx1.next()
            if isinstance(nx2, CallCursor) and nx2.subproc().name() == "copy":
                nx3 = nx2.next()
                if not isinstance(nx3, InvalidCursor):
                    nx4 = nx3.next()
                    if isinstance(nx4, CallCursor) and nx4.subproc().name() == "add":
                        # Move local `y` and `gamma_b` allocs right before `linear` so
                        # `y[76, 8]` can be sunk and eliminated completely!
                        y_alloc = p.find("y : _")
                        gb_alloc = p.find("gamma_b : _")
                        p = _sink_before(p, y_alloc, c)
                        p = _sink_before(p, p.forward(gb_alloc), p.forward(c))
                        start = p.forward(y_alloc)
                        cnt = 7  # y_alloc, gamma_b_alloc, linear, add_bias, copy, gamma_b=..., add
        sname = f"{prefix}_lin{idx}"
        p = _extract_and_schedule(
            p, start, cnt, sname, lambda s, n=sname: _schedule_fused_linear(s, n)
        )

    # 4. Keep m.gelu as a single call site in model.c so GCC -Os inlines _erff!

    # 5. Schedule non-window spill-free layer_norm
    for idx in range(len(_find(p, "layer_norm(_)"))):
        c = _find(p, "layer_norm(_)")[0]
        p = _extract_and_schedule(
            p, c, 1, f"{prefix}_ln{idx}", _schedule_layer_norm_subproc
        )

    # 6. Fuse [copy, (gamma_b = gamma[b]), add] residual
    for idx in range(len(_find(p, "add(_)"))):
        add_c = _find(p, "add(_)")[0]
        prev1 = add_c.prev()
        if isinstance(prev1, CallCursor) and prev1.subproc().name() == "copy":
            start, cnt = prev1, 2
        else:
            prev2 = prev1.prev()
            assert isinstance(prev2, CallCursor) and prev2.subproc().name() == "copy"
            start, cnt = prev2, 3
        p = _extract_and_schedule(
            p, start, cnt, f"{prefix}_res{idx}", _schedule_fused_residual
        )

    # 7. Fuse [cat, copy, (copy)] cache shifts (128-bit PIE copy when 16B-aligned)
    for idx in range(len(_find(p, "cat(_)"))):
        c = _find(p, "cat(_)")[0]
        cnt = 1
        cur = c
        while True:
            nx = cur.next()
            if isinstance(nx, CallCursor) and nx.subproc().name() == "copy":
                cnt += 1
                cur = nx
            else:
                break
        p = _extract_and_schedule(p, c, cnt, f"{prefix}_cat{idx}", _schedule_cat_copy)

    # 8. Vectorize 16B-aligned top-level `copy` calls (dur/tok/frm); inline remaining `copy`/`mask`
    if prefix != "dec":
        for idx in range(len(_find(p, "copy(_)"))):
            c = _find(p, "copy(_)")[0]
            p = _extract_and_schedule(p, c, 1, f"{prefix}_cp{idx}", _schedule_copy_16b)
    for op_name in ("copy", "mask"):
        while _find(p, f"{op_name}(_)"):
            p = inline(p, f"{op_name}(_) #0")
    p = _inline_windows(p)

    # 9. Place ALL tensor buffers in SRAM_STATIC_ALIGNED_16
    for a in list(_tensors(p.body())):
        p = set_memory(p, p.forward(a), SRAM_STATIC_ALIGNED_16)
    return simplify(p)


sanotts_duration = _schedule_model(m.sanotts_duration, "dur")
sanotts_acoustic_tokens = _schedule_model(m.sanotts_acoustic_tokens, "tok")
sanotts_acoustic_frames = _schedule_model(m.sanotts_acoustic_frames, "frm")
sanotts_decoder = _schedule_model(m.sanotts_decoder, "dec")

__all__ = [
    "sanotts_acoustic_frames",
    "sanotts_acoustic_tokens",
    "sanotts_decoder",
    "sanotts_duration",
]
