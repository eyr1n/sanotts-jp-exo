# ruff: noqa: F821, F841, PLE0643

from __future__ import annotations

from typing import ClassVar

from exo import DRAM, config, instr
from exo.core.memory import MemGenError, StaticMemory
from exo.libs.externs import select


def _is_const_size(sz, c):
    return sz.isdecimal() and int(sz) == c


def _is_some_const_size(sz):
    return sz.isdecimal() and int(sz) > 0


class SRAM_STATIC_ALIGNED_16(DRAM):
    @classmethod
    def global_(cls):
        return ""

    @classmethod
    def alloc(cls, new_name, prim_type, shape, srcinfo):
        if len(shape) == 0:
            return f"{prim_type} {new_name};"
        for extent in shape:
            if not _is_some_const_size(extent):
                raise MemGenError(
                    f"{srcinfo}: SRAM_STATIC_ALIGNED_16 requires constant shapes, got {extent}"
                )
        return (
            f"static {prim_type} __attribute__((aligned(16))) "
            f"{new_name}[{' * '.join(shape)}];"
        )

    @classmethod
    def free(cls, new_name, prim_type, shape, srcinfo):
        return ""


class PSRAM_STATIC_ALIGNED_16(DRAM):
    @classmethod
    def global_(cls):
        return '#include "esp_attr.h"'

    @classmethod
    def alloc(cls, new_name, prim_type, shape, srcinfo):
        if len(shape) == 0:
            return f"{prim_type} {new_name};"
        for extent in shape:
            if not _is_some_const_size(extent):
                raise MemGenError(
                    f"{srcinfo}: PSRAM_STATIC_ALIGNED_16 requires constant shapes, got {extent}"
                )
        return (
            f"static EXT_RAM_BSS_ATTR {prim_type} __attribute__((aligned(16))) "
            f"{new_name}[{' * '.join(shape)}];"
        )

    @classmethod
    def free(cls, new_name, prim_type, shape, srcinfo):
        return ""


class PIE_QR(StaticMemory):
    NUM_REGS = 8
    is_chunk_allocated = [False] * NUM_REGS
    reg_dict: ClassVar[dict[str, int]] = {}

    @classmethod
    def reset_allocations(cls):
        cls.init_state(cls.NUM_REGS)
        cls.reg_dict = {}

    @classmethod
    def can_read(cls):
        return False

    @classmethod
    def alloc(cls, new_name, prim_type, shape, srcinfo):
        if not shape:
            raise MemGenError(f"{srcinfo}: PIE_QR vectors are not scalar values")

        ctype_size = {
            "int8_t": 1,
            "uint8_t": 1,
            "uint16_t": 2,
            "int32_t": 4,
            "int_fast32_t": 4,
            "float": 4,
        }
        if prim_type not in ctype_size:
            raise MemGenError(
                f"{srcinfo}: PIE_QR vectors must be i8/ui8/ui16/i32/f32, got {prim_type}"
            )

        reg_width = 16 // ctype_size[prim_type]
        if len(shape) != 1 or not _is_const_size(shape[0], reg_width):
            raise MemGenError(
                f"{srcinfo}: PIE_QR vectors of type {prim_type} must be {reg_width}-wide, got {shape}"
            )

        reg_num = cls.find_free_chunk()
        cls.mark(reg_num)
        cls.reg_dict[new_name] = reg_num
        return ""

    @classmethod
    def free(cls, new_name, prim_type, shape, srcinfo):
        reg_num = cls.reg_dict.pop(new_name)
        cls.unmark(reg_num)
        return ""

    @classmethod
    def window(cls, basetyp, baseptr, indices, strides, srcinfo):
        assert strides[-1] == "1"
        return f"q{cls.reg_dict[baseptr]}"


class PIE_ACCX(StaticMemory):
    NUM_REGS = 1
    is_chunk_allocated = [False] * NUM_REGS
    reg_dict: ClassVar[dict[str, int]] = {}

    @classmethod
    def reset_allocations(cls):
        cls.init_state(cls.NUM_REGS)
        cls.reg_dict = {}

    @classmethod
    def can_read(cls):
        return False

    @classmethod
    def alloc(cls, new_name, prim_type, shape, srcinfo):
        if prim_type != "int32_t":
            raise MemGenError(f"{srcinfo}: PIE_ACCX must be i32, got {prim_type}")
        if tuple(shape) not in ((), ("1",)):
            raise MemGenError(
                f"{srcinfo}: PIE_ACCX must be scalar or length-1, got {shape}"
            )
        reg_num = cls.find_free_chunk()
        cls.mark(reg_num)
        cls.reg_dict[new_name] = reg_num
        return ""

    @classmethod
    def free(cls, new_name, prim_type, shape, srcinfo):
        reg_num = cls.reg_dict.pop(new_name)
        cls.unmark(reg_num)
        return ""


@config(readwrite=False)
class ConfigPie:
    sar_byte: index


@instr('__asm__ volatile("wur.sar_byte %0" :: "r"((int32_t){sar_byte}));')
def pie_config_sar_byte(sar_byte: index):
    assert sar_byte >= 0
    assert sar_byte < 16

    ConfigPie.sar_byte = sar_byte


@instr('__asm__ volatile("ee.zero.q {dst_data}");')
def pie_zero_16xi8(dst: [i8][16] @ PIE_QR):
    assert stride(dst, 0) == 1

    for i in seq(0, 16):
        dst[i] = 0


@instr('__asm__ volatile("mv.qr {dst_data}, {src_data}");')
def pie_mv_16xi8(dst: [i8][16] @ PIE_QR, src: [i8][16] @ PIE_QR):
    assert stride(dst, 0) == 1
    assert stride(src, 0) == 1

    for i in seq(0, 16):
        dst[i] = src[i]


@instr(
    """{{
    const int8_t *src_ptr = &{src_data};
    __asm__ volatile("ee.vld.128.ip {dst_data}, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}}"""
)
def pie_vld_16xi8(dst: [i8][16] @ PIE_QR, src: [i8][16] @ DRAM):
    assert stride(dst, 0) == 1
    assert stride(src, 0) == 1

    for i in seq(0, 16):
        dst[i] = src[i]


@instr(
    """{{
    const int8_t *src_ptr = &{src_data};
    __asm__ volatile("ee.vld.l.64.ip {dst_data}, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[8])src_ptr));
}}"""
)
def pie_vld_l_8xi8(dst: [i8][16] @ PIE_QR, src: [i8][8] @ DRAM):
    assert stride(dst, 0) == 1
    assert stride(src, 0) == 1

    for i in seq(0, 8):
        dst[i] = src[i]


@instr(
    """{{
    const int8_t *src_ptr = &{src_data};
    __asm__ volatile("ee.vld.h.64.ip {dst_data}, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[8])src_ptr));
}}"""
)
def pie_vld_h_8xi8(dst: [i8][16] @ PIE_QR, src: [i8][8] @ DRAM):
    assert stride(dst, 0) == 1
    assert stride(src, 0) == 1

    for i in seq(0, 8):
        dst[8 + i] = src[i]


@instr(
    """{{
    const int8_t *src_ptr = &{src_data};
    __asm__ volatile("ee.vldbc.8.ip {dst_data}, %0, 0" :: "r"(src_ptr), "m"(*src_ptr));
}}"""
)
def pie_broadcast_16xi8(dst: [i8][16] @ PIE_QR, src: [i8][1] @ DRAM):
    assert stride(dst, 0) == 1

    for i in seq(0, 16):
        dst[i] = src[0]


@instr(
    """{{
    int8_t *dst_ptr = &{dst_data};
    __asm__ volatile("ee.vst.128.ip {src_data}, %1, 0" : "=m"(*(int8_t (*)[16])dst_ptr) : "r"(dst_ptr));
}}"""
)
def pie_vst_16xi8(dst: [i8][16] @ DRAM, src: [i8][16] @ PIE_QR):
    assert stride(dst, 0) == 1
    assert stride(src, 0) == 1

    for i in seq(0, 16):
        dst[i] = src[i]


@instr(
    """{{
    int8_t *dst_ptr = &{dst_data};
    __asm__ volatile("ee.vst.l.64.ip {src_data}, %1, 0" : "=m"(*(int8_t (*)[8])dst_ptr) : "r"(dst_ptr));
}}"""
)
def pie_vst_l_8xi8(dst: [i8][8] @ DRAM, src: [i8][16] @ PIE_QR):
    assert stride(dst, 0) == 1
    assert stride(src, 0) == 1

    for i in seq(0, 8):
        dst[i] = src[i]


@instr(
    """{{
    int8_t *dst_ptr = &{dst_data};
    __asm__ volatile("ee.vst.h.64.ip {src_data}, %1, 0" : "=m"(*(int8_t (*)[8])dst_ptr) : "r"(dst_ptr));
}}"""
)
def pie_vst_h_8xi8(dst: [i8][8] @ DRAM, src: [i8][16] @ PIE_QR):
    assert stride(dst, 0) == 1
    assert stride(src, 0) == 1

    for i in seq(0, 8):
        dst[i] = src[8 + i]


@instr('__asm__ volatile("ee.src.q {dst_data}, {src0_data}, {src1_data}");')
def pie_src_16xi8(
    dst: [i8][16] @ PIE_QR,
    src0: [i8][16] @ PIE_QR,
    src1: [i8][16] @ PIE_QR,
    sar_byte: index,
):
    assert stride(dst, 0) == 1
    assert stride(src0, 0) == 1
    assert stride(src1, 0) == 1
    assert sar_byte >= 0
    assert sar_byte < 16
    assert ConfigPie.sar_byte == sar_byte

    for i in seq(0, 16):
        if i + sar_byte < 16:
            dst[i] = src0[i + sar_byte]
        else:
            dst[i] = src1[i + sar_byte - 16]


@instr('__asm__ volatile("ee.src.q.qup {dst_data}, {src0_data}, {src1_data}");')
def pie_src_qup_16xi8(
    dst: [i8][16] @ PIE_QR,
    src0: [i8][16] @ PIE_QR,
    src1: [i8][16] @ PIE_QR,
    sar_byte: index,
):
    assert stride(dst, 0) == 1
    assert stride(src0, 0) == 1
    assert stride(src1, 0) == 1
    assert sar_byte >= 0
    assert sar_byte < 16
    assert ConfigPie.sar_byte == sar_byte

    for i in seq(0, 16):
        if i + sar_byte < 16:
            dst[i] = src0[i + sar_byte]
        else:
            dst[i] = src1[i + sar_byte - 16]
    for i in seq(0, 16):
        src0[i] = src1[i]


@instr('__asm__ volatile("ee.vadds.s8 {dst_data}, {lhs_data}, {rhs_data}");')
def pie_vadds_16xi8(
    dst: [i8][16] @ PIE_QR, lhs: [i8][16] @ PIE_QR, rhs: [i8][16] @ PIE_QR
):
    assert stride(dst, 0) == 1
    assert stride(lhs, 0) == 1
    assert stride(rhs, 0) == 1

    for i in seq(0, 16):
        a: i32
        b: i32
        a = lhs[i]
        b = rhs[i]
        a = a + b
        a = select(a, -128.0, -128.0, a)
        a = select(127.0, a, 127.0, a)
        dst[i] = a


@instr('__asm__ volatile("ee.vsubs.s8 {dst_data}, {lhs_data}, {rhs_data}");')
def pie_vsubs_16xi8(
    dst: [i8][16] @ PIE_QR, lhs: [i8][16] @ PIE_QR, rhs: [i8][16] @ PIE_QR
):
    assert stride(dst, 0) == 1
    assert stride(lhs, 0) == 1
    assert stride(rhs, 0) == 1

    for i in seq(0, 16):
        a: i32
        b: i32
        a = lhs[i]
        b = rhs[i]
        a = a - b
        a = select(a, -128.0, -128.0, a)
        a = select(127.0, a, 127.0, a)
        dst[i] = a


@instr('__asm__ volatile("ee.vmax.s8 {dst_data}, {lhs_data}, {rhs_data}");')
def pie_vmax_16xi8(
    dst: [i8][16] @ PIE_QR, lhs: [i8][16] @ PIE_QR, rhs: [i8][16] @ PIE_QR
):
    assert stride(dst, 0) == 1
    assert stride(lhs, 0) == 1
    assert stride(rhs, 0) == 1

    for i in seq(0, 16):
        dst[i] = select(lhs[i], rhs[i], rhs[i], lhs[i])


@instr('__asm__ volatile("ee.vmin.s8 {dst_data}, {lhs_data}, {rhs_data}");')
def pie_vmin_16xi8(
    dst: [i8][16] @ PIE_QR, lhs: [i8][16] @ PIE_QR, rhs: [i8][16] @ PIE_QR
):
    assert stride(dst, 0) == 1
    assert stride(lhs, 0) == 1
    assert stride(rhs, 0) == 1

    for i in seq(0, 16):
        dst[i] = select(rhs[i], lhs[i], rhs[i], lhs[i])


@instr('__asm__ volatile("ee.vrelu.s8 {dst_data}, %0, %0" :: "r"(0));')
def pie_vrelu_16xi8(dst: [i8][16] @ PIE_QR):
    assert stride(dst, 0) == 1

    for i in seq(0, 16):
        dst[i] = select(0.0, dst[i], dst[i], 0.0)


@instr('__asm__ volatile("ee.zero.accx");')
def pie_zero_accx(acc: i32 @ PIE_ACCX):
    acc = 0


@instr('__asm__ volatile("ee.vmulas.s8.accx {lhs_data}, {rhs_data}");')
def pie_vmulas_accx_16xi8(
    acc: i32 @ PIE_ACCX, lhs: [i8][16] @ PIE_QR, rhs: [i8][16] @ PIE_QR
):
    assert stride(lhs, 0) == 1
    assert stride(rhs, 0) == 1

    for i in seq(0, 16):
        a: i32
        b: i32
        a = lhs[i]
        b = rhs[i]
        acc += a * b


@instr(
    """{{
    const int8_t *src_ptr = &{src_data};
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip {dst_data}, %0, 0, {lhs_data}, {rhs_data}" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}}"""
)
def pie_vmulas_accx_ld_16xi8(
    acc: i32 @ PIE_ACCX,
    lhs: [i8][16] @ PIE_QR,
    rhs: [i8][16] @ PIE_QR,
    dst: [i8][16] @ PIE_QR,
    src: [i8][16] @ DRAM,
):
    assert stride(lhs, 0) == 1
    assert stride(rhs, 0) == 1
    assert stride(dst, 0) == 1
    assert stride(src, 0) == 1

    for i in seq(0, 16):
        a: i32
        b: i32
        a = lhs[i]
        b = rhs[i]
        acc += a * b
    for i in seq(0, 16):
        dst[i] = src[i]


@instr(
    """{{
    const int8_t *src_ptr = &{src_data};
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip {lhs_data}, %0, 0, {lhs_data}, {rhs_data}" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}}"""
)
def pie_vmulas_accx_ld_lhs_16xi8(
    acc: i32 @ PIE_ACCX,
    lhs: [i8][16] @ PIE_QR,
    rhs: [i8][16] @ PIE_QR,
    src: [i8][16] @ DRAM,
):
    assert stride(lhs, 0) == 1
    assert stride(rhs, 0) == 1
    assert stride(src, 0) == 1

    for i in seq(0, 16):
        a: i32
        b: i32
        a = lhs[i]
        b = rhs[i]
        acc += a * b
    for i in seq(0, 16):
        lhs[i] = src[i]


@instr(
    """{{
    const int8_t *src_ptr = &{src_data};
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip {rhs_data}, %0, 0, {lhs_data}, {rhs_data}" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}}"""
)
def pie_vmulas_accx_ld_rhs_16xi8(
    acc: i32 @ PIE_ACCX,
    lhs: [i8][16] @ PIE_QR,
    rhs: [i8][16] @ PIE_QR,
    src: [i8][16] @ DRAM,
):
    assert stride(lhs, 0) == 1
    assert stride(rhs, 0) == 1
    assert stride(src, 0) == 1

    for i in seq(0, 16):
        a: i32
        b: i32
        a = lhs[i]
        b = rhs[i]
        acc += a * b
    for i in seq(0, 16):
        rhs[i] = src[i]


@instr('__asm__ volatile("ee.srs.accx %0, %1, 0" : "=r"(*{dst}) : "r"(0));')
def pie_srs_accx(dst: i32 @ DRAM, acc: i32 @ PIE_ACCX):
    dst = acc


@instr('__asm__ volatile("rur.accx_0 %0" : "=r"(*{dst}));')
def pie_rur_accx(dst: i32 @ DRAM, acc: i32 @ PIE_ACCX):
    dst = acc


@instr('__asm__ volatile("ee.zero.q {dst_data}");')
def pie_zero_4xf32(dst: [f32][4] @ PIE_QR):
    assert stride(dst, 0) == 1

    for i in seq(0, 4):
        dst[i] = 0.0


@instr('__asm__ volatile("mv.qr {dst_data}, {src_data}");')
def pie_mv_4xf32(dst: [f32][4] @ PIE_QR, src: [f32][4] @ PIE_QR):
    assert stride(dst, 0) == 1
    assert stride(src, 0) == 1

    for i in seq(0, 4):
        dst[i] = src[i]


@instr(
    """{{
    const float *src_ptr = &{src_data};
    __asm__ volatile("ee.vld.128.ip {dst_data}, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}}"""
)
def pie_vld_4xf32(dst: [f32][4] @ PIE_QR, src: [f32][4] @ DRAM):
    assert stride(dst, 0) == 1
    assert stride(src, 0) == 1

    for i in seq(0, 4):
        dst[i] = src[i]


@instr(
    """{{
    const float *src_ptr = &{src_data};
    __asm__ volatile("ee.vld.l.64.ip {dst_data}, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[2])src_ptr));
}}"""
)
def pie_vld_l_2xf32(dst: [f32][4] @ PIE_QR, src: [f32][2] @ DRAM):
    assert stride(dst, 0) == 1
    assert stride(src, 0) == 1

    for i in seq(0, 2):
        dst[i] = src[i]


@instr(
    """{{
    const float *src_ptr = &{src_data};
    __asm__ volatile("ee.vld.h.64.ip {dst_data}, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[2])src_ptr));
}}"""
)
def pie_vld_h_2xf32(dst: [f32][4] @ PIE_QR, src: [f32][2] @ DRAM):
    assert stride(dst, 0) == 1
    assert stride(src, 0) == 1

    for i in seq(0, 2):
        dst[2 + i] = src[i]


@instr(
    """{{
    const float *src_ptr = &{src_data};
    __asm__ volatile("ee.vldbc.32.ip {dst_data}, %0, 0" :: "r"(src_ptr), "m"(*src_ptr));
}}"""
)
def pie_broadcast_4xf32(dst: [f32][4] @ PIE_QR, src: [f32][1] @ DRAM):
    assert stride(dst, 0) == 1

    for i in seq(0, 4):
        dst[i] = src[0]


@instr(
    """{{
    float *dst_ptr = &{dst_data};
    __asm__ volatile("ee.vst.128.ip {src_data}, %1, 0" : "=m"(*(float (*)[4])dst_ptr) : "r"(dst_ptr));
}}"""
)
def pie_vst_4xf32(dst: [f32][4] @ DRAM, src: [f32][4] @ PIE_QR):
    assert stride(dst, 0) == 1
    assert stride(src, 0) == 1

    for i in seq(0, 4):
        dst[i] = src[i]


@instr(
    """{{
    float *dst_ptr = &{dst_data};
    __asm__ volatile("ee.vst.l.64.ip {src_data}, %1, 0" : "=m"(*(float (*)[2])dst_ptr) : "r"(dst_ptr));
}}"""
)
def pie_vst_l_2xf32(dst: [f32][2] @ DRAM, src: [f32][4] @ PIE_QR):
    assert stride(dst, 0) == 1
    assert stride(src, 0) == 1

    for i in seq(0, 2):
        dst[i] = src[i]


@instr(
    """{{
    float *dst_ptr = &{dst_data};
    __asm__ volatile("ee.vst.h.64.ip {src_data}, %1, 0" : "=m"(*(float (*)[2])dst_ptr) : "r"(dst_ptr));
}}"""
)
def pie_vst_h_2xf32(dst: [f32][2] @ DRAM, src: [f32][4] @ PIE_QR):
    assert stride(dst, 0) == 1
    assert stride(src, 0) == 1

    for i in seq(0, 2):
        dst[i] = src[2 + i]


@instr('__asm__ volatile("ee.src.q {dst_data}, {src0_data}, {src1_data}");')
def pie_src_4xf32(
    dst: [f32][4] @ PIE_QR,
    src0: [f32][4] @ PIE_QR,
    src1: [f32][4] @ PIE_QR,
    shift: index,
):
    assert stride(dst, 0) == 1
    assert stride(src0, 0) == 1
    assert stride(src1, 0) == 1
    assert shift >= 0
    assert shift < 4
    assert ConfigPie.sar_byte == 4 * shift

    for i in seq(0, 4):
        if i + shift < 4:
            dst[i] = src0[i + shift]
        else:
            dst[i] = src1[i + shift - 4]


@instr('__asm__ volatile("ee.src.q.qup {dst_data}, {src0_data}, {src1_data}");')
def pie_src_qup_4xf32(
    dst: [f32][4] @ PIE_QR,
    src0: [f32][4] @ PIE_QR,
    src1: [f32][4] @ PIE_QR,
    shift: index,
):
    assert stride(dst, 0) == 1
    assert stride(src0, 0) == 1
    assert stride(src1, 0) == 1
    assert shift >= 0
    assert shift < 4
    assert ConfigPie.sar_byte == 4 * shift

    for i in seq(0, 4):
        if i + shift < 4:
            dst[i] = src0[i + shift]
        else:
            dst[i] = src1[i + shift - 4]
    for i in seq(0, 4):
        src0[i] = src1[i]


@instr(
    """{{
    const float *src_ptr = &{src_data};
    __asm__ volatile("ee.ldf.128.ip %3, %2, %1, %0, %4, 0" : "=f"((&{dst_data})[0]), "=f"((&{dst_data})[1]), "=f"((&{dst_data})[2]), "=f"((&{dst_data})[3]) : "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}}"""
)
def pie_ldf_4xf32(dst: [f32][4] @ DRAM, src: [f32][4] @ DRAM):
    assert stride(dst, 0) == 1
    assert stride(src, 0) == 1

    for i in seq(0, 4):
        dst[i] = src[i]


@instr(
    """{{
    const float *src_ptr = &{src_data};
    __asm__ volatile("ee.ldf.64.ip %1, %0, %2, 0" : "=f"((&{dst_data})[0]), "=f"((&{dst_data})[1]) : "r"(src_ptr), "m"(*(const float (*)[2])src_ptr));
}}"""
)
def pie_ldf_2xf32(dst: [f32][2] @ DRAM, src: [f32][2] @ DRAM):
    assert stride(dst, 0) == 1
    assert stride(src, 0) == 1

    for i in seq(0, 2):
        dst[i] = src[i]


@instr(
    """{{
    float *dst_ptr = &{dst_data};
    __asm__ volatile("ee.stf.128.ip %4, %3, %2, %1, %5, 0" : "=m"(*(float (*)[4])dst_ptr) : "f"((&{src_data})[0]), "f"((&{src_data})[1]), "f"((&{src_data})[2]), "f"((&{src_data})[3]), "r"(dst_ptr));
}}"""
)
def pie_stf_4xf32(dst: [f32][4] @ DRAM, src: [f32][4] @ DRAM):
    assert stride(dst, 0) == 1
    assert stride(src, 0) == 1

    for i in seq(0, 4):
        dst[i] = src[i]


@instr(
    """{{
    float *dst_ptr = &{dst_data};
    __asm__ volatile("ee.stf.64.ip %2, %1, %3, 0" : "=m"(*(float (*)[2])dst_ptr) : "f"((&{src_data})[0]), "f"((&{src_data})[1]), "r"(dst_ptr));
}}"""
)
def pie_stf_2xf32(dst: [f32][2] @ DRAM, src: [f32][2] @ DRAM):
    assert stride(dst, 0) == 1
    assert stride(src, 0) == 1

    for i in seq(0, 2):
        dst[i] = src[i]
