
#pragma once
#ifndef MODEL_H
#define MODEL_H

#ifdef __cplusplus
extern "C" {
#endif


#include <stdint.h>
#include <stdbool.h>

// Compiler feature macros adapted from Hedley (public domain)
// https://github.com/nemequ/hedley

#if defined(__has_builtin)
#  define EXO_HAS_BUILTIN(builtin) __has_builtin(builtin)
#else
#  define EXO_HAS_BUILTIN(builtin) (0)
#endif

#if EXO_HAS_BUILTIN(__builtin_assume)
#  define EXO_ASSUME(expr) __builtin_assume(expr)
#elif EXO_HAS_BUILTIN(__builtin_unreachable)
#  define EXO_ASSUME(expr) \
      ((void)((expr) ? 1 : (__builtin_unreachable(), 1)))
#else
#  define EXO_ASSUME(expr) ((void)(expr))
#endif


#ifndef EXO_WIN_1F32
#define EXO_WIN_1F32
struct exo_win_1f32{
    float * const data;
    const int_fast32_t strides[1];
};
#endif
#ifndef EXO_WIN_1F32C
#define EXO_WIN_1F32C
struct exo_win_1f32c{
    const float * const data;
    const int_fast32_t strides[1];
};
#endif
#ifndef EXO_WIN_1I8
#define EXO_WIN_1I8
struct exo_win_1i8{
    int8_t * const data;
    const int_fast32_t strides[1];
};
#endif
#ifndef EXO_WIN_1I8C
#define EXO_WIN_1I8C
struct exo_win_1i8c{
    const int8_t * const data;
    const int_fast32_t strides[1];
};
#endif
#ifndef EXO_WIN_2F32
#define EXO_WIN_2F32
struct exo_win_2f32{
    float * const data;
    const int_fast32_t strides[2];
};
#endif
// sanotts_acoustic_frames(
//     offset : index,
//     length : index,
//     x : f32[48, 8] @DRAM,
//     c : f32[40, 8] @DRAM,
//     c1_cache : f32[5, 48, 2 * 2] @DRAM,
//     c2_cache : f32[5, 48, 2 * 2] @DRAM,
//     c1_weight : i8[5, 48, 5, 48] @DRAM,
//     c1_weight_scale : f32[5, 48] @DRAM,
//     c1_bias : f32[5, 48] @DRAM,
//     c2_weight : i8[5, 48, 5, 48] @DRAM,
//     c2_weight_scale : f32[5, 48] @DRAM,
//     c2_bias : f32[5, 48] @DRAM,
//     norm_weight : f32[5, 48] @DRAM,
//     norm_bias : f32[5, 48] @DRAM,
//     out_weight : i8[40, 48] @DRAM,
//     out_weight_scale : f32[40] @DRAM
// )
void sanotts_acoustic_frames( void *ctxt, int_fast32_t offset, int_fast32_t length, const float* x, float* c, float* c1_cache, float* c2_cache, const int8_t* c1_weight, const float* c1_weight_scale, const float* c1_bias, const int8_t* c2_weight, const float* c2_weight_scale, const float* c2_bias, const float* norm_weight, const float* norm_bias, const int8_t* out_weight, const float* out_weight_scale );

// sanotts_acoustic_tokens(
//     offset : index,
//     length : index,
//     x : f32[48, 8] @DRAM,
//     out : f32[48, 8] @DRAM,
//     c1_cache : f32[3, 48, 2 * 2] @DRAM,
//     c2_cache : f32[3, 48, 2 * 2] @DRAM,
//     c1_weight : i8[3, 48, 5, 48] @DRAM,
//     c1_weight_scale : f32[3, 48] @DRAM,
//     c1_bias : f32[3, 48] @DRAM,
//     c2_weight : i8[3, 48, 5, 48] @DRAM,
//     c2_weight_scale : f32[3, 48] @DRAM,
//     c2_bias : f32[3, 48] @DRAM,
//     norm_weight : f32[3, 48] @DRAM,
//     norm_bias : f32[3, 48] @DRAM
// )
void sanotts_acoustic_tokens( void *ctxt, int_fast32_t offset, int_fast32_t length, const float* x, float* out, float* c1_cache, float* c2_cache, const int8_t* c1_weight, const float* c1_weight_scale, const float* c1_bias, const int8_t* c2_weight, const float* c2_weight_scale, const float* c2_bias, const float* norm_weight, const float* norm_bias );

// sanotts_decoder(
//     offset : index,
//     length : index,
//     c : f32[40, 8] @DRAM,
//     spec : f32[1539, 8] @DRAM,
//     inp_cache : f32[40, 2 * 1] @DRAM,
//     dw_cache : f32[5, 76, 2 * 3] @DRAM,
//     c_cache : f32[5, 40, 3] @DRAM,
//     inp_weight : i8[76, 3, 48] @DRAM,
//     inp_weight_scale : f32[76] @DRAM,
//     inp_bias : f32[76] @DRAM,
//     dw_weight : i8[5, 76, 7] @DRAM,
//     dw_weight_scale : f32[5, 76] @DRAM,
//     cdown_weight : i8[5, 12, 48] @DRAM,
//     cdown_weight_scale : f32[5, 12] @DRAM,
//     cdown_bias : f32[5, 12] @DRAM,
//     cup_weight : i8[5, 76, 16] @DRAM,
//     cup_weight_scale : f32[5, 76] @DRAM,
//     cup_bias : f32[5, 76] @DRAM,
//     pw1_weight : i8[5, 304, 80] @DRAM,
//     pw1_weight_scale : f32[5, 304] @DRAM,
//     pw1_bias : f32[5, 304] @DRAM,
//     pw2_weight : i8[5, 76, 304] @DRAM,
//     pw2_weight_scale : f32[5, 76] @DRAM,
//     pw2_bias : f32[5, 76] @DRAM,
//     gamma : f32[5] @DRAM,
//     hdown_weight : i8[48, 80] @DRAM,
//     hdown_weight_scale : f32[48] @DRAM,
//     hdown_bias : f32[48] @DRAM,
//     hout_weight : i8[1539, 48] @DRAM,
//     hout_weight_scale : f32[1539] @DRAM,
//     hout_bias : f32[1539] @DRAM
// )
void sanotts_decoder( void *ctxt, int_fast32_t offset, int_fast32_t length, const float* c, float* spec, float* inp_cache, float* dw_cache, float* c_cache, const int8_t* inp_weight, const float* inp_weight_scale, const float* inp_bias, const int8_t* dw_weight, const float* dw_weight_scale, const int8_t* cdown_weight, const float* cdown_weight_scale, const float* cdown_bias, const int8_t* cup_weight, const float* cup_weight_scale, const float* cup_bias, const int8_t* pw1_weight, const float* pw1_weight_scale, const float* pw1_bias, const int8_t* pw2_weight, const float* pw2_weight_scale, const float* pw2_bias, const float* gamma, const int8_t* hdown_weight, const float* hdown_weight_scale, const float* hdown_bias, const int8_t* hout_weight, const float* hout_weight_scale, const float* hout_bias );

// sanotts_duration(
//     offset : index,
//     length : index,
//     s_v : f32 @DRAM,
//     x : f32[32, 8] @DRAM,
//     d : i32[8] @DRAM,
//     c1_cache : f32[3, 32, 2 * 2] @DRAM,
//     c2_cache : f32[3, 32, 2 * 2] @DRAM,
//     c1_weight : i8[3, 32, 5, 32] @DRAM,
//     c1_weight_scale : f32[3, 32] @DRAM,
//     c1_bias : f32[3, 32] @DRAM,
//     c2_weight : i8[3, 32, 5, 32] @DRAM,
//     c2_weight_scale : f32[3, 32] @DRAM,
//     c2_bias : f32[3, 32] @DRAM,
//     norm_weight : f32[3, 32] @DRAM,
//     norm_bias : f32[3, 32] @DRAM,
//     gamma : f32[3] @DRAM,
//     proj_weight : i8[1, 32] @DRAM,
//     proj_weight_scale : f32[1] @DRAM,
//     proj_bias : f32[1] @DRAM
// )
void sanotts_duration( void *ctxt, int_fast32_t offset, int_fast32_t length, const float* s_v, const float* x, int32_t* d, float* c1_cache, float* c2_cache, const int8_t* c1_weight, const float* c1_weight_scale, const float* c1_bias, const int8_t* c2_weight, const float* c2_weight_scale, const float* c2_bias, const float* norm_weight, const float* norm_bias, const float* gamma, const int8_t* proj_weight, const float* proj_weight_scale, const float* proj_bias );



#ifdef __cplusplus
}
#endif
#endif  // MODEL_H
