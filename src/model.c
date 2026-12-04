#include "model.h"

#include <stdio.h>
#include <stdlib.h>




static inline int32_t _clamps(int32_t x) {
    int32_t r;
    __asm__("clamps %0, %1, 7" : "=a"(r) : "a"(x));
    return r;
}

#include <math.h>
static inline float _erff(float x) {
    const float a1 = 0.0705230784f;
    const float a2 = 0.0422820123f;
    const float a3 = 0.0092705272f;
    const float a4 = 0.0001520143f;
    const float a5 = 0.0002765672f;
    const float a6 = 0.0000430638f;
    const float a = fabsf(x);
    const float r = 1.0f + a * (a1 + a * (a2 + a * (a3 + a * (a4 + a * (a5 + a * a6)))));
    const float s = r * r;
    const float t = s * s;
    const float u = t * t;
    const float v = u * u;
    return copysignf(1.0f - 1.0f / v, x);
}

#include <math.h>
static inline int32_t _lrintf(float x) {
    int32_t r;
    __asm__("round.s %0, %1, 0" : "=a"(r) : "f"(x));
    return r;
}

float _select_float(float x,float v,float y,float z) {
    if (x < v) return y;
    else return z;
}

#include <math.h>
// dec_cat0(
//     c : f32[40, 8] @DRAM,
//     inp_cache : f32[40, 2 * 1] @DRAM,
//     inp_win : f32[40, 10] @DRAM
// )
static void dec_cat0( void *ctxt, const float* c, float* inp_cache, float* inp_win );

// dec_cat1(
//     c_cache : f32[5, 40, 3] @DRAM,
//     c_delayed : f32[40, 8] @DRAM,
//     b : index,
//     c_win : f32[40, 11] @DRAM
// )
static void dec_cat1( void *ctxt, float* c_cache, float* c_delayed, int_fast32_t b, float* c_win );

// dec_cat2(
//     dw_cache : f32[5, 76, 2 * 3] @DRAM,
//     h : f32[76, 8] @DRAM,
//     b : index,
//     dw_win : f32[76, 14] @DRAM
// )
static void dec_cat2( void *ctxt, float* dw_cache, const float* h, int_fast32_t b, float* dw_win );

// dec_conv0(
//     inp_weight : i8[76, 3, 48] @DRAM,
//     inp_weight_scale : f32[76] @DRAM,
//     inp_bias : f32[76] @DRAM,
//     inp_win : f32[40, 2 * 1 + 8] @DRAM,
//     h : f32[76, 8] @DRAM
// )
static void dec_conv0( void *ctxt, const int8_t* inp_weight, const float* inp_weight_scale, const float* inp_bias, const float* inp_win, float* h );

// dec_dw0(
//     dw_weight : i8[5, 76, 7] @DRAM,
//     dw_weight_scale : f32[5, 76] @DRAM,
//     one : f32 @DRAM,
//     b : index,
//     dw_win : f32[76, 14] @DRAM,
//     a : f32[76, 8] @DRAM,
//     g : f32[76, 8] @DRAM
// )
static void dec_dw0( void *ctxt, const int8_t* dw_weight, const float* dw_weight_scale, const float* one, int_fast32_t b, const float* dw_win, float* a, const float* g );

// dec_lin0(
//     cdown_weight : i8[5, 12, 48] @DRAM,
//     cdown_weight_scale : f32[5, 12] @DRAM,
//     cdown_bias : f32[5, 12] @DRAM,
//     c_delayed : f32[40, 8] @DRAM,
//     b : index,
//     r : f32[12, 8] @DRAM
// )
static void dec_lin0( void *ctxt, const int8_t* cdown_weight, const float* cdown_weight_scale, const float* cdown_bias, const float* c_delayed, int_fast32_t b, float* r );

// dec_lin1(
//     cup_weight : i8[5, 76, 16] @DRAM,
//     cup_weight_scale : f32[5, 76] @DRAM,
//     cup_bias : f32[5, 76] @DRAM,
//     b : index,
//     r : f32[12, 8] @DRAM,
//     g : f32[76, 8] @DRAM
// )
static void dec_lin1( void *ctxt, const int8_t* cup_weight, const float* cup_weight_scale, const float* cup_bias, int_fast32_t b, const float* r, float* g );

// dec_lin2(
//     pw1_weight : i8[5, 304, 80] @DRAM,
//     pw1_weight_scale : f32[5, 304] @DRAM,
//     pw1_bias : f32[5, 304] @DRAM,
//     b : index,
//     a : f32[76, 8] @DRAM,
//     e : f32[304, 8] @DRAM
// )
static void dec_lin2( void *ctxt, const int8_t* pw1_weight, const float* pw1_weight_scale, const float* pw1_bias, int_fast32_t b, const float* a, float* e );

// dec_lin3(
//     pw2_weight : i8[5, 76, 304] @DRAM,
//     pw2_weight_scale : f32[5, 76] @DRAM,
//     pw2_bias : f32[5, 76] @DRAM,
//     gamma : f32[5] @DRAM,
//     h : f32[76, 8] @DRAM,
//     b : index,
//     dw_win : f32[76, 14] @DRAM,
//     e : f32[304, 8] @DRAM
// )
static void dec_lin3( void *ctxt, const int8_t* pw2_weight, const float* pw2_weight_scale, const float* pw2_bias, const float* gamma, float* h, int_fast32_t b, const float* dw_win, const float* e );

// dec_lin4(
//     hdown_weight : i8[48, 80] @DRAM,
//     hdown_weight_scale : f32[48] @DRAM,
//     hdown_bias : f32[48] @DRAM,
//     h : f32[76, 8] @DRAM,
//     hr : f32[48, 8] @DRAM
// )
static void dec_lin4( void *ctxt, const int8_t* hdown_weight, const float* hdown_weight_scale, const float* hdown_bias, const float* h, float* hr );

// dec_lin5(
//     spec : f32[1539, 8] @DRAM,
//     hout_weight : i8[1539, 48] @DRAM,
//     hout_weight_scale : f32[1539] @DRAM,
//     hout_bias : f32[1539] @DRAM,
//     hr : f32[48, 8] @DRAM
// )
static void dec_lin5( void *ctxt, float* spec, const int8_t* hout_weight, const float* hout_weight_scale, const float* hout_bias, const float* hr );

// dur_cat0(
//     c1_cache : f32[3, 32, 2 * 2] @DRAM,
//     h : f32[32, 8] @DRAM,
//     b : index,
//     c1_win : f32[32, 12] @DRAM
// )
static void dur_cat0( void *ctxt, float* c1_cache, const float* h, int_fast32_t b, float* c1_win );

// dur_cat1(
//     c2_cache : f32[3, 32, 2 * 2] @DRAM,
//     b : index,
//     c2_win : f32[32, 12] @DRAM,
//     a : f32[32, 8] @DRAM
// )
static void dur_cat1( void *ctxt, float* c2_cache, int_fast32_t b, float* c2_win, const float* a );

// dur_conv0(
//     c1_weight : i8[3, 32, 5, 32] @DRAM,
//     c1_weight_scale : f32[3, 32] @DRAM,
//     c1_bias : f32[3, 32] @DRAM,
//     b : index,
//     c1_win : f32[32, 2 * 2 + 8] @DRAM,
//     a : f32[32, 8] @DRAM
// )
static void dur_conv0( void *ctxt, const int8_t* c1_weight, const float* c1_weight_scale, const float* c1_bias, int_fast32_t b, const float* c1_win, float* a );

// dur_conv1(
//     c2_weight : i8[3, 32, 5, 32] @DRAM,
//     c2_weight_scale : f32[3, 32] @DRAM,
//     c2_bias : f32[3, 32] @DRAM,
//     b : index,
//     c2_win : f32[32, 12] @DRAM,
//     y : f32[32, 8] @DRAM
// )
static void dur_conv1( void *ctxt, const int8_t* c2_weight, const float* c2_weight_scale, const float* c2_bias, int_fast32_t b, const float* c2_win, float* y );

// dur_cp0(
//     x : f32[32, 8] @DRAM,
//     h : f32[32, 8] @DRAM
// )
static void dur_cp0( void *ctxt, const float* x, float* h );

// dur_lin0(
//     proj_weight : i8[1, 32] @DRAM,
//     proj_weight_scale : f32[1] @DRAM,
//     proj_bias : f32[1] @DRAM,
//     h : f32[32, 8] @DRAM,
//     log_d : f32[1, 8] @DRAM
// )
static void dur_lin0( void *ctxt, const int8_t* proj_weight, const float* proj_weight_scale, const float* proj_bias, const float* h, float* log_d );

// dur_ln0(
//     norm_weight : f32[3, 32] @DRAM,
//     norm_bias : f32[3, 32] @DRAM,
//     c_f32 : f32 @DRAM,
//     b : index,
//     y : f32[32, 8] @DRAM
// )
static void dur_ln0( void *ctxt, const float* norm_weight, const float* norm_bias, const float* c_f32, int_fast32_t b, float* y );

// dur_res0(
//     gamma : f32[3] @DRAM,
//     h : f32[32, 8] @DRAM,
//     b : index,
//     c1_win : f32[32, 12] @DRAM,
//     y : f32[32, 8] @DRAM,
//     gamma_b : f32 @DRAM
// )
static void dur_res0( void *ctxt, const float* gamma, float* h, int_fast32_t b, const float* c1_win, const float* y, float* gamma_b );

// frm_cat0(
//     c1_cache : f32[5, 48, 2 * 2] @DRAM,
//     h : f32[48, 8] @DRAM,
//     b : index,
//     c1_win : f32[48, 12] @DRAM
// )
static void frm_cat0( void *ctxt, float* c1_cache, const float* h, int_fast32_t b, float* c1_win );

// frm_cat1(
//     c2_cache : f32[5, 48, 2 * 2] @DRAM,
//     b : index,
//     c2_win : f32[48, 12] @DRAM,
//     a : f32[48, 8] @DRAM
// )
static void frm_cat1( void *ctxt, float* c2_cache, int_fast32_t b, float* c2_win, const float* a );

// frm_conv0(
//     c1_weight : i8[5, 48, 5, 48] @DRAM,
//     c1_weight_scale : f32[5, 48] @DRAM,
//     c1_bias : f32[5, 48] @DRAM,
//     b : index,
//     c1_win : f32[48, 2 * 2 + 8] @DRAM,
//     a : f32[48, 8] @DRAM
// )
static void frm_conv0( void *ctxt, const int8_t* c1_weight, const float* c1_weight_scale, const float* c1_bias, int_fast32_t b, const float* c1_win, float* a );

// frm_conv1(
//     c2_weight : i8[5, 48, 5, 48] @DRAM,
//     c2_weight_scale : f32[5, 48] @DRAM,
//     c2_bias : f32[5, 48] @DRAM,
//     b : index,
//     c2_win : f32[48, 12] @DRAM,
//     y : f32[48, 8] @DRAM
// )
static void frm_conv1( void *ctxt, const int8_t* c2_weight, const float* c2_weight_scale, const float* c2_bias, int_fast32_t b, const float* c2_win, float* y );

// frm_cp0(
//     x : f32[48, 8] @DRAM,
//     h : f32[48, 8] @DRAM
// )
static void frm_cp0( void *ctxt, const float* x, float* h );

// frm_lin0(
//     c : f32[40, 8] @DRAM,
//     out_weight : i8[40, 48] @DRAM,
//     out_weight_scale : f32[40] @DRAM,
//     h : f32[48, 8] @DRAM
// )
static void frm_lin0( void *ctxt, float* c, const int8_t* out_weight, const float* out_weight_scale, const float* h );

// frm_ln0(
//     norm_weight : f32[5, 48] @DRAM,
//     norm_bias : f32[5, 48] @DRAM,
//     c_f32 : f32 @DRAM,
//     b : index,
//     y : f32[48, 8] @DRAM
// )
static void frm_ln0( void *ctxt, const float* norm_weight, const float* norm_bias, const float* c_f32, int_fast32_t b, float* y );

// frm_res0(
//     h : f32[48, 8] @DRAM,
//     one : f32 @DRAM,
//     c1_win : f32[48, 12] @DRAM,
//     y : f32[48, 8] @DRAM
// )
static void frm_res0( void *ctxt, float* h, const float* one, const float* c1_win, const float* y );

// gelu(
//     C : size,
//     T : size,
//     x : [f32][C, T] @DRAM
// )
static void gelu( void *ctxt, int_fast32_t C, int_fast32_t T, struct exo_win_2f32 x );

// tok_cat0(
//     out : f32[48, 8] @DRAM,
//     c1_cache : f32[3, 48, 2 * 2] @DRAM,
//     b : index,
//     c1_win : f32[48, 12] @DRAM
// )
static void tok_cat0( void *ctxt, const float* out, float* c1_cache, int_fast32_t b, float* c1_win );

// tok_cat1(
//     c2_cache : f32[3, 48, 2 * 2] @DRAM,
//     b : index,
//     c2_win : f32[48, 12] @DRAM,
//     a : f32[48, 8] @DRAM
// )
static void tok_cat1( void *ctxt, float* c2_cache, int_fast32_t b, float* c2_win, const float* a );

// tok_conv0(
//     c1_weight : i8[3, 48, 5, 48] @DRAM,
//     c1_weight_scale : f32[3, 48] @DRAM,
//     c1_bias : f32[3, 48] @DRAM,
//     b : index,
//     c1_win : f32[48, 2 * 2 + 8] @DRAM,
//     a : f32[48, 8] @DRAM
// )
static void tok_conv0( void *ctxt, const int8_t* c1_weight, const float* c1_weight_scale, const float* c1_bias, int_fast32_t b, const float* c1_win, float* a );

// tok_conv1(
//     c2_weight : i8[3, 48, 5, 48] @DRAM,
//     c2_weight_scale : f32[3, 48] @DRAM,
//     c2_bias : f32[3, 48] @DRAM,
//     b : index,
//     c2_win : f32[48, 12] @DRAM,
//     y : f32[48, 8] @DRAM
// )
static void tok_conv1( void *ctxt, const int8_t* c2_weight, const float* c2_weight_scale, const float* c2_bias, int_fast32_t b, const float* c2_win, float* y );

// tok_cp0(
//     x : f32[48, 8] @DRAM,
//     out : f32[48, 8] @DRAM
// )
static void tok_cp0( void *ctxt, const float* x, float* out );

// tok_ln0(
//     norm_weight : f32[3, 48] @DRAM,
//     norm_bias : f32[3, 48] @DRAM,
//     c_f32 : f32 @DRAM,
//     b : index,
//     y : f32[48, 8] @DRAM
// )
static void tok_ln0( void *ctxt, const float* norm_weight, const float* norm_bias, const float* c_f32, int_fast32_t b, float* y );

// tok_res0(
//     out : f32[48, 8] @DRAM,
//     one : f32 @DRAM,
//     c1_win : f32[48, 12] @DRAM,
//     y : f32[48, 8] @DRAM
// )
static void tok_res0( void *ctxt, float* out, const float* one, const float* c1_win, const float* y );

// dec_cat0(
//     c : f32[40, 8] @DRAM,
//     inp_cache : f32[40, 2 * 1] @DRAM,
//     inp_win : f32[40, 10] @DRAM
// )
static void dec_cat0( void *ctxt, const float* c, float* inp_cache, float* inp_win ) {
for (int_fast32_t c_1 = 0; c_1 < 40; c_1++) {
  for (int_fast32_t t = 0; t < 2; t++) {
    inp_win[c_1 * 10 + t] = inp_cache[c_1 * 2 + t];
  }
  for (int_fast32_t t = 0; t < 8; t++) {
    inp_win[c_1 * 10 + 2 + t] = c[c_1 * 8 + t];
  }
  for (int_fast32_t t = 0; t < 2; t++) {
    inp_cache[c_1 * 2 + t] = inp_win[c_1 * 10 + 8 + t];
  }
}
}

// dec_cat1(
//     c_cache : f32[5, 40, 3] @DRAM,
//     c_delayed : f32[40, 8] @DRAM,
//     b : index,
//     c_win : f32[40, 11] @DRAM
// )
static void dec_cat1( void *ctxt, float* c_cache, float* c_delayed, int_fast32_t b, float* c_win ) {
EXO_ASSUME(0 <= b);
EXO_ASSUME(b < 5);
for (int_fast32_t c = 0; c < 40; c++) {
  for (int_fast32_t t = 0; t < 3; t++) {
    c_win[c * 11 + t] = c_cache[b * 120 + c * 3 + t];
  }
  for (int_fast32_t t = 0; t < 8; t++) {
    c_win[c * 11 + 3 + t] = c_delayed[c * 8 + t];
  }
  for (int_fast32_t t = 0; t < 3; t++) {
    c_cache[b * 120 + c * 3 + t] = c_win[c * 11 + 8 + t];
  }
  for (int_fast32_t t = 0; t < 8; t++) {
    c_delayed[c * 8 + t] = c_win[c * 11 + t];
  }
}
}

// dec_cat2(
//     dw_cache : f32[5, 76, 2 * 3] @DRAM,
//     h : f32[76, 8] @DRAM,
//     b : index,
//     dw_win : f32[76, 14] @DRAM
// )
static void dec_cat2( void *ctxt, float* dw_cache, const float* h, int_fast32_t b, float* dw_win ) {
EXO_ASSUME(0 <= b);
EXO_ASSUME(b < 5);
for (int_fast32_t c = 0; c < 76; c++) {
  for (int_fast32_t t = 0; t < 6; t++) {
    dw_win[c * 14 + t] = dw_cache[b * 456 + c * 6 + t];
  }
  for (int_fast32_t t = 0; t < 8; t++) {
    dw_win[c * 14 + 6 + t] = h[c * 8 + t];
  }
  for (int_fast32_t t = 0; t < 6; t++) {
    dw_cache[b * 456 + c * 6 + t] = dw_win[c * 14 + 8 + t];
  }
}
}

// dec_conv0(
//     inp_weight : i8[76, 3, 48] @DRAM,
//     inp_weight_scale : f32[76] @DRAM,
//     inp_bias : f32[76] @DRAM,
//     inp_win : f32[40, 2 * 1 + 8] @DRAM,
//     h : f32[76, 8] @DRAM
// )
static void dec_conv0( void *ctxt, const int8_t* inp_weight, const float* inp_weight_scale, const float* inp_bias, const float* inp_win, float* h ) {
static int8_t __attribute__((aligned(16))) x_i8[10 * 48];
static float __attribute__((aligned(16))) x_scale[10];
static float __attribute__((aligned(16))) amax[10];
static float __attribute__((aligned(16))) inv_scale[10];
for (int_fast32_t to_a = 0; to_a < 2; to_a++) {
  float amax_r_0;
  float amax_r_1;
  float amax_r_2;
  float amax_r_3;
  float amax_r_4;
  amax_r_0 = amax[5 * to_a];
  amax_r_1 = amax[1 + 5 * to_a];
  amax_r_2 = amax[2 + 5 * to_a];
  amax_r_3 = amax[3 + 5 * to_a];
  amax_r_4 = amax[4 + 5 * to_a];
  amax_r_0 = 0.0f;
  amax_r_1 = 0.0f;
  amax_r_2 = 0.0f;
  amax_r_3 = 0.0f;
  amax_r_4 = 0.0f;
  for (int_fast32_t c = 0; c < 40; c++) {
    float ax;
    ax = fabsf((float)(inp_win[c * 10 + 5 * to_a]));
    amax_r_0 = _select_float((float)amax_r_0, (float)ax, (float)ax, (float)amax_r_0);
    float ax_1;
    ax_1 = fabsf((float)(inp_win[c * 10 + 1 + 5 * to_a]));
    amax_r_1 = _select_float((float)amax_r_1, (float)ax_1, (float)ax_1, (float)amax_r_1);
    float ax_2;
    ax_2 = fabsf((float)(inp_win[c * 10 + 2 + 5 * to_a]));
    amax_r_2 = _select_float((float)amax_r_2, (float)ax_2, (float)ax_2, (float)amax_r_2);
    float ax_3;
    ax_3 = fabsf((float)(inp_win[c * 10 + 3 + 5 * to_a]));
    amax_r_3 = _select_float((float)amax_r_3, (float)ax_3, (float)ax_3, (float)amax_r_3);
    float ax_4;
    ax_4 = fabsf((float)(inp_win[c * 10 + 4 + 5 * to_a]));
    amax_r_4 = _select_float((float)amax_r_4, (float)ax_4, (float)ax_4, (float)amax_r_4);
  }
  amax[5 * to_a] = amax_r_0;
  amax[1 + 5 * to_a] = amax_r_1;
  amax[2 + 5 * to_a] = amax_r_2;
  amax[3 + 5 * to_a] = amax_r_3;
  amax[4 + 5 * to_a] = amax_r_4;
}
for (int_fast32_t t = 0; t < 10; t++) {
  inv_scale[t] = _select_float((float)0.0f, (float)amax[t], (float)127.0f / amax[t], (float)0.0f);
  x_scale[t] = amax[t] / 127.0f;
}
for (int_fast32_t to_q = 0; to_q < 2; to_q++) {
  float is_r_0;
  float is_r_1;
  float is_r_2;
  float is_r_3;
  is_r_0 = inv_scale[4 * to_q];
  is_r_1 = inv_scale[1 + 4 * to_q];
  is_r_2 = inv_scale[2 + 4 * to_q];
  is_r_3 = inv_scale[3 + 4 * to_q];
  for (int_fast32_t c = 0; c < 40; c++) {
    int32_t q;
    q = (int32_t)(_lrintf((float)(inp_win[c * 10 + 4 * to_q] * is_r_0)));
    x_i8[4 * to_q * 48 + c] = (int8_t)(_clamps((int32_t)(q)));
    int32_t q_1;
    q_1 = (int32_t)(_lrintf((float)(inp_win[c * 10 + 1 + 4 * to_q] * is_r_1)));
    x_i8[(1 + 4 * to_q) * 48 + c] = (int8_t)(_clamps((int32_t)(q_1)));
    int32_t q_2;
    q_2 = (int32_t)(_lrintf((float)(inp_win[c * 10 + 2 + 4 * to_q] * is_r_2)));
    x_i8[(2 + 4 * to_q) * 48 + c] = (int8_t)(_clamps((int32_t)(q_2)));
    int32_t q_3;
    q_3 = (int32_t)(_lrintf((float)(inp_win[c * 10 + 3 + 4 * to_q] * is_r_3)));
    x_i8[(3 + 4 * to_q) * 48 + c] = (int8_t)(_clamps((int32_t)(q_3)));
  }
  for (int_fast32_t c = 40; c < 48; c++) {
    x_i8[4 * to_q * 48 + c] = ((int8_t) 0);
  }
  for (int_fast32_t c = 40; c < 48; c++) {
    x_i8[(1 + 4 * to_q) * 48 + c] = ((int8_t) 0);
  }
  for (int_fast32_t c = 40; c < 48; c++) {
    x_i8[(2 + 4 * to_q) * 48 + c] = ((int8_t) 0);
  }
  for (int_fast32_t c = 40; c < 48; c++) {
    x_i8[(3 + 4 * to_q) * 48 + c] = ((int8_t) 0);
  }
}
for (int_fast32_t ti_q = 0; ti_q < 2; ti_q++) {
  for (int_fast32_t c = 0; c < 40; c++) {
    int32_t q;
    q = (int32_t)(_lrintf((float)(inp_win[c * 10 + 8 + ti_q] * inv_scale[8 + ti_q])));
    x_i8[(8 + ti_q) * 48 + c] = (int8_t)(_clamps((int32_t)(q)));
  }
  for (int_fast32_t c = 40; c < 48; c++) {
    x_i8[(8 + ti_q) * 48 + c] = ((int8_t) 0);
  }
}
for (int_fast32_t o = 0; o < 76; o++) {
  static float __attribute__((aligned(16))) acc[8];
  {
    const int8_t *src_ptr = &inp_weight[(o) * (144)];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &inp_weight[(o) * (144) + 16];
    __asm__ volatile("ee.vld.128.ip q1, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &inp_weight[(o) * (144) + 32];
    __asm__ volatile("ee.vld.128.ip q2, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &inp_weight[(o) * (144) + 48];
    __asm__ volatile("ee.vld.128.ip q3, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &inp_weight[(o) * (144) + 48 + 16];
    __asm__ volatile("ee.vld.128.ip q4, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &inp_weight[(o) * (144) + 48 + 32];
    __asm__ volatile("ee.vld.128.ip q5, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  for (int_fast32_t t = 0; t < 8; t++) {
    float a_t;
    a_t = 0.0f;
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(t) * (48)];
    __asm__ volatile("ee.vld.128.ip q6, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(t) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q0, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(t) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q6, %0, 0, q1, q7" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(1 + t) * (48)];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q2, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    float dot_f32;
    int32_t dot_r;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r)));
    dot_f32 = (float)(dot_r);
    a_t += dot_f32 * x_scale[t];
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(1 + t) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q6, %0, 0, q3, q7" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(1 + t) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q4, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    __asm__ volatile("ee.vmulas.s8.accx q5, q7");
    float dot_f32_1;
    int32_t dot_r_1;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r_1)));
    dot_f32_1 = (float)(dot_r_1);
    a_t += dot_f32_1 * x_scale[1 + t];
    acc[t] = a_t;
  }
  float ws_o;
  ws_o = inp_weight_scale[o];
  float b_o;
  b_o = inp_bias[o];
  {
    const int8_t *src_ptr = &inp_weight[(o) * (144) + (2) * (48)];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &inp_weight[(o) * (144) + (2) * (48) + 16];
    __asm__ volatile("ee.vld.128.ip q1, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &inp_weight[(o) * (144) + (2) * (48) + 32];
    __asm__ volatile("ee.vld.128.ip q2, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  for (int_fast32_t to = 0; to < 4; to++) {
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(2 + 2 * to) * (48)];
    __asm__ volatile("ee.vld.128.ip q3, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(2 + 2 * to) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q4, %0, 0, q0, q3" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(2 + 2 * to) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q3, %0, 0, q1, q4" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(3 + 2 * to) * (48)];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q4, %0, 0, q2, q3" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    float dot_f32;
    int32_t dot_r;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r)));
    dot_f32 = (float)(dot_r);
    acc[2 * to] += dot_f32 * x_scale[2 + 2 * to];
    float out_v;
    out_v = acc[2 * to] * ws_o;
    out_v += b_o;
    h[o * 8 + 2 * to] = out_v;
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(3 + 2 * to) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q3, %0, 0, q0, q4" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(3 + 2 * to) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q4, %0, 0, q1, q3" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    __asm__ volatile("ee.vmulas.s8.accx q2, q4");
    float dot_f32_1;
    int32_t dot_r_1;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r_1)));
    dot_f32_1 = (float)(dot_r_1);
    acc[1 + 2 * to] += dot_f32_1 * x_scale[3 + 2 * to];
    float out_v_1;
    out_v_1 = acc[1 + 2 * to] * ws_o;
    out_v_1 += b_o;
    h[o * 8 + 1 + 2 * to] = out_v_1;
  }
}
}

// dec_dw0(
//     dw_weight : i8[5, 76, 7] @DRAM,
//     dw_weight_scale : f32[5, 76] @DRAM,
//     one : f32 @DRAM,
//     b : index,
//     dw_win : f32[76, 14] @DRAM,
//     a : f32[76, 8] @DRAM,
//     g : f32[76, 8] @DRAM
// )
static void dec_dw0( void *ctxt, const int8_t* dw_weight, const float* dw_weight_scale, const float* one, int_fast32_t b, const float* dw_win, float* a, const float* g ) {
EXO_ASSUME(0 <= b);
EXO_ASSUME(b < 5);
static int8_t __attribute__((aligned(16))) x_i8[14 * 76];
static float __attribute__((aligned(16))) x_scale[14];
static float __attribute__((aligned(16))) amax[14];
static float __attribute__((aligned(16))) inv_scale[14];
for (int_fast32_t to_a = 0; to_a < 2; to_a++) {
  float amax_r_0;
  float amax_r_1;
  float amax_r_2;
  float amax_r_3;
  float amax_r_4;
  float amax_r_5;
  float amax_r_6;
  amax_r_0 = amax[7 * to_a];
  amax_r_1 = amax[1 + 7 * to_a];
  amax_r_2 = amax[2 + 7 * to_a];
  amax_r_3 = amax[3 + 7 * to_a];
  amax_r_4 = amax[4 + 7 * to_a];
  amax_r_5 = amax[5 + 7 * to_a];
  amax_r_6 = amax[6 + 7 * to_a];
  amax_r_0 = 0.0f;
  amax_r_1 = 0.0f;
  amax_r_2 = 0.0f;
  amax_r_3 = 0.0f;
  amax_r_4 = 0.0f;
  amax_r_5 = 0.0f;
  amax_r_6 = 0.0f;
  for (int_fast32_t c = 0; c < 76; c++) {
    float ax;
    ax = fabsf((float)(dw_win[c * 14 + 7 * to_a]));
    amax_r_0 = _select_float((float)amax_r_0, (float)ax, (float)ax, (float)amax_r_0);
    float ax_1;
    ax_1 = fabsf((float)(dw_win[c * 14 + 1 + 7 * to_a]));
    amax_r_1 = _select_float((float)amax_r_1, (float)ax_1, (float)ax_1, (float)amax_r_1);
    float ax_2;
    ax_2 = fabsf((float)(dw_win[c * 14 + 2 + 7 * to_a]));
    amax_r_2 = _select_float((float)amax_r_2, (float)ax_2, (float)ax_2, (float)amax_r_2);
    float ax_3;
    ax_3 = fabsf((float)(dw_win[c * 14 + 3 + 7 * to_a]));
    amax_r_3 = _select_float((float)amax_r_3, (float)ax_3, (float)ax_3, (float)amax_r_3);
    float ax_4;
    ax_4 = fabsf((float)(dw_win[c * 14 + 4 + 7 * to_a]));
    amax_r_4 = _select_float((float)amax_r_4, (float)ax_4, (float)ax_4, (float)amax_r_4);
    float ax_5;
    ax_5 = fabsf((float)(dw_win[c * 14 + 5 + 7 * to_a]));
    amax_r_5 = _select_float((float)amax_r_5, (float)ax_5, (float)ax_5, (float)amax_r_5);
    float ax_6;
    ax_6 = fabsf((float)(dw_win[c * 14 + 6 + 7 * to_a]));
    amax_r_6 = _select_float((float)amax_r_6, (float)ax_6, (float)ax_6, (float)amax_r_6);
  }
  amax[7 * to_a] = amax_r_0;
  amax[1 + 7 * to_a] = amax_r_1;
  amax[2 + 7 * to_a] = amax_r_2;
  amax[3 + 7 * to_a] = amax_r_3;
  amax[4 + 7 * to_a] = amax_r_4;
  amax[5 + 7 * to_a] = amax_r_5;
  amax[6 + 7 * to_a] = amax_r_6;
}
for (int_fast32_t t = 0; t < 14; t++) {
  inv_scale[t] = _select_float((float)0.0f, (float)amax[t], (float)127.0f / amax[t], (float)0.0f);
  x_scale[t] = amax[t] / 127.0f;
}
for (int_fast32_t to_q = 0; to_q < 3; to_q++) {
  float is_r_0;
  float is_r_1;
  float is_r_2;
  float is_r_3;
  is_r_0 = inv_scale[4 * to_q];
  is_r_1 = inv_scale[1 + 4 * to_q];
  is_r_2 = inv_scale[2 + 4 * to_q];
  is_r_3 = inv_scale[3 + 4 * to_q];
  for (int_fast32_t c = 0; c < 76; c++) {
    int32_t q;
    q = (int32_t)(_lrintf((float)(dw_win[c * 14 + 4 * to_q] * is_r_0)));
    x_i8[4 * to_q * 76 + c] = (int8_t)(_clamps((int32_t)(q)));
    int32_t q_1;
    q_1 = (int32_t)(_lrintf((float)(dw_win[c * 14 + 1 + 4 * to_q] * is_r_1)));
    x_i8[(1 + 4 * to_q) * 76 + c] = (int8_t)(_clamps((int32_t)(q_1)));
    int32_t q_2;
    q_2 = (int32_t)(_lrintf((float)(dw_win[c * 14 + 2 + 4 * to_q] * is_r_2)));
    x_i8[(2 + 4 * to_q) * 76 + c] = (int8_t)(_clamps((int32_t)(q_2)));
    int32_t q_3;
    q_3 = (int32_t)(_lrintf((float)(dw_win[c * 14 + 3 + 4 * to_q] * is_r_3)));
    x_i8[(3 + 4 * to_q) * 76 + c] = (int8_t)(_clamps((int32_t)(q_3)));
  }
}
for (int_fast32_t ti_q = 0; ti_q < 2; ti_q++) {
  for (int_fast32_t c = 0; c < 76; c++) {
    int32_t q;
    q = (int32_t)(_lrintf((float)(dw_win[c * 14 + 12 + ti_q] * inv_scale[12 + ti_q])));
    x_i8[(12 + ti_q) * 76 + c] = (int8_t)(_clamps((int32_t)(q)));
  }
}
for (int_fast32_t c = 0; c < 76; c++) {
  int8_t w_c_0;
  int8_t w_c_1;
  int8_t w_c_2;
  int8_t w_c_3;
  int8_t w_c_4;
  int8_t w_c_5;
  int8_t w_c_6;
  w_c_0 = dw_weight[b * 532 + c * 7];
  w_c_1 = dw_weight[b * 532 + c * 7 + 1];
  w_c_2 = dw_weight[b * 532 + c * 7 + 2];
  w_c_3 = dw_weight[b * 532 + c * 7 + 3];
  w_c_4 = dw_weight[b * 532 + c * 7 + 4];
  w_c_5 = dw_weight[b * 532 + c * 7 + 5];
  w_c_6 = dw_weight[b * 532 + c * 7 + 6];
  float ws_c;
  ws_c = dw_weight_scale[b * 76 + c];
  for (int_fast32_t t = 0; t < 8; t++) {
    float acc;
    acc = 0.0f;
    int32_t x_i32;
    int32_t w_i32;
    float prod;
    x_i32 = (int32_t)(x_i8[t * 76 + c]);
    w_i32 = (int32_t)(w_c_0);
    prod = (float)(w_i32 * x_i32);
    acc += prod * x_scale[t];
    int32_t x_i32_1;
    int32_t w_i32_1;
    float prod_1;
    x_i32_1 = (int32_t)(x_i8[(1 + t) * 76 + c]);
    w_i32_1 = (int32_t)(w_c_1);
    prod_1 = (float)(w_i32_1 * x_i32_1);
    acc += prod_1 * x_scale[1 + t];
    int32_t x_i32_2;
    int32_t w_i32_2;
    float prod_2;
    x_i32_2 = (int32_t)(x_i8[(2 + t) * 76 + c]);
    w_i32_2 = (int32_t)(w_c_2);
    prod_2 = (float)(w_i32_2 * x_i32_2);
    acc += prod_2 * x_scale[2 + t];
    int32_t x_i32_3;
    int32_t w_i32_3;
    float prod_3;
    x_i32_3 = (int32_t)(x_i8[(3 + t) * 76 + c]);
    w_i32_3 = (int32_t)(w_c_3);
    prod_3 = (float)(w_i32_3 * x_i32_3);
    acc += prod_3 * x_scale[3 + t];
    int32_t x_i32_4;
    int32_t w_i32_4;
    float prod_4;
    x_i32_4 = (int32_t)(x_i8[(4 + t) * 76 + c]);
    w_i32_4 = (int32_t)(w_c_4);
    prod_4 = (float)(w_i32_4 * x_i32_4);
    acc += prod_4 * x_scale[4 + t];
    int32_t x_i32_5;
    int32_t w_i32_5;
    float prod_5;
    x_i32_5 = (int32_t)(x_i8[(5 + t) * 76 + c]);
    w_i32_5 = (int32_t)(w_c_5);
    prod_5 = (float)(w_i32_5 * x_i32_5);
    acc += prod_5 * x_scale[5 + t];
    int32_t x_i32_6;
    int32_t w_i32_6;
    float prod_6;
    x_i32_6 = (int32_t)(x_i8[(6 + t) * 76 + c]);
    w_i32_6 = (int32_t)(w_c_6);
    prod_6 = (float)(w_i32_6 * x_i32_6);
    acc += prod_6 * x_scale[6 + t];
    float out_v;
    out_v = acc * ws_c;
    out_v += *one * g[c * 8 + t];
    a[c * 8 + t] = out_v;
  }
}
}

// dec_lin0(
//     cdown_weight : i8[5, 12, 48] @DRAM,
//     cdown_weight_scale : f32[5, 12] @DRAM,
//     cdown_bias : f32[5, 12] @DRAM,
//     c_delayed : f32[40, 8] @DRAM,
//     b : index,
//     r : f32[12, 8] @DRAM
// )
static void dec_lin0( void *ctxt, const int8_t* cdown_weight, const float* cdown_weight_scale, const float* cdown_bias, const float* c_delayed, int_fast32_t b, float* r ) {
EXO_ASSUME(0 <= b);
EXO_ASSUME(b < 5);
static int8_t __attribute__((aligned(16))) x_i8[8 * 48];
static float __attribute__((aligned(16))) x_scale[8];
static float __attribute__((aligned(16))) amax[8];
static float __attribute__((aligned(16))) inv_scale[8];
float amax_r_0;
float amax_r_1;
float amax_r_2;
float amax_r_3;
float amax_r_4;
float amax_r_5;
float amax_r_6;
float amax_r_7;
amax_r_0 = amax[0];
amax_r_1 = amax[1];
amax_r_2 = amax[2];
amax_r_3 = amax[3];
amax_r_4 = amax[4];
amax_r_5 = amax[5];
amax_r_6 = amax[6];
amax_r_7 = amax[7];
amax_r_0 = 0.0f;
amax_r_1 = 0.0f;
amax_r_2 = 0.0f;
amax_r_3 = 0.0f;
amax_r_4 = 0.0f;
amax_r_5 = 0.0f;
amax_r_6 = 0.0f;
amax_r_7 = 0.0f;
for (int_fast32_t c = 0; c < 40; c++) {
  float ax;
  ax = fabsf((float)(c_delayed[c * 8]));
  amax_r_0 = _select_float((float)amax_r_0, (float)ax, (float)ax, (float)amax_r_0);
  float ax_1;
  ax_1 = fabsf((float)(c_delayed[c * 8 + 1]));
  amax_r_1 = _select_float((float)amax_r_1, (float)ax_1, (float)ax_1, (float)amax_r_1);
  float ax_2;
  ax_2 = fabsf((float)(c_delayed[c * 8 + 2]));
  amax_r_2 = _select_float((float)amax_r_2, (float)ax_2, (float)ax_2, (float)amax_r_2);
  float ax_3;
  ax_3 = fabsf((float)(c_delayed[c * 8 + 3]));
  amax_r_3 = _select_float((float)amax_r_3, (float)ax_3, (float)ax_3, (float)amax_r_3);
  float ax_4;
  ax_4 = fabsf((float)(c_delayed[c * 8 + 4]));
  amax_r_4 = _select_float((float)amax_r_4, (float)ax_4, (float)ax_4, (float)amax_r_4);
  float ax_5;
  ax_5 = fabsf((float)(c_delayed[c * 8 + 5]));
  amax_r_5 = _select_float((float)amax_r_5, (float)ax_5, (float)ax_5, (float)amax_r_5);
  float ax_6;
  ax_6 = fabsf((float)(c_delayed[c * 8 + 6]));
  amax_r_6 = _select_float((float)amax_r_6, (float)ax_6, (float)ax_6, (float)amax_r_6);
  float ax_7;
  ax_7 = fabsf((float)(c_delayed[c * 8 + 7]));
  amax_r_7 = _select_float((float)amax_r_7, (float)ax_7, (float)ax_7, (float)amax_r_7);
}
amax[0] = amax_r_0;
amax[1] = amax_r_1;
amax[2] = amax_r_2;
amax[3] = amax_r_3;
amax[4] = amax_r_4;
amax[5] = amax_r_5;
amax[6] = amax_r_6;
amax[7] = amax_r_7;
for (int_fast32_t t = 0; t < 8; t++) {
  inv_scale[t] = _select_float((float)0.0f, (float)amax[t], (float)127.0f / amax[t], (float)0.0f);
  x_scale[t] = amax[t] / 127.0f;
}
for (int_fast32_t to_q = 0; to_q < 2; to_q++) {
  float is_r_0;
  float is_r_1;
  float is_r_2;
  float is_r_3;
  is_r_0 = inv_scale[4 * to_q];
  is_r_1 = inv_scale[1 + 4 * to_q];
  is_r_2 = inv_scale[2 + 4 * to_q];
  is_r_3 = inv_scale[3 + 4 * to_q];
  for (int_fast32_t c = 0; c < 40; c++) {
    int32_t q;
    q = (int32_t)(_lrintf((float)(c_delayed[c * 8 + 4 * to_q] * is_r_0)));
    x_i8[4 * to_q * 48 + c] = (int8_t)(_clamps((int32_t)(q)));
    int32_t q_1;
    q_1 = (int32_t)(_lrintf((float)(c_delayed[c * 8 + 1 + 4 * to_q] * is_r_1)));
    x_i8[(1 + 4 * to_q) * 48 + c] = (int8_t)(_clamps((int32_t)(q_1)));
    int32_t q_2;
    q_2 = (int32_t)(_lrintf((float)(c_delayed[c * 8 + 2 + 4 * to_q] * is_r_2)));
    x_i8[(2 + 4 * to_q) * 48 + c] = (int8_t)(_clamps((int32_t)(q_2)));
    int32_t q_3;
    q_3 = (int32_t)(_lrintf((float)(c_delayed[c * 8 + 3 + 4 * to_q] * is_r_3)));
    x_i8[(3 + 4 * to_q) * 48 + c] = (int8_t)(_clamps((int32_t)(q_3)));
  }
  for (int_fast32_t c = 40; c < 48; c++) {
    x_i8[4 * to_q * 48 + c] = ((int8_t) 0);
  }
  for (int_fast32_t c = 40; c < 48; c++) {
    x_i8[(1 + 4 * to_q) * 48 + c] = ((int8_t) 0);
  }
  for (int_fast32_t c = 40; c < 48; c++) {
    x_i8[(2 + 4 * to_q) * 48 + c] = ((int8_t) 0);
  }
  for (int_fast32_t c = 40; c < 48; c++) {
    x_i8[(3 + 4 * to_q) * 48 + c] = ((int8_t) 0);
  }
}
for (int_fast32_t o = 0; o < 12; o++) {
  float ws_o;
  ws_o = cdown_weight_scale[b * 12 + o];
  float b_o;
  b_o = cdown_bias[b * 12 + o];
  {
    const int8_t *src_ptr = &cdown_weight[(b) * (576) + (o) * (48)];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &cdown_weight[(b) * (576) + (o) * (48) + 16];
    __asm__ volatile("ee.vld.128.ip q1, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &cdown_weight[(b) * (576) + (o) * (48) + 32];
    __asm__ volatile("ee.vld.128.ip q2, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  for (int_fast32_t to = 0; to < 4; to++) {
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(2 * to) * (48)];
    __asm__ volatile("ee.vld.128.ip q3, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(2 * to) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q4, %0, 0, q0, q3" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(2 * to) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q3, %0, 0, q1, q4" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(1 + 2 * to) * (48)];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q4, %0, 0, q2, q3" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    float dot_f32;
    int32_t dot_r;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r)));
    dot_f32 = (float)(dot_r);
    float out_v;
    out_v = dot_f32 * x_scale[2 * to] * ws_o;
    out_v += b_o;
    r[o * 8 + 2 * to] = out_v;
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(1 + 2 * to) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q3, %0, 0, q0, q4" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(1 + 2 * to) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q4, %0, 0, q1, q3" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    __asm__ volatile("ee.vmulas.s8.accx q2, q4");
    float dot_f32_1;
    int32_t dot_r_1;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r_1)));
    dot_f32_1 = (float)(dot_r_1);
    float out_v_1;
    out_v_1 = dot_f32_1 * x_scale[1 + 2 * to] * ws_o;
    out_v_1 += b_o;
    r[o * 8 + 1 + 2 * to] = out_v_1;
  }
}
}

// dec_lin1(
//     cup_weight : i8[5, 76, 16] @DRAM,
//     cup_weight_scale : f32[5, 76] @DRAM,
//     cup_bias : f32[5, 76] @DRAM,
//     b : index,
//     r : f32[12, 8] @DRAM,
//     g : f32[76, 8] @DRAM
// )
static void dec_lin1( void *ctxt, const int8_t* cup_weight, const float* cup_weight_scale, const float* cup_bias, int_fast32_t b, const float* r, float* g ) {
EXO_ASSUME(0 <= b);
EXO_ASSUME(b < 5);
static int8_t __attribute__((aligned(16))) x_i8[8 * 16];
static float __attribute__((aligned(16))) x_scale[8];
static float __attribute__((aligned(16))) amax[8];
static float __attribute__((aligned(16))) inv_scale[8];
float amax_r_0;
float amax_r_1;
float amax_r_2;
float amax_r_3;
float amax_r_4;
float amax_r_5;
float amax_r_6;
float amax_r_7;
amax_r_0 = amax[0];
amax_r_1 = amax[1];
amax_r_2 = amax[2];
amax_r_3 = amax[3];
amax_r_4 = amax[4];
amax_r_5 = amax[5];
amax_r_6 = amax[6];
amax_r_7 = amax[7];
amax_r_0 = 0.0f;
amax_r_1 = 0.0f;
amax_r_2 = 0.0f;
amax_r_3 = 0.0f;
amax_r_4 = 0.0f;
amax_r_5 = 0.0f;
amax_r_6 = 0.0f;
amax_r_7 = 0.0f;
for (int_fast32_t c = 0; c < 12; c++) {
  float ax;
  ax = fabsf((float)(r[c * 8]));
  amax_r_0 = _select_float((float)amax_r_0, (float)ax, (float)ax, (float)amax_r_0);
  float ax_1;
  ax_1 = fabsf((float)(r[c * 8 + 1]));
  amax_r_1 = _select_float((float)amax_r_1, (float)ax_1, (float)ax_1, (float)amax_r_1);
  float ax_2;
  ax_2 = fabsf((float)(r[c * 8 + 2]));
  amax_r_2 = _select_float((float)amax_r_2, (float)ax_2, (float)ax_2, (float)amax_r_2);
  float ax_3;
  ax_3 = fabsf((float)(r[c * 8 + 3]));
  amax_r_3 = _select_float((float)amax_r_3, (float)ax_3, (float)ax_3, (float)amax_r_3);
  float ax_4;
  ax_4 = fabsf((float)(r[c * 8 + 4]));
  amax_r_4 = _select_float((float)amax_r_4, (float)ax_4, (float)ax_4, (float)amax_r_4);
  float ax_5;
  ax_5 = fabsf((float)(r[c * 8 + 5]));
  amax_r_5 = _select_float((float)amax_r_5, (float)ax_5, (float)ax_5, (float)amax_r_5);
  float ax_6;
  ax_6 = fabsf((float)(r[c * 8 + 6]));
  amax_r_6 = _select_float((float)amax_r_6, (float)ax_6, (float)ax_6, (float)amax_r_6);
  float ax_7;
  ax_7 = fabsf((float)(r[c * 8 + 7]));
  amax_r_7 = _select_float((float)amax_r_7, (float)ax_7, (float)ax_7, (float)amax_r_7);
}
amax[0] = amax_r_0;
amax[1] = amax_r_1;
amax[2] = amax_r_2;
amax[3] = amax_r_3;
amax[4] = amax_r_4;
amax[5] = amax_r_5;
amax[6] = amax_r_6;
amax[7] = amax_r_7;
for (int_fast32_t t = 0; t < 8; t++) {
  inv_scale[t] = _select_float((float)0.0f, (float)amax[t], (float)127.0f / amax[t], (float)0.0f);
  x_scale[t] = amax[t] / 127.0f;
}
for (int_fast32_t to_q = 0; to_q < 2; to_q++) {
  float is_r_0;
  float is_r_1;
  float is_r_2;
  float is_r_3;
  is_r_0 = inv_scale[4 * to_q];
  is_r_1 = inv_scale[1 + 4 * to_q];
  is_r_2 = inv_scale[2 + 4 * to_q];
  is_r_3 = inv_scale[3 + 4 * to_q];
  for (int_fast32_t c = 0; c < 12; c++) {
    int32_t q;
    q = (int32_t)(_lrintf((float)(r[c * 8 + 4 * to_q] * is_r_0)));
    x_i8[4 * to_q * 16 + c] = (int8_t)(_clamps((int32_t)(q)));
    int32_t q_1;
    q_1 = (int32_t)(_lrintf((float)(r[c * 8 + 1 + 4 * to_q] * is_r_1)));
    x_i8[(1 + 4 * to_q) * 16 + c] = (int8_t)(_clamps((int32_t)(q_1)));
    int32_t q_2;
    q_2 = (int32_t)(_lrintf((float)(r[c * 8 + 2 + 4 * to_q] * is_r_2)));
    x_i8[(2 + 4 * to_q) * 16 + c] = (int8_t)(_clamps((int32_t)(q_2)));
    int32_t q_3;
    q_3 = (int32_t)(_lrintf((float)(r[c * 8 + 3 + 4 * to_q] * is_r_3)));
    x_i8[(3 + 4 * to_q) * 16 + c] = (int8_t)(_clamps((int32_t)(q_3)));
  }
  for (int_fast32_t c = 12; c < 16; c++) {
    x_i8[4 * to_q * 16 + c] = ((int8_t) 0);
  }
  for (int_fast32_t c = 12; c < 16; c++) {
    x_i8[(1 + 4 * to_q) * 16 + c] = ((int8_t) 0);
  }
  for (int_fast32_t c = 12; c < 16; c++) {
    x_i8[(2 + 4 * to_q) * 16 + c] = ((int8_t) 0);
  }
  for (int_fast32_t c = 12; c < 16; c++) {
    x_i8[(3 + 4 * to_q) * 16 + c] = ((int8_t) 0);
  }
}
for (int_fast32_t o = 0; o < 76; o++) {
  float ws_o;
  ws_o = cup_weight_scale[b * 76 + o];
  float b_o;
  b_o = cup_bias[b * 76 + o];
  {
    const int8_t *src_ptr = &cup_weight[(b) * (1216) + (o) * (16)];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  for (int_fast32_t to = 0; to < 4; to++) {
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(2 * to) * (16)];
    __asm__ volatile("ee.vld.128.ip q1, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(1 + 2 * to) * (16)];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q2, %0, 0, q0, q1" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    float dot_f32;
    int32_t dot_r;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r)));
    dot_f32 = (float)(dot_r);
    float out_v;
    out_v = dot_f32 * x_scale[2 * to] * ws_o;
    out_v += b_o;
    g[o * 8 + 2 * to] = out_v;
    __asm__ volatile("ee.zero.accx");
    __asm__ volatile("ee.vmulas.s8.accx q0, q2");
    float dot_f32_1;
    int32_t dot_r_1;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r_1)));
    dot_f32_1 = (float)(dot_r_1);
    float out_v_1;
    out_v_1 = dot_f32_1 * x_scale[1 + 2 * to] * ws_o;
    out_v_1 += b_o;
    g[o * 8 + 1 + 2 * to] = out_v_1;
  }
}
}

// dec_lin2(
//     pw1_weight : i8[5, 304, 80] @DRAM,
//     pw1_weight_scale : f32[5, 304] @DRAM,
//     pw1_bias : f32[5, 304] @DRAM,
//     b : index,
//     a : f32[76, 8] @DRAM,
//     e : f32[304, 8] @DRAM
// )
static void dec_lin2( void *ctxt, const int8_t* pw1_weight, const float* pw1_weight_scale, const float* pw1_bias, int_fast32_t b, const float* a, float* e ) {
EXO_ASSUME(0 <= b);
EXO_ASSUME(b < 5);
static int8_t __attribute__((aligned(16))) x_i8[8 * 80];
static float __attribute__((aligned(16))) x_scale[8];
static float __attribute__((aligned(16))) amax[8];
static float __attribute__((aligned(16))) inv_scale[8];
float amax_r_0;
float amax_r_1;
float amax_r_2;
float amax_r_3;
float amax_r_4;
float amax_r_5;
float amax_r_6;
float amax_r_7;
amax_r_0 = amax[0];
amax_r_1 = amax[1];
amax_r_2 = amax[2];
amax_r_3 = amax[3];
amax_r_4 = amax[4];
amax_r_5 = amax[5];
amax_r_6 = amax[6];
amax_r_7 = amax[7];
amax_r_0 = 0.0f;
amax_r_1 = 0.0f;
amax_r_2 = 0.0f;
amax_r_3 = 0.0f;
amax_r_4 = 0.0f;
amax_r_5 = 0.0f;
amax_r_6 = 0.0f;
amax_r_7 = 0.0f;
for (int_fast32_t c = 0; c < 76; c++) {
  float ax;
  ax = fabsf((float)(a[c * 8]));
  amax_r_0 = _select_float((float)amax_r_0, (float)ax, (float)ax, (float)amax_r_0);
  float ax_1;
  ax_1 = fabsf((float)(a[c * 8 + 1]));
  amax_r_1 = _select_float((float)amax_r_1, (float)ax_1, (float)ax_1, (float)amax_r_1);
  float ax_2;
  ax_2 = fabsf((float)(a[c * 8 + 2]));
  amax_r_2 = _select_float((float)amax_r_2, (float)ax_2, (float)ax_2, (float)amax_r_2);
  float ax_3;
  ax_3 = fabsf((float)(a[c * 8 + 3]));
  amax_r_3 = _select_float((float)amax_r_3, (float)ax_3, (float)ax_3, (float)amax_r_3);
  float ax_4;
  ax_4 = fabsf((float)(a[c * 8 + 4]));
  amax_r_4 = _select_float((float)amax_r_4, (float)ax_4, (float)ax_4, (float)amax_r_4);
  float ax_5;
  ax_5 = fabsf((float)(a[c * 8 + 5]));
  amax_r_5 = _select_float((float)amax_r_5, (float)ax_5, (float)ax_5, (float)amax_r_5);
  float ax_6;
  ax_6 = fabsf((float)(a[c * 8 + 6]));
  amax_r_6 = _select_float((float)amax_r_6, (float)ax_6, (float)ax_6, (float)amax_r_6);
  float ax_7;
  ax_7 = fabsf((float)(a[c * 8 + 7]));
  amax_r_7 = _select_float((float)amax_r_7, (float)ax_7, (float)ax_7, (float)amax_r_7);
}
amax[0] = amax_r_0;
amax[1] = amax_r_1;
amax[2] = amax_r_2;
amax[3] = amax_r_3;
amax[4] = amax_r_4;
amax[5] = amax_r_5;
amax[6] = amax_r_6;
amax[7] = amax_r_7;
for (int_fast32_t t = 0; t < 8; t++) {
  inv_scale[t] = _select_float((float)0.0f, (float)amax[t], (float)127.0f / amax[t], (float)0.0f);
  x_scale[t] = amax[t] / 127.0f;
}
for (int_fast32_t to_q = 0; to_q < 2; to_q++) {
  float is_r_0;
  float is_r_1;
  float is_r_2;
  float is_r_3;
  is_r_0 = inv_scale[4 * to_q];
  is_r_1 = inv_scale[1 + 4 * to_q];
  is_r_2 = inv_scale[2 + 4 * to_q];
  is_r_3 = inv_scale[3 + 4 * to_q];
  for (int_fast32_t c = 0; c < 76; c++) {
    int32_t q;
    q = (int32_t)(_lrintf((float)(a[c * 8 + 4 * to_q] * is_r_0)));
    x_i8[4 * to_q * 80 + c] = (int8_t)(_clamps((int32_t)(q)));
    int32_t q_1;
    q_1 = (int32_t)(_lrintf((float)(a[c * 8 + 1 + 4 * to_q] * is_r_1)));
    x_i8[(1 + 4 * to_q) * 80 + c] = (int8_t)(_clamps((int32_t)(q_1)));
    int32_t q_2;
    q_2 = (int32_t)(_lrintf((float)(a[c * 8 + 2 + 4 * to_q] * is_r_2)));
    x_i8[(2 + 4 * to_q) * 80 + c] = (int8_t)(_clamps((int32_t)(q_2)));
    int32_t q_3;
    q_3 = (int32_t)(_lrintf((float)(a[c * 8 + 3 + 4 * to_q] * is_r_3)));
    x_i8[(3 + 4 * to_q) * 80 + c] = (int8_t)(_clamps((int32_t)(q_3)));
  }
  for (int_fast32_t c = 76; c < 80; c++) {
    x_i8[4 * to_q * 80 + c] = ((int8_t) 0);
  }
  for (int_fast32_t c = 76; c < 80; c++) {
    x_i8[(1 + 4 * to_q) * 80 + c] = ((int8_t) 0);
  }
  for (int_fast32_t c = 76; c < 80; c++) {
    x_i8[(2 + 4 * to_q) * 80 + c] = ((int8_t) 0);
  }
  for (int_fast32_t c = 76; c < 80; c++) {
    x_i8[(3 + 4 * to_q) * 80 + c] = ((int8_t) 0);
  }
}
for (int_fast32_t o = 0; o < 304; o++) {
  float ws_o;
  ws_o = pw1_weight_scale[b * 304 + o];
  float b_o;
  b_o = pw1_bias[b * 304 + o];
  {
    const int8_t *src_ptr = &pw1_weight[(b) * (24320) + (o) * (80)];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &pw1_weight[(b) * (24320) + (o) * (80) + 16];
    __asm__ volatile("ee.vld.128.ip q1, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &pw1_weight[(b) * (24320) + (o) * (80) + 32];
    __asm__ volatile("ee.vld.128.ip q2, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &pw1_weight[(b) * (24320) + (o) * (80) + 48];
    __asm__ volatile("ee.vld.128.ip q3, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &pw1_weight[(b) * (24320) + (o) * (80) + 64];
    __asm__ volatile("ee.vld.128.ip q4, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  for (int_fast32_t to = 0; to < 4; to++) {
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(2 * to) * (80)];
    __asm__ volatile("ee.vld.128.ip q5, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(2 * to) * (80) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q6, %0, 0, q0, q5" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(2 * to) * (80) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q5, %0, 0, q1, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(2 * to) * (80) + 48];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q6, %0, 0, q2, q5" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(2 * to) * (80) + 64];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q5, %0, 0, q3, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(1 + 2 * to) * (80)];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q6, %0, 0, q4, q5" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    float dot_f32;
    int32_t dot_r;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r)));
    dot_f32 = (float)(dot_r);
    float out_v;
    out_v = dot_f32 * x_scale[2 * to] * ws_o;
    out_v += b_o;
    e[o * 8 + 2 * to] = out_v;
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(1 + 2 * to) * (80) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q5, %0, 0, q0, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(1 + 2 * to) * (80) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q6, %0, 0, q1, q5" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(1 + 2 * to) * (80) + 48];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q5, %0, 0, q2, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(1 + 2 * to) * (80) + 64];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q6, %0, 0, q3, q5" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    __asm__ volatile("ee.vmulas.s8.accx q4, q6");
    float dot_f32_1;
    int32_t dot_r_1;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r_1)));
    dot_f32_1 = (float)(dot_r_1);
    float out_v_1;
    out_v_1 = dot_f32_1 * x_scale[1 + 2 * to] * ws_o;
    out_v_1 += b_o;
    e[o * 8 + 1 + 2 * to] = out_v_1;
  }
}
}

// dec_lin3(
//     pw2_weight : i8[5, 76, 304] @DRAM,
//     pw2_weight_scale : f32[5, 76] @DRAM,
//     pw2_bias : f32[5, 76] @DRAM,
//     gamma : f32[5] @DRAM,
//     h : f32[76, 8] @DRAM,
//     b : index,
//     dw_win : f32[76, 14] @DRAM,
//     e : f32[304, 8] @DRAM
// )
static void dec_lin3( void *ctxt, const int8_t* pw2_weight, const float* pw2_weight_scale, const float* pw2_bias, const float* gamma, float* h, int_fast32_t b, const float* dw_win, const float* e ) {
EXO_ASSUME(0 <= b);
EXO_ASSUME(b < 5);
float gamma_b;
static int8_t __attribute__((aligned(16))) x_i8[8 * 304];
static float __attribute__((aligned(16))) x_scale[8];
static float __attribute__((aligned(16))) amax[8];
static float __attribute__((aligned(16))) inv_scale[8];
float amax_r_0;
float amax_r_1;
float amax_r_2;
float amax_r_3;
float amax_r_4;
float amax_r_5;
float amax_r_6;
float amax_r_7;
amax_r_0 = amax[0];
amax_r_1 = amax[1];
amax_r_2 = amax[2];
amax_r_3 = amax[3];
amax_r_4 = amax[4];
amax_r_5 = amax[5];
amax_r_6 = amax[6];
amax_r_7 = amax[7];
amax_r_0 = 0.0f;
amax_r_1 = 0.0f;
amax_r_2 = 0.0f;
amax_r_3 = 0.0f;
amax_r_4 = 0.0f;
amax_r_5 = 0.0f;
amax_r_6 = 0.0f;
amax_r_7 = 0.0f;
for (int_fast32_t c = 0; c < 304; c++) {
  float ax;
  ax = fabsf((float)(e[c * 8]));
  amax_r_0 = _select_float((float)amax_r_0, (float)ax, (float)ax, (float)amax_r_0);
  float ax_1;
  ax_1 = fabsf((float)(e[c * 8 + 1]));
  amax_r_1 = _select_float((float)amax_r_1, (float)ax_1, (float)ax_1, (float)amax_r_1);
  float ax_2;
  ax_2 = fabsf((float)(e[c * 8 + 2]));
  amax_r_2 = _select_float((float)amax_r_2, (float)ax_2, (float)ax_2, (float)amax_r_2);
  float ax_3;
  ax_3 = fabsf((float)(e[c * 8 + 3]));
  amax_r_3 = _select_float((float)amax_r_3, (float)ax_3, (float)ax_3, (float)amax_r_3);
  float ax_4;
  ax_4 = fabsf((float)(e[c * 8 + 4]));
  amax_r_4 = _select_float((float)amax_r_4, (float)ax_4, (float)ax_4, (float)amax_r_4);
  float ax_5;
  ax_5 = fabsf((float)(e[c * 8 + 5]));
  amax_r_5 = _select_float((float)amax_r_5, (float)ax_5, (float)ax_5, (float)amax_r_5);
  float ax_6;
  ax_6 = fabsf((float)(e[c * 8 + 6]));
  amax_r_6 = _select_float((float)amax_r_6, (float)ax_6, (float)ax_6, (float)amax_r_6);
  float ax_7;
  ax_7 = fabsf((float)(e[c * 8 + 7]));
  amax_r_7 = _select_float((float)amax_r_7, (float)ax_7, (float)ax_7, (float)amax_r_7);
}
amax[0] = amax_r_0;
amax[1] = amax_r_1;
amax[2] = amax_r_2;
amax[3] = amax_r_3;
amax[4] = amax_r_4;
amax[5] = amax_r_5;
amax[6] = amax_r_6;
amax[7] = amax_r_7;
for (int_fast32_t t = 0; t < 8; t++) {
  inv_scale[t] = _select_float((float)0.0f, (float)amax[t], (float)127.0f / amax[t], (float)0.0f);
  x_scale[t] = amax[t] / 127.0f;
}
for (int_fast32_t to_q = 0; to_q < 2; to_q++) {
  float is_r_0;
  float is_r_1;
  float is_r_2;
  float is_r_3;
  is_r_0 = inv_scale[4 * to_q];
  is_r_1 = inv_scale[1 + 4 * to_q];
  is_r_2 = inv_scale[2 + 4 * to_q];
  is_r_3 = inv_scale[3 + 4 * to_q];
  for (int_fast32_t c = 0; c < 304; c++) {
    int32_t q;
    q = (int32_t)(_lrintf((float)(e[c * 8 + 4 * to_q] * is_r_0)));
    x_i8[4 * to_q * 304 + c] = (int8_t)(_clamps((int32_t)(q)));
    int32_t q_1;
    q_1 = (int32_t)(_lrintf((float)(e[c * 8 + 1 + 4 * to_q] * is_r_1)));
    x_i8[(1 + 4 * to_q) * 304 + c] = (int8_t)(_clamps((int32_t)(q_1)));
    int32_t q_2;
    q_2 = (int32_t)(_lrintf((float)(e[c * 8 + 2 + 4 * to_q] * is_r_2)));
    x_i8[(2 + 4 * to_q) * 304 + c] = (int8_t)(_clamps((int32_t)(q_2)));
    int32_t q_3;
    q_3 = (int32_t)(_lrintf((float)(e[c * 8 + 3 + 4 * to_q] * is_r_3)));
    x_i8[(3 + 4 * to_q) * 304 + c] = (int8_t)(_clamps((int32_t)(q_3)));
  }
}
gamma_b = gamma[b];
for (int_fast32_t o = 0; o < 76; o++) {
  static int32_t __attribute__((aligned(16))) dot_i32[8];
  {
    const int8_t *src_ptr = &pw2_weight[(b) * (23104) + (o) * (304)];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &pw2_weight[(b) * (23104) + (o) * (304) + 16];
    __asm__ volatile("ee.vld.128.ip q1, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &pw2_weight[(b) * (23104) + (o) * (304) + 32];
    __asm__ volatile("ee.vld.128.ip q2, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &pw2_weight[(b) * (23104) + (o) * (304) + 48];
    __asm__ volatile("ee.vld.128.ip q3, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &pw2_weight[(b) * (23104) + (o) * (304) + 64];
    __asm__ volatile("ee.vld.128.ip q4, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &pw2_weight[(b) * (23104) + (o) * (304) + 80];
    __asm__ volatile("ee.vld.128.ip q5, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &pw2_weight[(b) * (23104) + (o) * (304) + 96];
    __asm__ volatile("ee.vld.128.ip q6, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  for (int_fast32_t t = 0; t < 8; t++) {
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(t) * (304)];
    __asm__ volatile("ee.vld.128.ip q7, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(t) * (304) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q0, q7" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(t) * (304) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q1, q7" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(t) * (304) + 48];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q2, q7" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(t) * (304) + 64];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q3, q7" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(t) * (304) + 80];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q4, q7" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(t) * (304) + 96];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q5, q7" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    __asm__ volatile("ee.vmulas.s8.accx q6, q7");
    int32_t dot_r;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r)));
    dot_i32[t] = dot_r;
  }
  {
    const int8_t *src_ptr = &pw2_weight[(b) * (23104) + (o) * (304) + 112];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &pw2_weight[(b) * (23104) + (o) * (304) + 128];
    __asm__ volatile("ee.vld.128.ip q1, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &pw2_weight[(b) * (23104) + (o) * (304) + 144];
    __asm__ volatile("ee.vld.128.ip q2, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &pw2_weight[(b) * (23104) + (o) * (304) + 160];
    __asm__ volatile("ee.vld.128.ip q3, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &pw2_weight[(b) * (23104) + (o) * (304) + 176];
    __asm__ volatile("ee.vld.128.ip q4, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &pw2_weight[(b) * (23104) + (o) * (304) + 192];
    __asm__ volatile("ee.vld.128.ip q5, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &pw2_weight[(b) * (23104) + (o) * (304) + 208];
    __asm__ volatile("ee.vld.128.ip q6, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  for (int_fast32_t t = 0; t < 8; t++) {
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(t) * (304) + 112];
    __asm__ volatile("ee.vld.128.ip q7, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(t) * (304) + 128];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q0, q7" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(t) * (304) + 144];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q1, q7" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(t) * (304) + 160];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q2, q7" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(t) * (304) + 176];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q3, q7" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(t) * (304) + 192];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q4, q7" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(t) * (304) + 208];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q5, q7" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    __asm__ volatile("ee.vmulas.s8.accx q6, q7");
    int32_t dot_r;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r)));
    dot_i32[t] += dot_r;
  }
  float ws_o;
  ws_o = pw2_weight_scale[b * 76 + o];
  float b_o;
  b_o = pw2_bias[b * 76 + o];
  {
    const int8_t *src_ptr = &pw2_weight[(b) * (23104) + (o) * (304) + 224];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &pw2_weight[(b) * (23104) + (o) * (304) + 240];
    __asm__ volatile("ee.vld.128.ip q1, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &pw2_weight[(b) * (23104) + (o) * (304) + 256];
    __asm__ volatile("ee.vld.128.ip q2, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &pw2_weight[(b) * (23104) + (o) * (304) + 272];
    __asm__ volatile("ee.vld.128.ip q3, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &pw2_weight[(b) * (23104) + (o) * (304) + 288];
    __asm__ volatile("ee.vld.128.ip q4, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  for (int_fast32_t t = 0; t < 8; t++) {
    float y_0_0;
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(t) * (304) + 224];
    __asm__ volatile("ee.vld.128.ip q5, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(t) * (304) + 240];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q6, %0, 0, q0, q5" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(t) * (304) + 256];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q5, %0, 0, q1, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(t) * (304) + 272];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q6, %0, 0, q2, q5" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(t) * (304) + 288];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q5, %0, 0, q3, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    __asm__ volatile("ee.vmulas.s8.accx q4, q5");
    int32_t dot_r;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r)));
    dot_i32[t] += dot_r;
    float dot_f32;
    dot_f32 = (float)(dot_i32[t]);
    y_0_0 = dot_f32 * x_scale[t] * ws_o;
    y_0_0 += b_o;
    float h_v;
    h_v = dw_win[o * 14 + 3 + t];
    h_v += gamma_b * y_0_0;
    h[o * 8 + t] = h_v;
  }
}
}

// dec_lin4(
//     hdown_weight : i8[48, 80] @DRAM,
//     hdown_weight_scale : f32[48] @DRAM,
//     hdown_bias : f32[48] @DRAM,
//     h : f32[76, 8] @DRAM,
//     hr : f32[48, 8] @DRAM
// )
static void dec_lin4( void *ctxt, const int8_t* hdown_weight, const float* hdown_weight_scale, const float* hdown_bias, const float* h, float* hr ) {
static int8_t __attribute__((aligned(16))) x_i8[8 * 80];
static float __attribute__((aligned(16))) x_scale[8];
static float __attribute__((aligned(16))) amax[8];
static float __attribute__((aligned(16))) inv_scale[8];
float amax_r_0;
float amax_r_1;
float amax_r_2;
float amax_r_3;
float amax_r_4;
float amax_r_5;
float amax_r_6;
float amax_r_7;
amax_r_0 = amax[0];
amax_r_1 = amax[1];
amax_r_2 = amax[2];
amax_r_3 = amax[3];
amax_r_4 = amax[4];
amax_r_5 = amax[5];
amax_r_6 = amax[6];
amax_r_7 = amax[7];
amax_r_0 = 0.0f;
amax_r_1 = 0.0f;
amax_r_2 = 0.0f;
amax_r_3 = 0.0f;
amax_r_4 = 0.0f;
amax_r_5 = 0.0f;
amax_r_6 = 0.0f;
amax_r_7 = 0.0f;
for (int_fast32_t c = 0; c < 76; c++) {
  float ax;
  ax = fabsf((float)(h[c * 8]));
  amax_r_0 = _select_float((float)amax_r_0, (float)ax, (float)ax, (float)amax_r_0);
  float ax_1;
  ax_1 = fabsf((float)(h[c * 8 + 1]));
  amax_r_1 = _select_float((float)amax_r_1, (float)ax_1, (float)ax_1, (float)amax_r_1);
  float ax_2;
  ax_2 = fabsf((float)(h[c * 8 + 2]));
  amax_r_2 = _select_float((float)amax_r_2, (float)ax_2, (float)ax_2, (float)amax_r_2);
  float ax_3;
  ax_3 = fabsf((float)(h[c * 8 + 3]));
  amax_r_3 = _select_float((float)amax_r_3, (float)ax_3, (float)ax_3, (float)amax_r_3);
  float ax_4;
  ax_4 = fabsf((float)(h[c * 8 + 4]));
  amax_r_4 = _select_float((float)amax_r_4, (float)ax_4, (float)ax_4, (float)amax_r_4);
  float ax_5;
  ax_5 = fabsf((float)(h[c * 8 + 5]));
  amax_r_5 = _select_float((float)amax_r_5, (float)ax_5, (float)ax_5, (float)amax_r_5);
  float ax_6;
  ax_6 = fabsf((float)(h[c * 8 + 6]));
  amax_r_6 = _select_float((float)amax_r_6, (float)ax_6, (float)ax_6, (float)amax_r_6);
  float ax_7;
  ax_7 = fabsf((float)(h[c * 8 + 7]));
  amax_r_7 = _select_float((float)amax_r_7, (float)ax_7, (float)ax_7, (float)amax_r_7);
}
amax[0] = amax_r_0;
amax[1] = amax_r_1;
amax[2] = amax_r_2;
amax[3] = amax_r_3;
amax[4] = amax_r_4;
amax[5] = amax_r_5;
amax[6] = amax_r_6;
amax[7] = amax_r_7;
for (int_fast32_t t = 0; t < 8; t++) {
  inv_scale[t] = _select_float((float)0.0f, (float)amax[t], (float)127.0f / amax[t], (float)0.0f);
  x_scale[t] = amax[t] / 127.0f;
}
for (int_fast32_t to_q = 0; to_q < 2; to_q++) {
  float is_r_0;
  float is_r_1;
  float is_r_2;
  float is_r_3;
  is_r_0 = inv_scale[4 * to_q];
  is_r_1 = inv_scale[1 + 4 * to_q];
  is_r_2 = inv_scale[2 + 4 * to_q];
  is_r_3 = inv_scale[3 + 4 * to_q];
  for (int_fast32_t c = 0; c < 76; c++) {
    int32_t q;
    q = (int32_t)(_lrintf((float)(h[c * 8 + 4 * to_q] * is_r_0)));
    x_i8[4 * to_q * 80 + c] = (int8_t)(_clamps((int32_t)(q)));
    int32_t q_1;
    q_1 = (int32_t)(_lrintf((float)(h[c * 8 + 1 + 4 * to_q] * is_r_1)));
    x_i8[(1 + 4 * to_q) * 80 + c] = (int8_t)(_clamps((int32_t)(q_1)));
    int32_t q_2;
    q_2 = (int32_t)(_lrintf((float)(h[c * 8 + 2 + 4 * to_q] * is_r_2)));
    x_i8[(2 + 4 * to_q) * 80 + c] = (int8_t)(_clamps((int32_t)(q_2)));
    int32_t q_3;
    q_3 = (int32_t)(_lrintf((float)(h[c * 8 + 3 + 4 * to_q] * is_r_3)));
    x_i8[(3 + 4 * to_q) * 80 + c] = (int8_t)(_clamps((int32_t)(q_3)));
  }
  for (int_fast32_t c = 76; c < 80; c++) {
    x_i8[4 * to_q * 80 + c] = ((int8_t) 0);
  }
  for (int_fast32_t c = 76; c < 80; c++) {
    x_i8[(1 + 4 * to_q) * 80 + c] = ((int8_t) 0);
  }
  for (int_fast32_t c = 76; c < 80; c++) {
    x_i8[(2 + 4 * to_q) * 80 + c] = ((int8_t) 0);
  }
  for (int_fast32_t c = 76; c < 80; c++) {
    x_i8[(3 + 4 * to_q) * 80 + c] = ((int8_t) 0);
  }
}
for (int_fast32_t o = 0; o < 48; o++) {
  float ws_o;
  ws_o = hdown_weight_scale[o];
  float b_o;
  b_o = hdown_bias[o];
  {
    const int8_t *src_ptr = &hdown_weight[(o) * (80)];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &hdown_weight[(o) * (80) + 16];
    __asm__ volatile("ee.vld.128.ip q1, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &hdown_weight[(o) * (80) + 32];
    __asm__ volatile("ee.vld.128.ip q2, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &hdown_weight[(o) * (80) + 48];
    __asm__ volatile("ee.vld.128.ip q3, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &hdown_weight[(o) * (80) + 64];
    __asm__ volatile("ee.vld.128.ip q4, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  for (int_fast32_t to = 0; to < 4; to++) {
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(2 * to) * (80)];
    __asm__ volatile("ee.vld.128.ip q5, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(2 * to) * (80) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q6, %0, 0, q0, q5" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(2 * to) * (80) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q5, %0, 0, q1, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(2 * to) * (80) + 48];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q6, %0, 0, q2, q5" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(2 * to) * (80) + 64];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q5, %0, 0, q3, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(1 + 2 * to) * (80)];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q6, %0, 0, q4, q5" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    float dot_f32;
    int32_t dot_r;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r)));
    dot_f32 = (float)(dot_r);
    float out_v;
    out_v = dot_f32 * x_scale[2 * to] * ws_o;
    out_v += b_o;
    hr[o * 8 + 2 * to] = out_v;
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(1 + 2 * to) * (80) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q5, %0, 0, q0, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(1 + 2 * to) * (80) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q6, %0, 0, q1, q5" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(1 + 2 * to) * (80) + 48];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q5, %0, 0, q2, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(1 + 2 * to) * (80) + 64];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q6, %0, 0, q3, q5" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    __asm__ volatile("ee.vmulas.s8.accx q4, q6");
    float dot_f32_1;
    int32_t dot_r_1;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r_1)));
    dot_f32_1 = (float)(dot_r_1);
    float out_v_1;
    out_v_1 = dot_f32_1 * x_scale[1 + 2 * to] * ws_o;
    out_v_1 += b_o;
    hr[o * 8 + 1 + 2 * to] = out_v_1;
  }
}
}

// dec_lin5(
//     spec : f32[1539, 8] @DRAM,
//     hout_weight : i8[1539, 48] @DRAM,
//     hout_weight_scale : f32[1539] @DRAM,
//     hout_bias : f32[1539] @DRAM,
//     hr : f32[48, 8] @DRAM
// )
static void dec_lin5( void *ctxt, float* spec, const int8_t* hout_weight, const float* hout_weight_scale, const float* hout_bias, const float* hr ) {
static int8_t __attribute__((aligned(16))) x_i8[8 * 48];
static float __attribute__((aligned(16))) x_scale[8];
static float __attribute__((aligned(16))) amax[8];
static float __attribute__((aligned(16))) inv_scale[8];
float amax_r_0;
float amax_r_1;
float amax_r_2;
float amax_r_3;
float amax_r_4;
float amax_r_5;
float amax_r_6;
float amax_r_7;
amax_r_0 = amax[0];
amax_r_1 = amax[1];
amax_r_2 = amax[2];
amax_r_3 = amax[3];
amax_r_4 = amax[4];
amax_r_5 = amax[5];
amax_r_6 = amax[6];
amax_r_7 = amax[7];
amax_r_0 = 0.0f;
amax_r_1 = 0.0f;
amax_r_2 = 0.0f;
amax_r_3 = 0.0f;
amax_r_4 = 0.0f;
amax_r_5 = 0.0f;
amax_r_6 = 0.0f;
amax_r_7 = 0.0f;
for (int_fast32_t c = 0; c < 48; c++) {
  float ax;
  ax = fabsf((float)(hr[c * 8]));
  amax_r_0 = _select_float((float)amax_r_0, (float)ax, (float)ax, (float)amax_r_0);
  float ax_1;
  ax_1 = fabsf((float)(hr[c * 8 + 1]));
  amax_r_1 = _select_float((float)amax_r_1, (float)ax_1, (float)ax_1, (float)amax_r_1);
  float ax_2;
  ax_2 = fabsf((float)(hr[c * 8 + 2]));
  amax_r_2 = _select_float((float)amax_r_2, (float)ax_2, (float)ax_2, (float)amax_r_2);
  float ax_3;
  ax_3 = fabsf((float)(hr[c * 8 + 3]));
  amax_r_3 = _select_float((float)amax_r_3, (float)ax_3, (float)ax_3, (float)amax_r_3);
  float ax_4;
  ax_4 = fabsf((float)(hr[c * 8 + 4]));
  amax_r_4 = _select_float((float)amax_r_4, (float)ax_4, (float)ax_4, (float)amax_r_4);
  float ax_5;
  ax_5 = fabsf((float)(hr[c * 8 + 5]));
  amax_r_5 = _select_float((float)amax_r_5, (float)ax_5, (float)ax_5, (float)amax_r_5);
  float ax_6;
  ax_6 = fabsf((float)(hr[c * 8 + 6]));
  amax_r_6 = _select_float((float)amax_r_6, (float)ax_6, (float)ax_6, (float)amax_r_6);
  float ax_7;
  ax_7 = fabsf((float)(hr[c * 8 + 7]));
  amax_r_7 = _select_float((float)amax_r_7, (float)ax_7, (float)ax_7, (float)amax_r_7);
}
amax[0] = amax_r_0;
amax[1] = amax_r_1;
amax[2] = amax_r_2;
amax[3] = amax_r_3;
amax[4] = amax_r_4;
amax[5] = amax_r_5;
amax[6] = amax_r_6;
amax[7] = amax_r_7;
for (int_fast32_t t = 0; t < 8; t++) {
  inv_scale[t] = _select_float((float)0.0f, (float)amax[t], (float)127.0f / amax[t], (float)0.0f);
  x_scale[t] = amax[t] / 127.0f;
}
for (int_fast32_t to_q = 0; to_q < 2; to_q++) {
  float is_r_0;
  float is_r_1;
  float is_r_2;
  float is_r_3;
  is_r_0 = inv_scale[4 * to_q];
  is_r_1 = inv_scale[1 + 4 * to_q];
  is_r_2 = inv_scale[2 + 4 * to_q];
  is_r_3 = inv_scale[3 + 4 * to_q];
  for (int_fast32_t c = 0; c < 48; c++) {
    int32_t q;
    q = (int32_t)(_lrintf((float)(hr[c * 8 + 4 * to_q] * is_r_0)));
    x_i8[4 * to_q * 48 + c] = (int8_t)(_clamps((int32_t)(q)));
    int32_t q_1;
    q_1 = (int32_t)(_lrintf((float)(hr[c * 8 + 1 + 4 * to_q] * is_r_1)));
    x_i8[(1 + 4 * to_q) * 48 + c] = (int8_t)(_clamps((int32_t)(q_1)));
    int32_t q_2;
    q_2 = (int32_t)(_lrintf((float)(hr[c * 8 + 2 + 4 * to_q] * is_r_2)));
    x_i8[(2 + 4 * to_q) * 48 + c] = (int8_t)(_clamps((int32_t)(q_2)));
    int32_t q_3;
    q_3 = (int32_t)(_lrintf((float)(hr[c * 8 + 3 + 4 * to_q] * is_r_3)));
    x_i8[(3 + 4 * to_q) * 48 + c] = (int8_t)(_clamps((int32_t)(q_3)));
  }
}
for (int_fast32_t o = 0; o < 1539; o++) {
  float ws_o;
  ws_o = hout_weight_scale[o];
  float b_o;
  b_o = hout_bias[o];
  {
    const int8_t *src_ptr = &hout_weight[(o) * (48)];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &hout_weight[(o) * (48) + 16];
    __asm__ volatile("ee.vld.128.ip q1, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &hout_weight[(o) * (48) + 32];
    __asm__ volatile("ee.vld.128.ip q2, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  for (int_fast32_t to = 0; to < 4; to++) {
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(2 * to) * (48)];
    __asm__ volatile("ee.vld.128.ip q3, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(2 * to) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q4, %0, 0, q0, q3" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(2 * to) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q3, %0, 0, q1, q4" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(1 + 2 * to) * (48)];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q4, %0, 0, q2, q3" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    float dot_f32;
    int32_t dot_r;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r)));
    dot_f32 = (float)(dot_r);
    float out_v;
    out_v = dot_f32 * x_scale[2 * to] * ws_o;
    out_v += b_o;
    spec[o * 8 + 2 * to] = out_v;
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(1 + 2 * to) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q3, %0, 0, q0, q4" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(1 + 2 * to) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q4, %0, 0, q1, q3" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    __asm__ volatile("ee.vmulas.s8.accx q2, q4");
    float dot_f32_1;
    int32_t dot_r_1;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r_1)));
    dot_f32_1 = (float)(dot_r_1);
    float out_v_1;
    out_v_1 = dot_f32_1 * x_scale[1 + 2 * to] * ws_o;
    out_v_1 += b_o;
    spec[o * 8 + 1 + 2 * to] = out_v_1;
  }
}
}

// dur_cat0(
//     c1_cache : f32[3, 32, 2 * 2] @DRAM,
//     h : f32[32, 8] @DRAM,
//     b : index,
//     c1_win : f32[32, 12] @DRAM
// )
static void dur_cat0( void *ctxt, float* c1_cache, const float* h, int_fast32_t b, float* c1_win ) {
EXO_ASSUME(0 <= b);
EXO_ASSUME(b < 3);
for (int_fast32_t c = 0; c < 32; c++) {
  {
    const float *src_ptr = &c1_cache[(b) * (128) + (c) * 4];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}
  {
    float *dst_ptr = &c1_win[(c) * (12)];
    __asm__ volatile("ee.vst.128.ip q0, %1, 0" : "=m"(*(float (*)[4])dst_ptr) : "r"(dst_ptr));
}
  {
    const float *src_ptr = &h[(c) * 8];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}
  {
    float *dst_ptr = &c1_win[(c) * (12) + 4];
    __asm__ volatile("ee.vst.128.ip q0, %1, 0" : "=m"(*(float (*)[4])dst_ptr) : "r"(dst_ptr));
}
  {
    const float *src_ptr = &h[(c) * 8 + 4];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}
  {
    float *dst_ptr = &c1_win[(c) * (12) + 8];
    __asm__ volatile("ee.vst.128.ip q0, %1, 0" : "=m"(*(float (*)[4])dst_ptr) : "r"(dst_ptr));
}
  {
    const float *src_ptr = &c1_win[(c) * (12) + 8];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}
  {
    float *dst_ptr = &c1_cache[(b) * (128) + (c) * 4];
    __asm__ volatile("ee.vst.128.ip q0, %1, 0" : "=m"(*(float (*)[4])dst_ptr) : "r"(dst_ptr));
}
}
}

// dur_cat1(
//     c2_cache : f32[3, 32, 2 * 2] @DRAM,
//     b : index,
//     c2_win : f32[32, 12] @DRAM,
//     a : f32[32, 8] @DRAM
// )
static void dur_cat1( void *ctxt, float* c2_cache, int_fast32_t b, float* c2_win, const float* a ) {
EXO_ASSUME(0 <= b);
EXO_ASSUME(b < 3);
for (int_fast32_t c = 0; c < 32; c++) {
  {
    const float *src_ptr = &c2_cache[(b) * (128) + (c) * 4];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}
  {
    float *dst_ptr = &c2_win[(c) * (12)];
    __asm__ volatile("ee.vst.128.ip q0, %1, 0" : "=m"(*(float (*)[4])dst_ptr) : "r"(dst_ptr));
}
  {
    const float *src_ptr = &a[(c) * 8];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}
  {
    float *dst_ptr = &c2_win[(c) * (12) + 4];
    __asm__ volatile("ee.vst.128.ip q0, %1, 0" : "=m"(*(float (*)[4])dst_ptr) : "r"(dst_ptr));
}
  {
    const float *src_ptr = &a[(c) * 8 + 4];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}
  {
    float *dst_ptr = &c2_win[(c) * (12) + 8];
    __asm__ volatile("ee.vst.128.ip q0, %1, 0" : "=m"(*(float (*)[4])dst_ptr) : "r"(dst_ptr));
}
  {
    const float *src_ptr = &c2_win[(c) * (12) + 8];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}
  {
    float *dst_ptr = &c2_cache[(b) * (128) + (c) * 4];
    __asm__ volatile("ee.vst.128.ip q0, %1, 0" : "=m"(*(float (*)[4])dst_ptr) : "r"(dst_ptr));
}
}
}

// dur_conv0(
//     c1_weight : i8[3, 32, 5, 32] @DRAM,
//     c1_weight_scale : f32[3, 32] @DRAM,
//     c1_bias : f32[3, 32] @DRAM,
//     b : index,
//     c1_win : f32[32, 2 * 2 + 8] @DRAM,
//     a : f32[32, 8] @DRAM
// )
static void dur_conv0( void *ctxt, const int8_t* c1_weight, const float* c1_weight_scale, const float* c1_bias, int_fast32_t b, const float* c1_win, float* a ) {
EXO_ASSUME(0 <= b);
EXO_ASSUME(b < 3);
static int8_t __attribute__((aligned(16))) x_i8[12 * 32];
static float __attribute__((aligned(16))) x_scale[12];
static float __attribute__((aligned(16))) amax[12];
static float __attribute__((aligned(16))) inv_scale[12];
for (int_fast32_t to_a = 0; to_a < 2; to_a++) {
  float amax_r_0;
  float amax_r_1;
  float amax_r_2;
  float amax_r_3;
  float amax_r_4;
  float amax_r_5;
  amax_r_0 = amax[6 * to_a];
  amax_r_1 = amax[1 + 6 * to_a];
  amax_r_2 = amax[2 + 6 * to_a];
  amax_r_3 = amax[3 + 6 * to_a];
  amax_r_4 = amax[4 + 6 * to_a];
  amax_r_5 = amax[5 + 6 * to_a];
  amax_r_0 = 0.0f;
  amax_r_1 = 0.0f;
  amax_r_2 = 0.0f;
  amax_r_3 = 0.0f;
  amax_r_4 = 0.0f;
  amax_r_5 = 0.0f;
  for (int_fast32_t c = 0; c < 32; c++) {
    float ax;
    ax = fabsf((float)(c1_win[c * 12 + 6 * to_a]));
    amax_r_0 = _select_float((float)amax_r_0, (float)ax, (float)ax, (float)amax_r_0);
    float ax_1;
    ax_1 = fabsf((float)(c1_win[c * 12 + 1 + 6 * to_a]));
    amax_r_1 = _select_float((float)amax_r_1, (float)ax_1, (float)ax_1, (float)amax_r_1);
    float ax_2;
    ax_2 = fabsf((float)(c1_win[c * 12 + 2 + 6 * to_a]));
    amax_r_2 = _select_float((float)amax_r_2, (float)ax_2, (float)ax_2, (float)amax_r_2);
    float ax_3;
    ax_3 = fabsf((float)(c1_win[c * 12 + 3 + 6 * to_a]));
    amax_r_3 = _select_float((float)amax_r_3, (float)ax_3, (float)ax_3, (float)amax_r_3);
    float ax_4;
    ax_4 = fabsf((float)(c1_win[c * 12 + 4 + 6 * to_a]));
    amax_r_4 = _select_float((float)amax_r_4, (float)ax_4, (float)ax_4, (float)amax_r_4);
    float ax_5;
    ax_5 = fabsf((float)(c1_win[c * 12 + 5 + 6 * to_a]));
    amax_r_5 = _select_float((float)amax_r_5, (float)ax_5, (float)ax_5, (float)amax_r_5);
  }
  amax[6 * to_a] = amax_r_0;
  amax[1 + 6 * to_a] = amax_r_1;
  amax[2 + 6 * to_a] = amax_r_2;
  amax[3 + 6 * to_a] = amax_r_3;
  amax[4 + 6 * to_a] = amax_r_4;
  amax[5 + 6 * to_a] = amax_r_5;
}
for (int_fast32_t t = 0; t < 12; t++) {
  inv_scale[t] = _select_float((float)0.0f, (float)amax[t], (float)127.0f / amax[t], (float)0.0f);
  x_scale[t] = amax[t] / 127.0f;
}
for (int_fast32_t to_q = 0; to_q < 3; to_q++) {
  float is_r_0;
  float is_r_1;
  float is_r_2;
  float is_r_3;
  is_r_0 = inv_scale[4 * to_q];
  is_r_1 = inv_scale[1 + 4 * to_q];
  is_r_2 = inv_scale[2 + 4 * to_q];
  is_r_3 = inv_scale[3 + 4 * to_q];
  for (int_fast32_t c = 0; c < 32; c++) {
    int32_t q;
    q = (int32_t)(_lrintf((float)(c1_win[c * 12 + 4 * to_q] * is_r_0)));
    x_i8[4 * to_q * 32 + c] = (int8_t)(_clamps((int32_t)(q)));
    int32_t q_1;
    q_1 = (int32_t)(_lrintf((float)(c1_win[c * 12 + 1 + 4 * to_q] * is_r_1)));
    x_i8[(1 + 4 * to_q) * 32 + c] = (int8_t)(_clamps((int32_t)(q_1)));
    int32_t q_2;
    q_2 = (int32_t)(_lrintf((float)(c1_win[c * 12 + 2 + 4 * to_q] * is_r_2)));
    x_i8[(2 + 4 * to_q) * 32 + c] = (int8_t)(_clamps((int32_t)(q_2)));
    int32_t q_3;
    q_3 = (int32_t)(_lrintf((float)(c1_win[c * 12 + 3 + 4 * to_q] * is_r_3)));
    x_i8[(3 + 4 * to_q) * 32 + c] = (int8_t)(_clamps((int32_t)(q_3)));
  }
}
for (int_fast32_t o = 0; o < 32; o++) {
  static float __attribute__((aligned(16))) acc[8];
  {
    const int8_t *src_ptr = &c1_weight[(b) * (5120) + (o) * (160)];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c1_weight[(b) * (5120) + (o) * (160) + 16];
    __asm__ volatile("ee.vld.128.ip q1, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c1_weight[(b) * (5120) + (o) * (160) + 32];
    __asm__ volatile("ee.vld.128.ip q2, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c1_weight[(b) * (5120) + (o) * (160) + 32 + 16];
    __asm__ volatile("ee.vld.128.ip q3, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  for (int_fast32_t t = 0; t < 8; t++) {
    float a_t;
    a_t = 0.0f;
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(t) * (32)];
    __asm__ volatile("ee.vld.128.ip q4, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(t) * (32) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q5, %0, 0, q0, q4" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(1 + t) * (32)];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q4, %0, 0, q1, q5" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    float dot_f32;
    int32_t dot_r;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r)));
    dot_f32 = (float)(dot_r);
    a_t += dot_f32 * x_scale[t];
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(1 + t) * (32) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q5, %0, 0, q2, q4" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    __asm__ volatile("ee.vmulas.s8.accx q3, q5");
    float dot_f32_1;
    int32_t dot_r_1;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r_1)));
    dot_f32_1 = (float)(dot_r_1);
    a_t += dot_f32_1 * x_scale[1 + t];
    acc[t] = a_t;
  }
  {
    const int8_t *src_ptr = &c1_weight[(b) * (5120) + (o) * (160) + (2) * (32)];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c1_weight[(b) * (5120) + (o) * (160) + (2) * (32) + 16];
    __asm__ volatile("ee.vld.128.ip q1, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c1_weight[(b) * (5120) + (o) * (160) + (3) * (32)];
    __asm__ volatile("ee.vld.128.ip q2, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c1_weight[(b) * (5120) + (o) * (160) + (3) * (32) + 16];
    __asm__ volatile("ee.vld.128.ip q3, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  for (int_fast32_t t = 0; t < 8; t++) {
    float a_t;
    a_t = acc[t];
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(2 + t) * (32)];
    __asm__ volatile("ee.vld.128.ip q4, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(2 + t) * (32) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q5, %0, 0, q0, q4" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(3 + t) * (32)];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q4, %0, 0, q1, q5" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    float dot_f32;
    int32_t dot_r;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r)));
    dot_f32 = (float)(dot_r);
    a_t += dot_f32 * x_scale[2 + t];
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(3 + t) * (32) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q5, %0, 0, q2, q4" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    __asm__ volatile("ee.vmulas.s8.accx q3, q5");
    float dot_f32_1;
    int32_t dot_r_1;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r_1)));
    dot_f32_1 = (float)(dot_r_1);
    a_t += dot_f32_1 * x_scale[3 + t];
    acc[t] = a_t;
  }
  float ws_o;
  ws_o = c1_weight_scale[b * 32 + o];
  float b_o;
  b_o = c1_bias[b * 32 + o];
  {
    const int8_t *src_ptr = &c1_weight[(b) * (5120) + (o) * (160) + (4) * (32)];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c1_weight[(b) * (5120) + (o) * (160) + (4) * (32) + 16];
    __asm__ volatile("ee.vld.128.ip q1, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  for (int_fast32_t to = 0; to < 4; to++) {
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(4 + 2 * to) * (32)];
    __asm__ volatile("ee.vld.128.ip q2, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(4 + 2 * to) * (32) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q3, %0, 0, q0, q2" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(5 + 2 * to) * (32)];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q2, %0, 0, q1, q3" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    float dot_f32;
    int32_t dot_r;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r)));
    dot_f32 = (float)(dot_r);
    acc[2 * to] += dot_f32 * x_scale[4 + 2 * to];
    float out_v;
    out_v = acc[2 * to] * ws_o;
    out_v += b_o;
    out_v = _select_float((float)out_v, (float)0.0f, (float)0.0f, (float)out_v);
    a[o * 8 + 2 * to] = out_v;
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(5 + 2 * to) * (32) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q3, %0, 0, q0, q2" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    __asm__ volatile("ee.vmulas.s8.accx q1, q3");
    float dot_f32_1;
    int32_t dot_r_1;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r_1)));
    dot_f32_1 = (float)(dot_r_1);
    acc[1 + 2 * to] += dot_f32_1 * x_scale[5 + 2 * to];
    float out_v_1;
    out_v_1 = acc[1 + 2 * to] * ws_o;
    out_v_1 += b_o;
    out_v_1 = _select_float((float)out_v_1, (float)0.0f, (float)0.0f, (float)out_v_1);
    a[o * 8 + 1 + 2 * to] = out_v_1;
  }
}
}

// dur_conv1(
//     c2_weight : i8[3, 32, 5, 32] @DRAM,
//     c2_weight_scale : f32[3, 32] @DRAM,
//     c2_bias : f32[3, 32] @DRAM,
//     b : index,
//     c2_win : f32[32, 12] @DRAM,
//     y : f32[32, 8] @DRAM
// )
static void dur_conv1( void *ctxt, const int8_t* c2_weight, const float* c2_weight_scale, const float* c2_bias, int_fast32_t b, const float* c2_win, float* y ) {
EXO_ASSUME(0 <= b);
EXO_ASSUME(b < 3);
static int8_t __attribute__((aligned(16))) x_i8[12 * 32];
static float __attribute__((aligned(16))) x_scale[12];
static float __attribute__((aligned(16))) amax[12];
static float __attribute__((aligned(16))) inv_scale[12];
for (int_fast32_t to_a = 0; to_a < 2; to_a++) {
  float amax_r_0;
  float amax_r_1;
  float amax_r_2;
  float amax_r_3;
  float amax_r_4;
  float amax_r_5;
  amax_r_0 = amax[6 * to_a];
  amax_r_1 = amax[1 + 6 * to_a];
  amax_r_2 = amax[2 + 6 * to_a];
  amax_r_3 = amax[3 + 6 * to_a];
  amax_r_4 = amax[4 + 6 * to_a];
  amax_r_5 = amax[5 + 6 * to_a];
  amax_r_0 = 0.0f;
  amax_r_1 = 0.0f;
  amax_r_2 = 0.0f;
  amax_r_3 = 0.0f;
  amax_r_4 = 0.0f;
  amax_r_5 = 0.0f;
  for (int_fast32_t c = 0; c < 32; c++) {
    float ax;
    ax = fabsf((float)(c2_win[c * 12 + 6 * to_a]));
    amax_r_0 = _select_float((float)amax_r_0, (float)ax, (float)ax, (float)amax_r_0);
    float ax_1;
    ax_1 = fabsf((float)(c2_win[c * 12 + 1 + 6 * to_a]));
    amax_r_1 = _select_float((float)amax_r_1, (float)ax_1, (float)ax_1, (float)amax_r_1);
    float ax_2;
    ax_2 = fabsf((float)(c2_win[c * 12 + 2 + 6 * to_a]));
    amax_r_2 = _select_float((float)amax_r_2, (float)ax_2, (float)ax_2, (float)amax_r_2);
    float ax_3;
    ax_3 = fabsf((float)(c2_win[c * 12 + 3 + 6 * to_a]));
    amax_r_3 = _select_float((float)amax_r_3, (float)ax_3, (float)ax_3, (float)amax_r_3);
    float ax_4;
    ax_4 = fabsf((float)(c2_win[c * 12 + 4 + 6 * to_a]));
    amax_r_4 = _select_float((float)amax_r_4, (float)ax_4, (float)ax_4, (float)amax_r_4);
    float ax_5;
    ax_5 = fabsf((float)(c2_win[c * 12 + 5 + 6 * to_a]));
    amax_r_5 = _select_float((float)amax_r_5, (float)ax_5, (float)ax_5, (float)amax_r_5);
  }
  amax[6 * to_a] = amax_r_0;
  amax[1 + 6 * to_a] = amax_r_1;
  amax[2 + 6 * to_a] = amax_r_2;
  amax[3 + 6 * to_a] = amax_r_3;
  amax[4 + 6 * to_a] = amax_r_4;
  amax[5 + 6 * to_a] = amax_r_5;
}
for (int_fast32_t t = 0; t < 12; t++) {
  inv_scale[t] = _select_float((float)0.0f, (float)amax[t], (float)127.0f / amax[t], (float)0.0f);
  x_scale[t] = amax[t] / 127.0f;
}
for (int_fast32_t to_q = 0; to_q < 3; to_q++) {
  float is_r_0;
  float is_r_1;
  float is_r_2;
  float is_r_3;
  is_r_0 = inv_scale[4 * to_q];
  is_r_1 = inv_scale[1 + 4 * to_q];
  is_r_2 = inv_scale[2 + 4 * to_q];
  is_r_3 = inv_scale[3 + 4 * to_q];
  for (int_fast32_t c = 0; c < 32; c++) {
    int32_t q;
    q = (int32_t)(_lrintf((float)(c2_win[c * 12 + 4 * to_q] * is_r_0)));
    x_i8[4 * to_q * 32 + c] = (int8_t)(_clamps((int32_t)(q)));
    int32_t q_1;
    q_1 = (int32_t)(_lrintf((float)(c2_win[c * 12 + 1 + 4 * to_q] * is_r_1)));
    x_i8[(1 + 4 * to_q) * 32 + c] = (int8_t)(_clamps((int32_t)(q_1)));
    int32_t q_2;
    q_2 = (int32_t)(_lrintf((float)(c2_win[c * 12 + 2 + 4 * to_q] * is_r_2)));
    x_i8[(2 + 4 * to_q) * 32 + c] = (int8_t)(_clamps((int32_t)(q_2)));
    int32_t q_3;
    q_3 = (int32_t)(_lrintf((float)(c2_win[c * 12 + 3 + 4 * to_q] * is_r_3)));
    x_i8[(3 + 4 * to_q) * 32 + c] = (int8_t)(_clamps((int32_t)(q_3)));
  }
}
for (int_fast32_t o = 0; o < 32; o++) {
  static float __attribute__((aligned(16))) acc[8];
  {
    const int8_t *src_ptr = &c2_weight[(b) * (5120) + (o) * (160)];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c2_weight[(b) * (5120) + (o) * (160) + 16];
    __asm__ volatile("ee.vld.128.ip q1, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c2_weight[(b) * (5120) + (o) * (160) + 32];
    __asm__ volatile("ee.vld.128.ip q2, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c2_weight[(b) * (5120) + (o) * (160) + 32 + 16];
    __asm__ volatile("ee.vld.128.ip q3, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  for (int_fast32_t t = 0; t < 8; t++) {
    float a_t;
    a_t = 0.0f;
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(t) * (32)];
    __asm__ volatile("ee.vld.128.ip q4, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(t) * (32) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q5, %0, 0, q0, q4" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(1 + t) * (32)];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q4, %0, 0, q1, q5" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    float dot_f32;
    int32_t dot_r;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r)));
    dot_f32 = (float)(dot_r);
    a_t += dot_f32 * x_scale[t];
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(1 + t) * (32) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q5, %0, 0, q2, q4" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    __asm__ volatile("ee.vmulas.s8.accx q3, q5");
    float dot_f32_1;
    int32_t dot_r_1;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r_1)));
    dot_f32_1 = (float)(dot_r_1);
    a_t += dot_f32_1 * x_scale[1 + t];
    acc[t] = a_t;
  }
  {
    const int8_t *src_ptr = &c2_weight[(b) * (5120) + (o) * (160) + (2) * (32)];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c2_weight[(b) * (5120) + (o) * (160) + (2) * (32) + 16];
    __asm__ volatile("ee.vld.128.ip q1, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c2_weight[(b) * (5120) + (o) * (160) + (3) * (32)];
    __asm__ volatile("ee.vld.128.ip q2, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c2_weight[(b) * (5120) + (o) * (160) + (3) * (32) + 16];
    __asm__ volatile("ee.vld.128.ip q3, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  for (int_fast32_t t = 0; t < 8; t++) {
    float a_t;
    a_t = acc[t];
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(2 + t) * (32)];
    __asm__ volatile("ee.vld.128.ip q4, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(2 + t) * (32) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q5, %0, 0, q0, q4" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(3 + t) * (32)];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q4, %0, 0, q1, q5" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    float dot_f32;
    int32_t dot_r;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r)));
    dot_f32 = (float)(dot_r);
    a_t += dot_f32 * x_scale[2 + t];
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(3 + t) * (32) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q5, %0, 0, q2, q4" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    __asm__ volatile("ee.vmulas.s8.accx q3, q5");
    float dot_f32_1;
    int32_t dot_r_1;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r_1)));
    dot_f32_1 = (float)(dot_r_1);
    a_t += dot_f32_1 * x_scale[3 + t];
    acc[t] = a_t;
  }
  float ws_o;
  ws_o = c2_weight_scale[b * 32 + o];
  float b_o;
  b_o = c2_bias[b * 32 + o];
  {
    const int8_t *src_ptr = &c2_weight[(b) * (5120) + (o) * (160) + (4) * (32)];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c2_weight[(b) * (5120) + (o) * (160) + (4) * (32) + 16];
    __asm__ volatile("ee.vld.128.ip q1, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  for (int_fast32_t to = 0; to < 4; to++) {
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(4 + 2 * to) * (32)];
    __asm__ volatile("ee.vld.128.ip q2, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(4 + 2 * to) * (32) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q3, %0, 0, q0, q2" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(5 + 2 * to) * (32)];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q2, %0, 0, q1, q3" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    float dot_f32;
    int32_t dot_r;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r)));
    dot_f32 = (float)(dot_r);
    acc[2 * to] += dot_f32 * x_scale[4 + 2 * to];
    float out_v;
    out_v = acc[2 * to] * ws_o;
    out_v += b_o;
    y[o * 8 + 2 * to] = out_v;
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(5 + 2 * to) * (32) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q3, %0, 0, q0, q2" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    __asm__ volatile("ee.vmulas.s8.accx q1, q3");
    float dot_f32_1;
    int32_t dot_r_1;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r_1)));
    dot_f32_1 = (float)(dot_r_1);
    acc[1 + 2 * to] += dot_f32_1 * x_scale[5 + 2 * to];
    float out_v_1;
    out_v_1 = acc[1 + 2 * to] * ws_o;
    out_v_1 += b_o;
    y[o * 8 + 1 + 2 * to] = out_v_1;
  }
}
}

// dur_cp0(
//     x : f32[32, 8] @DRAM,
//     h : f32[32, 8] @DRAM
// )
static void dur_cp0( void *ctxt, const float* x, float* h ) {
for (int_fast32_t c = 0; c < 32; c++) {
  {
    const float *src_ptr = &x[(c) * 8];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}
  {
    float *dst_ptr = &h[(c) * 8];
    __asm__ volatile("ee.vst.128.ip q0, %1, 0" : "=m"(*(float (*)[4])dst_ptr) : "r"(dst_ptr));
}
  {
    const float *src_ptr = &x[(c) * 8 + 4];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}
  {
    float *dst_ptr = &h[(c) * 8 + 4];
    __asm__ volatile("ee.vst.128.ip q0, %1, 0" : "=m"(*(float (*)[4])dst_ptr) : "r"(dst_ptr));
}
}
}

// dur_lin0(
//     proj_weight : i8[1, 32] @DRAM,
//     proj_weight_scale : f32[1] @DRAM,
//     proj_bias : f32[1] @DRAM,
//     h : f32[32, 8] @DRAM,
//     log_d : f32[1, 8] @DRAM
// )
static void dur_lin0( void *ctxt, const int8_t* proj_weight, const float* proj_weight_scale, const float* proj_bias, const float* h, float* log_d ) {
static int8_t __attribute__((aligned(16))) x_i8[8 * 32];
static float __attribute__((aligned(16))) x_scale[8];
static float __attribute__((aligned(16))) amax[8];
static float __attribute__((aligned(16))) inv_scale[8];
float amax_r_0;
float amax_r_1;
float amax_r_2;
float amax_r_3;
float amax_r_4;
float amax_r_5;
float amax_r_6;
float amax_r_7;
amax_r_0 = amax[0];
amax_r_1 = amax[1];
amax_r_2 = amax[2];
amax_r_3 = amax[3];
amax_r_4 = amax[4];
amax_r_5 = amax[5];
amax_r_6 = amax[6];
amax_r_7 = amax[7];
amax_r_0 = 0.0f;
amax_r_1 = 0.0f;
amax_r_2 = 0.0f;
amax_r_3 = 0.0f;
amax_r_4 = 0.0f;
amax_r_5 = 0.0f;
amax_r_6 = 0.0f;
amax_r_7 = 0.0f;
for (int_fast32_t c = 0; c < 32; c++) {
  float ax;
  ax = fabsf((float)(h[c * 8]));
  amax_r_0 = _select_float((float)amax_r_0, (float)ax, (float)ax, (float)amax_r_0);
  float ax_1;
  ax_1 = fabsf((float)(h[c * 8 + 1]));
  amax_r_1 = _select_float((float)amax_r_1, (float)ax_1, (float)ax_1, (float)amax_r_1);
  float ax_2;
  ax_2 = fabsf((float)(h[c * 8 + 2]));
  amax_r_2 = _select_float((float)amax_r_2, (float)ax_2, (float)ax_2, (float)amax_r_2);
  float ax_3;
  ax_3 = fabsf((float)(h[c * 8 + 3]));
  amax_r_3 = _select_float((float)amax_r_3, (float)ax_3, (float)ax_3, (float)amax_r_3);
  float ax_4;
  ax_4 = fabsf((float)(h[c * 8 + 4]));
  amax_r_4 = _select_float((float)amax_r_4, (float)ax_4, (float)ax_4, (float)amax_r_4);
  float ax_5;
  ax_5 = fabsf((float)(h[c * 8 + 5]));
  amax_r_5 = _select_float((float)amax_r_5, (float)ax_5, (float)ax_5, (float)amax_r_5);
  float ax_6;
  ax_6 = fabsf((float)(h[c * 8 + 6]));
  amax_r_6 = _select_float((float)amax_r_6, (float)ax_6, (float)ax_6, (float)amax_r_6);
  float ax_7;
  ax_7 = fabsf((float)(h[c * 8 + 7]));
  amax_r_7 = _select_float((float)amax_r_7, (float)ax_7, (float)ax_7, (float)amax_r_7);
}
amax[0] = amax_r_0;
amax[1] = amax_r_1;
amax[2] = amax_r_2;
amax[3] = amax_r_3;
amax[4] = amax_r_4;
amax[5] = amax_r_5;
amax[6] = amax_r_6;
amax[7] = amax_r_7;
for (int_fast32_t t = 0; t < 8; t++) {
  inv_scale[t] = _select_float((float)0.0f, (float)amax[t], (float)127.0f / amax[t], (float)0.0f);
  x_scale[t] = amax[t] / 127.0f;
}
for (int_fast32_t to_q = 0; to_q < 2; to_q++) {
  float is_r_0;
  float is_r_1;
  float is_r_2;
  float is_r_3;
  is_r_0 = inv_scale[4 * to_q];
  is_r_1 = inv_scale[1 + 4 * to_q];
  is_r_2 = inv_scale[2 + 4 * to_q];
  is_r_3 = inv_scale[3 + 4 * to_q];
  for (int_fast32_t c = 0; c < 32; c++) {
    int32_t q;
    q = (int32_t)(_lrintf((float)(h[c * 8 + 4 * to_q] * is_r_0)));
    x_i8[4 * to_q * 32 + c] = (int8_t)(_clamps((int32_t)(q)));
    int32_t q_1;
    q_1 = (int32_t)(_lrintf((float)(h[c * 8 + 1 + 4 * to_q] * is_r_1)));
    x_i8[(1 + 4 * to_q) * 32 + c] = (int8_t)(_clamps((int32_t)(q_1)));
    int32_t q_2;
    q_2 = (int32_t)(_lrintf((float)(h[c * 8 + 2 + 4 * to_q] * is_r_2)));
    x_i8[(2 + 4 * to_q) * 32 + c] = (int8_t)(_clamps((int32_t)(q_2)));
    int32_t q_3;
    q_3 = (int32_t)(_lrintf((float)(h[c * 8 + 3 + 4 * to_q] * is_r_3)));
    x_i8[(3 + 4 * to_q) * 32 + c] = (int8_t)(_clamps((int32_t)(q_3)));
  }
}
for (int_fast32_t o = 0; o < 1; o++) {
  float ws_o;
  ws_o = proj_weight_scale[o];
  float b_o;
  b_o = proj_bias[o];
  {
    const int8_t *src_ptr = &proj_weight[(o) * (32)];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &proj_weight[(o) * (32) + 16];
    __asm__ volatile("ee.vld.128.ip q1, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  for (int_fast32_t to = 0; to < 4; to++) {
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(2 * to) * (32)];
    __asm__ volatile("ee.vld.128.ip q2, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(2 * to) * (32) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q3, %0, 0, q0, q2" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(1 + 2 * to) * (32)];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q2, %0, 0, q1, q3" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    float dot_f32;
    int32_t dot_r;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r)));
    dot_f32 = (float)(dot_r);
    float out_v;
    out_v = dot_f32 * x_scale[2 * to] * ws_o;
    out_v += b_o;
    log_d[o * 8 + 2 * to] = out_v;
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(1 + 2 * to) * (32) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q3, %0, 0, q0, q2" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    __asm__ volatile("ee.vmulas.s8.accx q1, q3");
    float dot_f32_1;
    int32_t dot_r_1;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r_1)));
    dot_f32_1 = (float)(dot_r_1);
    float out_v_1;
    out_v_1 = dot_f32_1 * x_scale[1 + 2 * to] * ws_o;
    out_v_1 += b_o;
    log_d[o * 8 + 1 + 2 * to] = out_v_1;
  }
}
}

// dur_ln0(
//     norm_weight : f32[3, 32] @DRAM,
//     norm_bias : f32[3, 32] @DRAM,
//     c_f32 : f32 @DRAM,
//     b : index,
//     y : f32[32, 8] @DRAM
// )
static void dur_ln0( void *ctxt, const float* norm_weight, const float* norm_bias, const float* c_f32, int_fast32_t b, float* y ) {
EXO_ASSUME(0 <= b);
EXO_ASSUME(b < 3);
static float __attribute__((aligned(16))) mean[8];
static float __attribute__((aligned(16))) var[8];
static float __attribute__((aligned(16))) rstd[8];
float mean_r_0;
float mean_r_1;
float mean_r_2;
float mean_r_3;
float mean_r_4;
float mean_r_5;
float mean_r_6;
float mean_r_7;
mean_r_0 = mean[0];
mean_r_1 = mean[1];
mean_r_2 = mean[2];
mean_r_3 = mean[3];
mean_r_4 = mean[4];
mean_r_5 = mean[5];
mean_r_6 = mean[6];
mean_r_7 = mean[7];
mean_r_0 = 0.0f;
mean_r_1 = 0.0f;
mean_r_2 = 0.0f;
mean_r_3 = 0.0f;
mean_r_4 = 0.0f;
mean_r_5 = 0.0f;
mean_r_6 = 0.0f;
mean_r_7 = 0.0f;
for (int_fast32_t c = 0; c < 32; c++) {
  mean_r_0 += y[c * 8];
  mean_r_1 += y[c * 8 + 1];
  mean_r_2 += y[c * 8 + 2];
  mean_r_3 += y[c * 8 + 3];
  mean_r_4 += y[c * 8 + 4];
  mean_r_5 += y[c * 8 + 5];
  mean_r_6 += y[c * 8 + 6];
  mean_r_7 += y[c * 8 + 7];
}
mean[0] = mean_r_0;
mean[1] = mean_r_1;
mean[2] = mean_r_2;
mean[3] = mean_r_3;
mean[4] = mean_r_4;
mean[5] = mean_r_5;
mean[6] = mean_r_6;
mean[7] = mean_r_7;
for (int_fast32_t t = 0; t < 8; t++) {
  mean[t] = mean[t] / *c_f32;
}
for (int_fast32_t to2 = 0; to2 < 2; to2++) {
  float var_r_0;
  float var_r_1;
  float var_r_2;
  float var_r_3;
  var_r_0 = var[4 * to2];
  var_r_1 = var[1 + 4 * to2];
  var_r_2 = var[2 + 4 * to2];
  var_r_3 = var[3 + 4 * to2];
  var_r_0 = 0.0f;
  var_r_1 = 0.0f;
  var_r_2 = 0.0f;
  var_r_3 = 0.0f;
  float mean_v_0;
  float mean_v_1;
  float mean_v_2;
  float mean_v_3;
  mean_v_0 = mean[4 * to2];
  mean_v_1 = mean[1 + 4 * to2];
  mean_v_2 = mean[2 + 4 * to2];
  mean_v_3 = mean[3 + 4 * to2];
  for (int_fast32_t c = 0; c < 32; c++) {
    var_r_0 += (y[c * 8 + 4 * to2] - mean_v_0) * (y[c * 8 + 4 * to2] - mean_v_0);
    var_r_1 += (y[c * 8 + 1 + 4 * to2] - mean_v_1) * (y[c * 8 + 1 + 4 * to2] - mean_v_1);
    var_r_2 += (y[c * 8 + 2 + 4 * to2] - mean_v_2) * (y[c * 8 + 2 + 4 * to2] - mean_v_2);
    var_r_3 += (y[c * 8 + 3 + 4 * to2] - mean_v_3) * (y[c * 8 + 3 + 4 * to2] - mean_v_3);
  }
  var[4 * to2] = var_r_0;
  var[1 + 4 * to2] = var_r_1;
  var[2 + 4 * to2] = var_r_2;
  var[3 + 4 * to2] = var_r_3;
}
for (int_fast32_t t = 0; t < 8; t++) {
  var[t] = var[t] / *c_f32;
  rstd[t] = 1.0f / sqrtf((float)(var[t] + 1e-05f));
}
for (int_fast32_t to4 = 0; to4 < 2; to4++) {
  float mean_n_0;
  float mean_n_1;
  float mean_n_2;
  float mean_n_3;
  mean_n_0 = mean[4 * to4];
  mean_n_1 = mean[1 + 4 * to4];
  mean_n_2 = mean[2 + 4 * to4];
  mean_n_3 = mean[3 + 4 * to4];
  float rstd_n_0;
  float rstd_n_1;
  float rstd_n_2;
  float rstd_n_3;
  rstd_n_0 = rstd[4 * to4];
  rstd_n_1 = rstd[1 + 4 * to4];
  rstd_n_2 = rstd[2 + 4 * to4];
  rstd_n_3 = rstd[3 + 4 * to4];
  for (int_fast32_t c = 0; c < 32; c++) {
    y[c * 8 + 4 * to4] = (y[c * 8 + 4 * to4] - mean_n_0) * rstd_n_0 * norm_weight[b * 32 + c] + norm_bias[b * 32 + c];
    y[c * 8 + 1 + 4 * to4] = (y[c * 8 + 1 + 4 * to4] - mean_n_1) * rstd_n_1 * norm_weight[b * 32 + c] + norm_bias[b * 32 + c];
    y[c * 8 + 2 + 4 * to4] = (y[c * 8 + 2 + 4 * to4] - mean_n_2) * rstd_n_2 * norm_weight[b * 32 + c] + norm_bias[b * 32 + c];
    y[c * 8 + 3 + 4 * to4] = (y[c * 8 + 3 + 4 * to4] - mean_n_3) * rstd_n_3 * norm_weight[b * 32 + c] + norm_bias[b * 32 + c];
  }
}
}

// dur_res0(
//     gamma : f32[3] @DRAM,
//     h : f32[32, 8] @DRAM,
//     b : index,
//     c1_win : f32[32, 12] @DRAM,
//     y : f32[32, 8] @DRAM,
//     gamma_b : f32 @DRAM
// )
static void dur_res0( void *ctxt, const float* gamma, float* h, int_fast32_t b, const float* c1_win, const float* y, float* gamma_b ) {
EXO_ASSUME(0 <= b);
EXO_ASSUME(b < 3);
*gamma_b = gamma[b];
for (int_fast32_t c = 0; c < 32; c++) {
  for (int_fast32_t io = 0; io < 2; io++) {
    float out_v;
    out_v = c1_win[c * 12 + 4 * io];
    out_v += *gamma_b * y[c * 8 + 4 * io];
    h[c * 8 + 4 * io] = out_v;
    float out_v_1;
    out_v_1 = c1_win[c * 12 + 1 + 4 * io];
    out_v_1 += *gamma_b * y[c * 8 + 1 + 4 * io];
    h[c * 8 + 1 + 4 * io] = out_v_1;
    float out_v_2;
    out_v_2 = c1_win[c * 12 + 2 + 4 * io];
    out_v_2 += *gamma_b * y[c * 8 + 2 + 4 * io];
    h[c * 8 + 2 + 4 * io] = out_v_2;
    float out_v_3;
    out_v_3 = c1_win[c * 12 + 3 + 4 * io];
    out_v_3 += *gamma_b * y[c * 8 + 3 + 4 * io];
    h[c * 8 + 3 + 4 * io] = out_v_3;
  }
}
}

// frm_cat0(
//     c1_cache : f32[5, 48, 2 * 2] @DRAM,
//     h : f32[48, 8] @DRAM,
//     b : index,
//     c1_win : f32[48, 12] @DRAM
// )
static void frm_cat0( void *ctxt, float* c1_cache, const float* h, int_fast32_t b, float* c1_win ) {
EXO_ASSUME(0 <= b);
EXO_ASSUME(b < 5);
for (int_fast32_t c = 0; c < 48; c++) {
  {
    const float *src_ptr = &c1_cache[(b) * (192) + (c) * 4];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}
  {
    float *dst_ptr = &c1_win[(c) * (12)];
    __asm__ volatile("ee.vst.128.ip q0, %1, 0" : "=m"(*(float (*)[4])dst_ptr) : "r"(dst_ptr));
}
  {
    const float *src_ptr = &h[(c) * 8];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}
  {
    float *dst_ptr = &c1_win[(c) * (12) + 4];
    __asm__ volatile("ee.vst.128.ip q0, %1, 0" : "=m"(*(float (*)[4])dst_ptr) : "r"(dst_ptr));
}
  {
    const float *src_ptr = &h[(c) * 8 + 4];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}
  {
    float *dst_ptr = &c1_win[(c) * (12) + 8];
    __asm__ volatile("ee.vst.128.ip q0, %1, 0" : "=m"(*(float (*)[4])dst_ptr) : "r"(dst_ptr));
}
  {
    const float *src_ptr = &c1_win[(c) * (12) + 8];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}
  {
    float *dst_ptr = &c1_cache[(b) * (192) + (c) * 4];
    __asm__ volatile("ee.vst.128.ip q0, %1, 0" : "=m"(*(float (*)[4])dst_ptr) : "r"(dst_ptr));
}
}
}

// frm_cat1(
//     c2_cache : f32[5, 48, 2 * 2] @DRAM,
//     b : index,
//     c2_win : f32[48, 12] @DRAM,
//     a : f32[48, 8] @DRAM
// )
static void frm_cat1( void *ctxt, float* c2_cache, int_fast32_t b, float* c2_win, const float* a ) {
EXO_ASSUME(0 <= b);
EXO_ASSUME(b < 5);
for (int_fast32_t c = 0; c < 48; c++) {
  {
    const float *src_ptr = &c2_cache[(b) * (192) + (c) * 4];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}
  {
    float *dst_ptr = &c2_win[(c) * (12)];
    __asm__ volatile("ee.vst.128.ip q0, %1, 0" : "=m"(*(float (*)[4])dst_ptr) : "r"(dst_ptr));
}
  {
    const float *src_ptr = &a[(c) * 8];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}
  {
    float *dst_ptr = &c2_win[(c) * (12) + 4];
    __asm__ volatile("ee.vst.128.ip q0, %1, 0" : "=m"(*(float (*)[4])dst_ptr) : "r"(dst_ptr));
}
  {
    const float *src_ptr = &a[(c) * 8 + 4];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}
  {
    float *dst_ptr = &c2_win[(c) * (12) + 8];
    __asm__ volatile("ee.vst.128.ip q0, %1, 0" : "=m"(*(float (*)[4])dst_ptr) : "r"(dst_ptr));
}
  {
    const float *src_ptr = &c2_win[(c) * (12) + 8];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}
  {
    float *dst_ptr = &c2_cache[(b) * (192) + (c) * 4];
    __asm__ volatile("ee.vst.128.ip q0, %1, 0" : "=m"(*(float (*)[4])dst_ptr) : "r"(dst_ptr));
}
}
}

// frm_conv0(
//     c1_weight : i8[5, 48, 5, 48] @DRAM,
//     c1_weight_scale : f32[5, 48] @DRAM,
//     c1_bias : f32[5, 48] @DRAM,
//     b : index,
//     c1_win : f32[48, 2 * 2 + 8] @DRAM,
//     a : f32[48, 8] @DRAM
// )
static void frm_conv0( void *ctxt, const int8_t* c1_weight, const float* c1_weight_scale, const float* c1_bias, int_fast32_t b, const float* c1_win, float* a ) {
EXO_ASSUME(0 <= b);
EXO_ASSUME(b < 5);
static int8_t __attribute__((aligned(16))) x_i8[12 * 48];
static float __attribute__((aligned(16))) x_scale[12];
static float __attribute__((aligned(16))) amax[12];
static float __attribute__((aligned(16))) inv_scale[12];
for (int_fast32_t to_a = 0; to_a < 2; to_a++) {
  float amax_r_0;
  float amax_r_1;
  float amax_r_2;
  float amax_r_3;
  float amax_r_4;
  float amax_r_5;
  amax_r_0 = amax[6 * to_a];
  amax_r_1 = amax[1 + 6 * to_a];
  amax_r_2 = amax[2 + 6 * to_a];
  amax_r_3 = amax[3 + 6 * to_a];
  amax_r_4 = amax[4 + 6 * to_a];
  amax_r_5 = amax[5 + 6 * to_a];
  amax_r_0 = 0.0f;
  amax_r_1 = 0.0f;
  amax_r_2 = 0.0f;
  amax_r_3 = 0.0f;
  amax_r_4 = 0.0f;
  amax_r_5 = 0.0f;
  for (int_fast32_t c = 0; c < 48; c++) {
    float ax;
    ax = fabsf((float)(c1_win[c * 12 + 6 * to_a]));
    amax_r_0 = _select_float((float)amax_r_0, (float)ax, (float)ax, (float)amax_r_0);
    float ax_1;
    ax_1 = fabsf((float)(c1_win[c * 12 + 1 + 6 * to_a]));
    amax_r_1 = _select_float((float)amax_r_1, (float)ax_1, (float)ax_1, (float)amax_r_1);
    float ax_2;
    ax_2 = fabsf((float)(c1_win[c * 12 + 2 + 6 * to_a]));
    amax_r_2 = _select_float((float)amax_r_2, (float)ax_2, (float)ax_2, (float)amax_r_2);
    float ax_3;
    ax_3 = fabsf((float)(c1_win[c * 12 + 3 + 6 * to_a]));
    amax_r_3 = _select_float((float)amax_r_3, (float)ax_3, (float)ax_3, (float)amax_r_3);
    float ax_4;
    ax_4 = fabsf((float)(c1_win[c * 12 + 4 + 6 * to_a]));
    amax_r_4 = _select_float((float)amax_r_4, (float)ax_4, (float)ax_4, (float)amax_r_4);
    float ax_5;
    ax_5 = fabsf((float)(c1_win[c * 12 + 5 + 6 * to_a]));
    amax_r_5 = _select_float((float)amax_r_5, (float)ax_5, (float)ax_5, (float)amax_r_5);
  }
  amax[6 * to_a] = amax_r_0;
  amax[1 + 6 * to_a] = amax_r_1;
  amax[2 + 6 * to_a] = amax_r_2;
  amax[3 + 6 * to_a] = amax_r_3;
  amax[4 + 6 * to_a] = amax_r_4;
  amax[5 + 6 * to_a] = amax_r_5;
}
for (int_fast32_t t = 0; t < 12; t++) {
  inv_scale[t] = _select_float((float)0.0f, (float)amax[t], (float)127.0f / amax[t], (float)0.0f);
  x_scale[t] = amax[t] / 127.0f;
}
for (int_fast32_t to_q = 0; to_q < 3; to_q++) {
  float is_r_0;
  float is_r_1;
  float is_r_2;
  float is_r_3;
  is_r_0 = inv_scale[4 * to_q];
  is_r_1 = inv_scale[1 + 4 * to_q];
  is_r_2 = inv_scale[2 + 4 * to_q];
  is_r_3 = inv_scale[3 + 4 * to_q];
  for (int_fast32_t c = 0; c < 48; c++) {
    int32_t q;
    q = (int32_t)(_lrintf((float)(c1_win[c * 12 + 4 * to_q] * is_r_0)));
    x_i8[4 * to_q * 48 + c] = (int8_t)(_clamps((int32_t)(q)));
    int32_t q_1;
    q_1 = (int32_t)(_lrintf((float)(c1_win[c * 12 + 1 + 4 * to_q] * is_r_1)));
    x_i8[(1 + 4 * to_q) * 48 + c] = (int8_t)(_clamps((int32_t)(q_1)));
    int32_t q_2;
    q_2 = (int32_t)(_lrintf((float)(c1_win[c * 12 + 2 + 4 * to_q] * is_r_2)));
    x_i8[(2 + 4 * to_q) * 48 + c] = (int8_t)(_clamps((int32_t)(q_2)));
    int32_t q_3;
    q_3 = (int32_t)(_lrintf((float)(c1_win[c * 12 + 3 + 4 * to_q] * is_r_3)));
    x_i8[(3 + 4 * to_q) * 48 + c] = (int8_t)(_clamps((int32_t)(q_3)));
  }
}
for (int_fast32_t o = 0; o < 48; o++) {
  static float __attribute__((aligned(16))) acc[8];
  {
    const int8_t *src_ptr = &c1_weight[(b) * (11520) + (o) * (240)];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c1_weight[(b) * (11520) + (o) * (240) + 16];
    __asm__ volatile("ee.vld.128.ip q1, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c1_weight[(b) * (11520) + (o) * (240) + 32];
    __asm__ volatile("ee.vld.128.ip q2, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c1_weight[(b) * (11520) + (o) * (240) + 48];
    __asm__ volatile("ee.vld.128.ip q3, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c1_weight[(b) * (11520) + (o) * (240) + 48 + 16];
    __asm__ volatile("ee.vld.128.ip q4, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c1_weight[(b) * (11520) + (o) * (240) + 48 + 32];
    __asm__ volatile("ee.vld.128.ip q5, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  for (int_fast32_t t = 0; t < 8; t++) {
    float a_t;
    a_t = 0.0f;
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(t) * (48)];
    __asm__ volatile("ee.vld.128.ip q6, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(t) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q0, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(t) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q6, %0, 0, q1, q7" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(1 + t) * (48)];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q2, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    float dot_f32;
    int32_t dot_r;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r)));
    dot_f32 = (float)(dot_r);
    a_t += dot_f32 * x_scale[t];
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(1 + t) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q6, %0, 0, q3, q7" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(1 + t) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q4, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    __asm__ volatile("ee.vmulas.s8.accx q5, q7");
    float dot_f32_1;
    int32_t dot_r_1;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r_1)));
    dot_f32_1 = (float)(dot_r_1);
    a_t += dot_f32_1 * x_scale[1 + t];
    acc[t] = a_t;
  }
  {
    const int8_t *src_ptr = &c1_weight[(b) * (11520) + (o) * (240) + (2) * (48)];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c1_weight[(b) * (11520) + (o) * (240) + (2) * (48) + 16];
    __asm__ volatile("ee.vld.128.ip q1, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c1_weight[(b) * (11520) + (o) * (240) + (2) * (48) + 32];
    __asm__ volatile("ee.vld.128.ip q2, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c1_weight[(b) * (11520) + (o) * (240) + (3) * (48)];
    __asm__ volatile("ee.vld.128.ip q3, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c1_weight[(b) * (11520) + (o) * (240) + (3) * (48) + 16];
    __asm__ volatile("ee.vld.128.ip q4, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c1_weight[(b) * (11520) + (o) * (240) + (3) * (48) + 32];
    __asm__ volatile("ee.vld.128.ip q5, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  for (int_fast32_t t = 0; t < 8; t++) {
    float a_t;
    a_t = acc[t];
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(2 + t) * (48)];
    __asm__ volatile("ee.vld.128.ip q6, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(2 + t) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q0, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(2 + t) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q6, %0, 0, q1, q7" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(3 + t) * (48)];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q2, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    float dot_f32;
    int32_t dot_r;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r)));
    dot_f32 = (float)(dot_r);
    a_t += dot_f32 * x_scale[2 + t];
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(3 + t) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q6, %0, 0, q3, q7" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(3 + t) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q4, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    __asm__ volatile("ee.vmulas.s8.accx q5, q7");
    float dot_f32_1;
    int32_t dot_r_1;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r_1)));
    dot_f32_1 = (float)(dot_r_1);
    a_t += dot_f32_1 * x_scale[3 + t];
    acc[t] = a_t;
  }
  float ws_o;
  ws_o = c1_weight_scale[b * 48 + o];
  float b_o;
  b_o = c1_bias[b * 48 + o];
  {
    const int8_t *src_ptr = &c1_weight[(b) * (11520) + (o) * (240) + (4) * (48)];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c1_weight[(b) * (11520) + (o) * (240) + (4) * (48) + 16];
    __asm__ volatile("ee.vld.128.ip q1, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c1_weight[(b) * (11520) + (o) * (240) + (4) * (48) + 32];
    __asm__ volatile("ee.vld.128.ip q2, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  for (int_fast32_t to = 0; to < 4; to++) {
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(4 + 2 * to) * (48)];
    __asm__ volatile("ee.vld.128.ip q3, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(4 + 2 * to) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q4, %0, 0, q0, q3" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(4 + 2 * to) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q3, %0, 0, q1, q4" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(5 + 2 * to) * (48)];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q4, %0, 0, q2, q3" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    float dot_f32;
    int32_t dot_r;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r)));
    dot_f32 = (float)(dot_r);
    acc[2 * to] += dot_f32 * x_scale[4 + 2 * to];
    float out_v;
    out_v = acc[2 * to] * ws_o;
    out_v += b_o;
    out_v = _select_float((float)out_v, (float)0.0f, (float)0.0f, (float)out_v);
    a[o * 8 + 2 * to] = out_v;
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(5 + 2 * to) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q3, %0, 0, q0, q4" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(5 + 2 * to) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q4, %0, 0, q1, q3" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    __asm__ volatile("ee.vmulas.s8.accx q2, q4");
    float dot_f32_1;
    int32_t dot_r_1;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r_1)));
    dot_f32_1 = (float)(dot_r_1);
    acc[1 + 2 * to] += dot_f32_1 * x_scale[5 + 2 * to];
    float out_v_1;
    out_v_1 = acc[1 + 2 * to] * ws_o;
    out_v_1 += b_o;
    out_v_1 = _select_float((float)out_v_1, (float)0.0f, (float)0.0f, (float)out_v_1);
    a[o * 8 + 1 + 2 * to] = out_v_1;
  }
}
}

// frm_conv1(
//     c2_weight : i8[5, 48, 5, 48] @DRAM,
//     c2_weight_scale : f32[5, 48] @DRAM,
//     c2_bias : f32[5, 48] @DRAM,
//     b : index,
//     c2_win : f32[48, 12] @DRAM,
//     y : f32[48, 8] @DRAM
// )
static void frm_conv1( void *ctxt, const int8_t* c2_weight, const float* c2_weight_scale, const float* c2_bias, int_fast32_t b, const float* c2_win, float* y ) {
EXO_ASSUME(0 <= b);
EXO_ASSUME(b < 5);
static int8_t __attribute__((aligned(16))) x_i8[12 * 48];
static float __attribute__((aligned(16))) x_scale[12];
static float __attribute__((aligned(16))) amax[12];
static float __attribute__((aligned(16))) inv_scale[12];
for (int_fast32_t to_a = 0; to_a < 2; to_a++) {
  float amax_r_0;
  float amax_r_1;
  float amax_r_2;
  float amax_r_3;
  float amax_r_4;
  float amax_r_5;
  amax_r_0 = amax[6 * to_a];
  amax_r_1 = amax[1 + 6 * to_a];
  amax_r_2 = amax[2 + 6 * to_a];
  amax_r_3 = amax[3 + 6 * to_a];
  amax_r_4 = amax[4 + 6 * to_a];
  amax_r_5 = amax[5 + 6 * to_a];
  amax_r_0 = 0.0f;
  amax_r_1 = 0.0f;
  amax_r_2 = 0.0f;
  amax_r_3 = 0.0f;
  amax_r_4 = 0.0f;
  amax_r_5 = 0.0f;
  for (int_fast32_t c = 0; c < 48; c++) {
    float ax;
    ax = fabsf((float)(c2_win[c * 12 + 6 * to_a]));
    amax_r_0 = _select_float((float)amax_r_0, (float)ax, (float)ax, (float)amax_r_0);
    float ax_1;
    ax_1 = fabsf((float)(c2_win[c * 12 + 1 + 6 * to_a]));
    amax_r_1 = _select_float((float)amax_r_1, (float)ax_1, (float)ax_1, (float)amax_r_1);
    float ax_2;
    ax_2 = fabsf((float)(c2_win[c * 12 + 2 + 6 * to_a]));
    amax_r_2 = _select_float((float)amax_r_2, (float)ax_2, (float)ax_2, (float)amax_r_2);
    float ax_3;
    ax_3 = fabsf((float)(c2_win[c * 12 + 3 + 6 * to_a]));
    amax_r_3 = _select_float((float)amax_r_3, (float)ax_3, (float)ax_3, (float)amax_r_3);
    float ax_4;
    ax_4 = fabsf((float)(c2_win[c * 12 + 4 + 6 * to_a]));
    amax_r_4 = _select_float((float)amax_r_4, (float)ax_4, (float)ax_4, (float)amax_r_4);
    float ax_5;
    ax_5 = fabsf((float)(c2_win[c * 12 + 5 + 6 * to_a]));
    amax_r_5 = _select_float((float)amax_r_5, (float)ax_5, (float)ax_5, (float)amax_r_5);
  }
  amax[6 * to_a] = amax_r_0;
  amax[1 + 6 * to_a] = amax_r_1;
  amax[2 + 6 * to_a] = amax_r_2;
  amax[3 + 6 * to_a] = amax_r_3;
  amax[4 + 6 * to_a] = amax_r_4;
  amax[5 + 6 * to_a] = amax_r_5;
}
for (int_fast32_t t = 0; t < 12; t++) {
  inv_scale[t] = _select_float((float)0.0f, (float)amax[t], (float)127.0f / amax[t], (float)0.0f);
  x_scale[t] = amax[t] / 127.0f;
}
for (int_fast32_t to_q = 0; to_q < 3; to_q++) {
  float is_r_0;
  float is_r_1;
  float is_r_2;
  float is_r_3;
  is_r_0 = inv_scale[4 * to_q];
  is_r_1 = inv_scale[1 + 4 * to_q];
  is_r_2 = inv_scale[2 + 4 * to_q];
  is_r_3 = inv_scale[3 + 4 * to_q];
  for (int_fast32_t c = 0; c < 48; c++) {
    int32_t q;
    q = (int32_t)(_lrintf((float)(c2_win[c * 12 + 4 * to_q] * is_r_0)));
    x_i8[4 * to_q * 48 + c] = (int8_t)(_clamps((int32_t)(q)));
    int32_t q_1;
    q_1 = (int32_t)(_lrintf((float)(c2_win[c * 12 + 1 + 4 * to_q] * is_r_1)));
    x_i8[(1 + 4 * to_q) * 48 + c] = (int8_t)(_clamps((int32_t)(q_1)));
    int32_t q_2;
    q_2 = (int32_t)(_lrintf((float)(c2_win[c * 12 + 2 + 4 * to_q] * is_r_2)));
    x_i8[(2 + 4 * to_q) * 48 + c] = (int8_t)(_clamps((int32_t)(q_2)));
    int32_t q_3;
    q_3 = (int32_t)(_lrintf((float)(c2_win[c * 12 + 3 + 4 * to_q] * is_r_3)));
    x_i8[(3 + 4 * to_q) * 48 + c] = (int8_t)(_clamps((int32_t)(q_3)));
  }
}
for (int_fast32_t o = 0; o < 48; o++) {
  static float __attribute__((aligned(16))) acc[8];
  {
    const int8_t *src_ptr = &c2_weight[(b) * (11520) + (o) * (240)];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c2_weight[(b) * (11520) + (o) * (240) + 16];
    __asm__ volatile("ee.vld.128.ip q1, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c2_weight[(b) * (11520) + (o) * (240) + 32];
    __asm__ volatile("ee.vld.128.ip q2, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c2_weight[(b) * (11520) + (o) * (240) + 48];
    __asm__ volatile("ee.vld.128.ip q3, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c2_weight[(b) * (11520) + (o) * (240) + 48 + 16];
    __asm__ volatile("ee.vld.128.ip q4, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c2_weight[(b) * (11520) + (o) * (240) + 48 + 32];
    __asm__ volatile("ee.vld.128.ip q5, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  for (int_fast32_t t = 0; t < 8; t++) {
    float a_t;
    a_t = 0.0f;
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(t) * (48)];
    __asm__ volatile("ee.vld.128.ip q6, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(t) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q0, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(t) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q6, %0, 0, q1, q7" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(1 + t) * (48)];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q2, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    float dot_f32;
    int32_t dot_r;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r)));
    dot_f32 = (float)(dot_r);
    a_t += dot_f32 * x_scale[t];
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(1 + t) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q6, %0, 0, q3, q7" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(1 + t) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q4, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    __asm__ volatile("ee.vmulas.s8.accx q5, q7");
    float dot_f32_1;
    int32_t dot_r_1;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r_1)));
    dot_f32_1 = (float)(dot_r_1);
    a_t += dot_f32_1 * x_scale[1 + t];
    acc[t] = a_t;
  }
  {
    const int8_t *src_ptr = &c2_weight[(b) * (11520) + (o) * (240) + (2) * (48)];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c2_weight[(b) * (11520) + (o) * (240) + (2) * (48) + 16];
    __asm__ volatile("ee.vld.128.ip q1, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c2_weight[(b) * (11520) + (o) * (240) + (2) * (48) + 32];
    __asm__ volatile("ee.vld.128.ip q2, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c2_weight[(b) * (11520) + (o) * (240) + (3) * (48)];
    __asm__ volatile("ee.vld.128.ip q3, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c2_weight[(b) * (11520) + (o) * (240) + (3) * (48) + 16];
    __asm__ volatile("ee.vld.128.ip q4, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c2_weight[(b) * (11520) + (o) * (240) + (3) * (48) + 32];
    __asm__ volatile("ee.vld.128.ip q5, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  for (int_fast32_t t = 0; t < 8; t++) {
    float a_t;
    a_t = acc[t];
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(2 + t) * (48)];
    __asm__ volatile("ee.vld.128.ip q6, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(2 + t) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q0, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(2 + t) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q6, %0, 0, q1, q7" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(3 + t) * (48)];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q2, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    float dot_f32;
    int32_t dot_r;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r)));
    dot_f32 = (float)(dot_r);
    a_t += dot_f32 * x_scale[2 + t];
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(3 + t) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q6, %0, 0, q3, q7" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(3 + t) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q4, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    __asm__ volatile("ee.vmulas.s8.accx q5, q7");
    float dot_f32_1;
    int32_t dot_r_1;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r_1)));
    dot_f32_1 = (float)(dot_r_1);
    a_t += dot_f32_1 * x_scale[3 + t];
    acc[t] = a_t;
  }
  float ws_o;
  ws_o = c2_weight_scale[b * 48 + o];
  float b_o;
  b_o = c2_bias[b * 48 + o];
  {
    const int8_t *src_ptr = &c2_weight[(b) * (11520) + (o) * (240) + (4) * (48)];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c2_weight[(b) * (11520) + (o) * (240) + (4) * (48) + 16];
    __asm__ volatile("ee.vld.128.ip q1, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c2_weight[(b) * (11520) + (o) * (240) + (4) * (48) + 32];
    __asm__ volatile("ee.vld.128.ip q2, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  for (int_fast32_t to = 0; to < 4; to++) {
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(4 + 2 * to) * (48)];
    __asm__ volatile("ee.vld.128.ip q3, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(4 + 2 * to) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q4, %0, 0, q0, q3" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(4 + 2 * to) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q3, %0, 0, q1, q4" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(5 + 2 * to) * (48)];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q4, %0, 0, q2, q3" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    float dot_f32;
    int32_t dot_r;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r)));
    dot_f32 = (float)(dot_r);
    acc[2 * to] += dot_f32 * x_scale[4 + 2 * to];
    float out_v;
    out_v = acc[2 * to] * ws_o;
    out_v += b_o;
    y[o * 8 + 2 * to] = out_v;
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(5 + 2 * to) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q3, %0, 0, q0, q4" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(5 + 2 * to) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q4, %0, 0, q1, q3" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    __asm__ volatile("ee.vmulas.s8.accx q2, q4");
    float dot_f32_1;
    int32_t dot_r_1;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r_1)));
    dot_f32_1 = (float)(dot_r_1);
    acc[1 + 2 * to] += dot_f32_1 * x_scale[5 + 2 * to];
    float out_v_1;
    out_v_1 = acc[1 + 2 * to] * ws_o;
    out_v_1 += b_o;
    y[o * 8 + 1 + 2 * to] = out_v_1;
  }
}
}

// frm_cp0(
//     x : f32[48, 8] @DRAM,
//     h : f32[48, 8] @DRAM
// )
static void frm_cp0( void *ctxt, const float* x, float* h ) {
for (int_fast32_t c = 0; c < 48; c++) {
  {
    const float *src_ptr = &x[(c) * 8];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}
  {
    float *dst_ptr = &h[(c) * 8];
    __asm__ volatile("ee.vst.128.ip q0, %1, 0" : "=m"(*(float (*)[4])dst_ptr) : "r"(dst_ptr));
}
  {
    const float *src_ptr = &x[(c) * 8 + 4];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}
  {
    float *dst_ptr = &h[(c) * 8 + 4];
    __asm__ volatile("ee.vst.128.ip q0, %1, 0" : "=m"(*(float (*)[4])dst_ptr) : "r"(dst_ptr));
}
}
}

// frm_lin0(
//     c : f32[40, 8] @DRAM,
//     out_weight : i8[40, 48] @DRAM,
//     out_weight_scale : f32[40] @DRAM,
//     h : f32[48, 8] @DRAM
// )
static void frm_lin0( void *ctxt, float* c, const int8_t* out_weight, const float* out_weight_scale, const float* h ) {
static int8_t __attribute__((aligned(16))) x_i8[8 * 48];
static float __attribute__((aligned(16))) x_scale[8];
static float __attribute__((aligned(16))) amax[8];
static float __attribute__((aligned(16))) inv_scale[8];
float amax_r_0;
float amax_r_1;
float amax_r_2;
float amax_r_3;
float amax_r_4;
float amax_r_5;
float amax_r_6;
float amax_r_7;
amax_r_0 = amax[0];
amax_r_1 = amax[1];
amax_r_2 = amax[2];
amax_r_3 = amax[3];
amax_r_4 = amax[4];
amax_r_5 = amax[5];
amax_r_6 = amax[6];
amax_r_7 = amax[7];
amax_r_0 = 0.0f;
amax_r_1 = 0.0f;
amax_r_2 = 0.0f;
amax_r_3 = 0.0f;
amax_r_4 = 0.0f;
amax_r_5 = 0.0f;
amax_r_6 = 0.0f;
amax_r_7 = 0.0f;
for (int_fast32_t c_1 = 0; c_1 < 48; c_1++) {
  float ax;
  ax = fabsf((float)(h[c_1 * 8]));
  amax_r_0 = _select_float((float)amax_r_0, (float)ax, (float)ax, (float)amax_r_0);
  float ax_1;
  ax_1 = fabsf((float)(h[c_1 * 8 + 1]));
  amax_r_1 = _select_float((float)amax_r_1, (float)ax_1, (float)ax_1, (float)amax_r_1);
  float ax_2;
  ax_2 = fabsf((float)(h[c_1 * 8 + 2]));
  amax_r_2 = _select_float((float)amax_r_2, (float)ax_2, (float)ax_2, (float)amax_r_2);
  float ax_3;
  ax_3 = fabsf((float)(h[c_1 * 8 + 3]));
  amax_r_3 = _select_float((float)amax_r_3, (float)ax_3, (float)ax_3, (float)amax_r_3);
  float ax_4;
  ax_4 = fabsf((float)(h[c_1 * 8 + 4]));
  amax_r_4 = _select_float((float)amax_r_4, (float)ax_4, (float)ax_4, (float)amax_r_4);
  float ax_5;
  ax_5 = fabsf((float)(h[c_1 * 8 + 5]));
  amax_r_5 = _select_float((float)amax_r_5, (float)ax_5, (float)ax_5, (float)amax_r_5);
  float ax_6;
  ax_6 = fabsf((float)(h[c_1 * 8 + 6]));
  amax_r_6 = _select_float((float)amax_r_6, (float)ax_6, (float)ax_6, (float)amax_r_6);
  float ax_7;
  ax_7 = fabsf((float)(h[c_1 * 8 + 7]));
  amax_r_7 = _select_float((float)amax_r_7, (float)ax_7, (float)ax_7, (float)amax_r_7);
}
amax[0] = amax_r_0;
amax[1] = amax_r_1;
amax[2] = amax_r_2;
amax[3] = amax_r_3;
amax[4] = amax_r_4;
amax[5] = amax_r_5;
amax[6] = amax_r_6;
amax[7] = amax_r_7;
for (int_fast32_t t = 0; t < 8; t++) {
  inv_scale[t] = _select_float((float)0.0f, (float)amax[t], (float)127.0f / amax[t], (float)0.0f);
  x_scale[t] = amax[t] / 127.0f;
}
for (int_fast32_t to_q = 0; to_q < 2; to_q++) {
  float is_r_0;
  float is_r_1;
  float is_r_2;
  float is_r_3;
  is_r_0 = inv_scale[4 * to_q];
  is_r_1 = inv_scale[1 + 4 * to_q];
  is_r_2 = inv_scale[2 + 4 * to_q];
  is_r_3 = inv_scale[3 + 4 * to_q];
  for (int_fast32_t c_1 = 0; c_1 < 48; c_1++) {
    int32_t q;
    q = (int32_t)(_lrintf((float)(h[c_1 * 8 + 4 * to_q] * is_r_0)));
    x_i8[4 * to_q * 48 + c_1] = (int8_t)(_clamps((int32_t)(q)));
    int32_t q_1;
    q_1 = (int32_t)(_lrintf((float)(h[c_1 * 8 + 1 + 4 * to_q] * is_r_1)));
    x_i8[(1 + 4 * to_q) * 48 + c_1] = (int8_t)(_clamps((int32_t)(q_1)));
    int32_t q_2;
    q_2 = (int32_t)(_lrintf((float)(h[c_1 * 8 + 2 + 4 * to_q] * is_r_2)));
    x_i8[(2 + 4 * to_q) * 48 + c_1] = (int8_t)(_clamps((int32_t)(q_2)));
    int32_t q_3;
    q_3 = (int32_t)(_lrintf((float)(h[c_1 * 8 + 3 + 4 * to_q] * is_r_3)));
    x_i8[(3 + 4 * to_q) * 48 + c_1] = (int8_t)(_clamps((int32_t)(q_3)));
  }
}
for (int_fast32_t o = 0; o < 40; o++) {
  float ws_o;
  ws_o = out_weight_scale[o];
  {
    const int8_t *src_ptr = &out_weight[(o) * (48)];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &out_weight[(o) * (48) + 16];
    __asm__ volatile("ee.vld.128.ip q1, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &out_weight[(o) * (48) + 32];
    __asm__ volatile("ee.vld.128.ip q2, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  for (int_fast32_t to = 0; to < 4; to++) {
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(2 * to) * (48)];
    __asm__ volatile("ee.vld.128.ip q3, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(2 * to) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q4, %0, 0, q0, q3" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(2 * to) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q3, %0, 0, q1, q4" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(1 + 2 * to) * (48)];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q4, %0, 0, q2, q3" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    float dot_f32;
    int32_t dot_r;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r)));
    dot_f32 = (float)(dot_r);
    c[o * 8 + 2 * to] = dot_f32 * x_scale[2 * to] * ws_o;
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(1 + 2 * to) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q3, %0, 0, q0, q4" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(1 + 2 * to) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q4, %0, 0, q1, q3" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    __asm__ volatile("ee.vmulas.s8.accx q2, q4");
    float dot_f32_1;
    int32_t dot_r_1;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r_1)));
    dot_f32_1 = (float)(dot_r_1);
    c[o * 8 + 1 + 2 * to] = dot_f32_1 * x_scale[1 + 2 * to] * ws_o;
  }
}
}

// frm_ln0(
//     norm_weight : f32[5, 48] @DRAM,
//     norm_bias : f32[5, 48] @DRAM,
//     c_f32 : f32 @DRAM,
//     b : index,
//     y : f32[48, 8] @DRAM
// )
static void frm_ln0( void *ctxt, const float* norm_weight, const float* norm_bias, const float* c_f32, int_fast32_t b, float* y ) {
EXO_ASSUME(0 <= b);
EXO_ASSUME(b < 5);
static float __attribute__((aligned(16))) mean[8];
static float __attribute__((aligned(16))) var[8];
static float __attribute__((aligned(16))) rstd[8];
float mean_r_0;
float mean_r_1;
float mean_r_2;
float mean_r_3;
float mean_r_4;
float mean_r_5;
float mean_r_6;
float mean_r_7;
mean_r_0 = mean[0];
mean_r_1 = mean[1];
mean_r_2 = mean[2];
mean_r_3 = mean[3];
mean_r_4 = mean[4];
mean_r_5 = mean[5];
mean_r_6 = mean[6];
mean_r_7 = mean[7];
mean_r_0 = 0.0f;
mean_r_1 = 0.0f;
mean_r_2 = 0.0f;
mean_r_3 = 0.0f;
mean_r_4 = 0.0f;
mean_r_5 = 0.0f;
mean_r_6 = 0.0f;
mean_r_7 = 0.0f;
for (int_fast32_t c = 0; c < 48; c++) {
  mean_r_0 += y[c * 8];
  mean_r_1 += y[c * 8 + 1];
  mean_r_2 += y[c * 8 + 2];
  mean_r_3 += y[c * 8 + 3];
  mean_r_4 += y[c * 8 + 4];
  mean_r_5 += y[c * 8 + 5];
  mean_r_6 += y[c * 8 + 6];
  mean_r_7 += y[c * 8 + 7];
}
mean[0] = mean_r_0;
mean[1] = mean_r_1;
mean[2] = mean_r_2;
mean[3] = mean_r_3;
mean[4] = mean_r_4;
mean[5] = mean_r_5;
mean[6] = mean_r_6;
mean[7] = mean_r_7;
for (int_fast32_t t = 0; t < 8; t++) {
  mean[t] = mean[t] / *c_f32;
}
for (int_fast32_t to2 = 0; to2 < 2; to2++) {
  float var_r_0;
  float var_r_1;
  float var_r_2;
  float var_r_3;
  var_r_0 = var[4 * to2];
  var_r_1 = var[1 + 4 * to2];
  var_r_2 = var[2 + 4 * to2];
  var_r_3 = var[3 + 4 * to2];
  var_r_0 = 0.0f;
  var_r_1 = 0.0f;
  var_r_2 = 0.0f;
  var_r_3 = 0.0f;
  float mean_v_0;
  float mean_v_1;
  float mean_v_2;
  float mean_v_3;
  mean_v_0 = mean[4 * to2];
  mean_v_1 = mean[1 + 4 * to2];
  mean_v_2 = mean[2 + 4 * to2];
  mean_v_3 = mean[3 + 4 * to2];
  for (int_fast32_t c = 0; c < 48; c++) {
    var_r_0 += (y[c * 8 + 4 * to2] - mean_v_0) * (y[c * 8 + 4 * to2] - mean_v_0);
    var_r_1 += (y[c * 8 + 1 + 4 * to2] - mean_v_1) * (y[c * 8 + 1 + 4 * to2] - mean_v_1);
    var_r_2 += (y[c * 8 + 2 + 4 * to2] - mean_v_2) * (y[c * 8 + 2 + 4 * to2] - mean_v_2);
    var_r_3 += (y[c * 8 + 3 + 4 * to2] - mean_v_3) * (y[c * 8 + 3 + 4 * to2] - mean_v_3);
  }
  var[4 * to2] = var_r_0;
  var[1 + 4 * to2] = var_r_1;
  var[2 + 4 * to2] = var_r_2;
  var[3 + 4 * to2] = var_r_3;
}
for (int_fast32_t t = 0; t < 8; t++) {
  var[t] = var[t] / *c_f32;
  rstd[t] = 1.0f / sqrtf((float)(var[t] + 1e-05f));
}
for (int_fast32_t to4 = 0; to4 < 2; to4++) {
  float mean_n_0;
  float mean_n_1;
  float mean_n_2;
  float mean_n_3;
  mean_n_0 = mean[4 * to4];
  mean_n_1 = mean[1 + 4 * to4];
  mean_n_2 = mean[2 + 4 * to4];
  mean_n_3 = mean[3 + 4 * to4];
  float rstd_n_0;
  float rstd_n_1;
  float rstd_n_2;
  float rstd_n_3;
  rstd_n_0 = rstd[4 * to4];
  rstd_n_1 = rstd[1 + 4 * to4];
  rstd_n_2 = rstd[2 + 4 * to4];
  rstd_n_3 = rstd[3 + 4 * to4];
  for (int_fast32_t c = 0; c < 48; c++) {
    y[c * 8 + 4 * to4] = (y[c * 8 + 4 * to4] - mean_n_0) * rstd_n_0 * norm_weight[b * 48 + c] + norm_bias[b * 48 + c];
    y[c * 8 + 1 + 4 * to4] = (y[c * 8 + 1 + 4 * to4] - mean_n_1) * rstd_n_1 * norm_weight[b * 48 + c] + norm_bias[b * 48 + c];
    y[c * 8 + 2 + 4 * to4] = (y[c * 8 + 2 + 4 * to4] - mean_n_2) * rstd_n_2 * norm_weight[b * 48 + c] + norm_bias[b * 48 + c];
    y[c * 8 + 3 + 4 * to4] = (y[c * 8 + 3 + 4 * to4] - mean_n_3) * rstd_n_3 * norm_weight[b * 48 + c] + norm_bias[b * 48 + c];
  }
}
}

// frm_res0(
//     h : f32[48, 8] @DRAM,
//     one : f32 @DRAM,
//     c1_win : f32[48, 12] @DRAM,
//     y : f32[48, 8] @DRAM
// )
static void frm_res0( void *ctxt, float* h, const float* one, const float* c1_win, const float* y ) {
for (int_fast32_t c = 0; c < 48; c++) {
  for (int_fast32_t io = 0; io < 2; io++) {
    float out_v;
    out_v = c1_win[c * 12 + 4 * io];
    out_v += *one * y[c * 8 + 4 * io];
    h[c * 8 + 4 * io] = out_v;
    float out_v_1;
    out_v_1 = c1_win[c * 12 + 1 + 4 * io];
    out_v_1 += *one * y[c * 8 + 1 + 4 * io];
    h[c * 8 + 1 + 4 * io] = out_v_1;
    float out_v_2;
    out_v_2 = c1_win[c * 12 + 2 + 4 * io];
    out_v_2 += *one * y[c * 8 + 2 + 4 * io];
    h[c * 8 + 2 + 4 * io] = out_v_2;
    float out_v_3;
    out_v_3 = c1_win[c * 12 + 3 + 4 * io];
    out_v_3 += *one * y[c * 8 + 3 + 4 * io];
    h[c * 8 + 3 + 4 * io] = out_v_3;
  }
}
}

// gelu(
//     C : size,
//     T : size,
//     x : [f32][C, T] @DRAM
// )
static void gelu( void *ctxt, int_fast32_t C, int_fast32_t T, struct exo_win_2f32 x ) {
for (int_fast32_t c = 0; c < C; c++) {
  for (int_fast32_t t = 0; t < T; t++) {
    x.data[c * x.strides[0] + t * x.strides[1]] = 0.5f * x.data[c * x.strides[0] + t * x.strides[1]] * (1.0f + _erff((float)(x.data[c * x.strides[0] + t * x.strides[1]] * 0.7071067811865475f)));
  }
}
}


/* relying on the following instruction..."
pie_rur_accx(dst,acc)
__asm__ volatile("rur.accx_0 %0" : "=r"(*{dst}));
*/

/* relying on the following instruction..."
pie_vld_16xi8(dst,src)
{{
    const int8_t *src_ptr = &{src_data};
    __asm__ volatile("ee.vld.128.ip {dst_data}, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}}
*/

/* relying on the following instruction..."
pie_vld_4xf32(dst,src)
{{
    const float *src_ptr = &{src_data};
    __asm__ volatile("ee.vld.128.ip {dst_data}, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}}
*/

/* relying on the following instruction..."
pie_vmulas_accx_16xi8(acc,lhs,rhs)
__asm__ volatile("ee.vmulas.s8.accx {lhs_data}, {rhs_data}");
*/

/* relying on the following instruction..."
pie_vmulas_accx_ld_16xi8(acc,lhs,rhs,dst,src)
{{
    const int8_t *src_ptr = &{src_data};
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip {dst_data}, %0, 0, {lhs_data}, {rhs_data}" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}}
*/

/* relying on the following instruction..."
pie_vmulas_accx_ld_rhs_16xi8(acc,lhs,rhs,src)
{{
    const int8_t *src_ptr = &{src_data};
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip {rhs_data}, %0, 0, {lhs_data}, {rhs_data}" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}}
*/

/* relying on the following instruction..."
pie_vst_4xf32(dst,src)
{{
    float *dst_ptr = &{dst_data};
    __asm__ volatile("ee.vst.128.ip {src_data}, %1, 0" : "=m"(*(float (*)[4])dst_ptr) : "r"(dst_ptr));
}}
*/

/* relying on the following instruction..."
pie_zero_accx(acc)
__asm__ volatile("ee.zero.accx");
*/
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
void sanotts_acoustic_frames( void *ctxt, int_fast32_t offset, int_fast32_t length, const float* x, float* c, float* c1_cache, float* c2_cache, const int8_t* c1_weight, const float* c1_weight_scale, const float* c1_bias, const int8_t* c2_weight, const float* c2_weight_scale, const float* c2_bias, const float* norm_weight, const float* norm_bias, const int8_t* out_weight, const float* out_weight_scale ) {
static float __attribute__((aligned(16))) h[48 * 8];
float one;
one = 1.0f;
float c_f32;
c_f32 = 48.0f;
frm_cp0(ctxt,x,h);
for (int_fast32_t b = 0; b < 5; b++) {
  static float __attribute__((aligned(16))) c1_win[48 * 12];
  static float __attribute__((aligned(16))) c2_win[48 * 12];
  static float __attribute__((aligned(16))) a[48 * 8];
  static float __attribute__((aligned(16))) y[48 * 8];
  frm_cat0(ctxt,c1_cache,h,b,c1_win);
  frm_conv0(ctxt,c1_weight,c1_weight_scale,c1_bias,b,c1_win,a);
  for (int_fast32_t t = 0; t < 8; t++) {
    if (-2 - 4 * b + offset + t < 0 || -2 - 4 * b + offset + t >= length) {
      for (int_fast32_t c_1 = 0; c_1 < 48; c_1++) {
        a[c_1 * 8 + t] = 0.0f;
      }
    }
  }
  frm_cat1(ctxt,c2_cache,b,c2_win,a);
  frm_conv1(ctxt,c2_weight,c2_weight_scale,c2_bias,b,c2_win,y);
  frm_ln0(ctxt,norm_weight,norm_bias,&c_f32,b,y);
  frm_res0(ctxt,h,&one,c1_win,y);
  for (int_fast32_t t = 0; t < 8; t++) {
    if (-4 - 4 * b + offset + t < 0 || -4 - 4 * b + offset + t >= length) {
      for (int_fast32_t c_1 = 0; c_1 < 48; c_1++) {
        h[c_1 * 8 + t] = 0.0f;
      }
    }
  }
}
frm_lin0(ctxt,c,out_weight,out_weight_scale,h);
}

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
void sanotts_acoustic_tokens( void *ctxt, int_fast32_t offset, int_fast32_t length, const float* x, float* out, float* c1_cache, float* c2_cache, const int8_t* c1_weight, const float* c1_weight_scale, const float* c1_bias, const int8_t* c2_weight, const float* c2_weight_scale, const float* c2_bias, const float* norm_weight, const float* norm_bias ) {
float one;
one = 1.0f;
float c_f32;
c_f32 = 48.0f;
tok_cp0(ctxt,x,out);
for (int_fast32_t b = 0; b < 3; b++) {
  static float __attribute__((aligned(16))) c1_win[48 * 12];
  static float __attribute__((aligned(16))) c2_win[48 * 12];
  static float __attribute__((aligned(16))) a[48 * 8];
  static float __attribute__((aligned(16))) y[48 * 8];
  tok_cat0(ctxt,out,c1_cache,b,c1_win);
  tok_conv0(ctxt,c1_weight,c1_weight_scale,c1_bias,b,c1_win,a);
  for (int_fast32_t t = 0; t < 8; t++) {
    if (-2 - 4 * b + offset + t < 0 || -2 - 4 * b + offset + t >= length) {
      for (int_fast32_t c = 0; c < 48; c++) {
        a[c * 8 + t] = 0.0f;
      }
    }
  }
  tok_cat1(ctxt,c2_cache,b,c2_win,a);
  tok_conv1(ctxt,c2_weight,c2_weight_scale,c2_bias,b,c2_win,y);
  tok_ln0(ctxt,norm_weight,norm_bias,&c_f32,b,y);
  tok_res0(ctxt,out,&one,c1_win,y);
  for (int_fast32_t t = 0; t < 8; t++) {
    if (-4 - 4 * b + offset + t < 0 || -4 - 4 * b + offset + t >= length) {
      for (int_fast32_t c = 0; c < 48; c++) {
        out[c * 8 + t] = 0.0f;
      }
    }
  }
}
}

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
void sanotts_decoder( void *ctxt, int_fast32_t offset, int_fast32_t length, const float* c, float* spec, float* inp_cache, float* dw_cache, float* c_cache, const int8_t* inp_weight, const float* inp_weight_scale, const float* inp_bias, const int8_t* dw_weight, const float* dw_weight_scale, const int8_t* cdown_weight, const float* cdown_weight_scale, const float* cdown_bias, const int8_t* cup_weight, const float* cup_weight_scale, const float* cup_bias, const int8_t* pw1_weight, const float* pw1_weight_scale, const float* pw1_bias, const int8_t* pw2_weight, const float* pw2_weight_scale, const float* pw2_bias, const float* gamma, const int8_t* hdown_weight, const float* hdown_weight_scale, const float* hdown_bias, const int8_t* hout_weight, const float* hout_weight_scale, const float* hout_bias ) {
static float __attribute__((aligned(16))) inp_win[40 * 10];
static float __attribute__((aligned(16))) h[76 * 8];
static float __attribute__((aligned(16))) c_delayed[40 * 8];
float one;
one = 1.0f;
dec_cat0(ctxt,c,inp_cache,inp_win);
dec_conv0(ctxt,inp_weight,inp_weight_scale,inp_bias,inp_win,h);
for (int_fast32_t t = 0; t < 8; t++) {
  if (-1 + offset + t < 0 || -1 + offset + t >= length) {
    for (int_fast32_t c_1 = 0; c_1 < 76; c_1++) {
      h[c_1 * 8 + t] = 0.0f;
    }
  }
}
for (int_fast32_t c_1 = 0; c_1 < 40; c_1++) {
  for (int_fast32_t t = 0; t < 8; t++) {
    c_delayed[c_1 * 8 + t] = inp_win[c_1 * 10 + 1 + t];
  }
}
for (int_fast32_t b = 0; b < 5; b++) {
  static float __attribute__((aligned(16))) dw_win[76 * 14];
  static float __attribute__((aligned(16))) c_win[40 * 11];
  static float __attribute__((aligned(16))) a[76 * 8];
  static float __attribute__((aligned(16))) r[12 * 8];
  static float __attribute__((aligned(16))) g[76 * 8];
  static float __attribute__((aligned(16))) e[304 * 8];
  dec_cat1(ctxt,c_cache,c_delayed,b,c_win);
  dec_lin0(ctxt,cdown_weight,cdown_weight_scale,cdown_bias,c_delayed,b,r);
  dec_lin1(ctxt,cup_weight,cup_weight_scale,cup_bias,b,r,g);
  dec_cat2(ctxt,dw_cache,h,b,dw_win);
  dec_dw0(ctxt,dw_weight,dw_weight_scale,&one,b,dw_win,a,g);
  dec_lin2(ctxt,pw1_weight,pw1_weight_scale,pw1_bias,b,a,e);
  gelu(ctxt,304,8,(struct exo_win_2f32){ &e[0], { 8, 1 } });
  dec_lin3(ctxt,pw2_weight,pw2_weight_scale,pw2_bias,gamma,h,b,dw_win,e);
  for (int_fast32_t t = 0; t < 8; t++) {
    if (-4 - 3 * b + offset + t < 0 || -4 - 3 * b + offset + t >= length) {
      for (int_fast32_t c_1 = 0; c_1 < 76; c_1++) {
        h[c_1 * 8 + t] = 0.0f;
      }
    }
  }
}
if (-8 + offset > 0 && -16 + offset < length) {
  static float __attribute__((aligned(16))) hr[48 * 8];
  dec_lin4(ctxt,hdown_weight,hdown_weight_scale,hdown_bias,h,hr);
  gelu(ctxt,48,8,(struct exo_win_2f32){ &hr[0], { 8, 1 } });
  dec_lin5(ctxt,spec,hout_weight,hout_weight_scale,hout_bias,hr);
}
}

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
void sanotts_duration( void *ctxt, int_fast32_t offset, int_fast32_t length, const float* s_v, const float* x, int32_t* d, float* c1_cache, float* c2_cache, const int8_t* c1_weight, const float* c1_weight_scale, const float* c1_bias, const int8_t* c2_weight, const float* c2_weight_scale, const float* c2_bias, const float* norm_weight, const float* norm_bias, const float* gamma, const int8_t* proj_weight, const float* proj_weight_scale, const float* proj_bias ) {
static float __attribute__((aligned(16))) h[32 * 8];
float c_f32;
c_f32 = 32.0f;
dur_cp0(ctxt,x,h);
for (int_fast32_t b = 0; b < 3; b++) {
  static float __attribute__((aligned(16))) c1_win[32 * 12];
  static float __attribute__((aligned(16))) c2_win[32 * 12];
  static float __attribute__((aligned(16))) a[32 * 8];
  static float __attribute__((aligned(16))) y[32 * 8];
  float gamma_b;
  dur_cat0(ctxt,c1_cache,h,b,c1_win);
  dur_conv0(ctxt,c1_weight,c1_weight_scale,c1_bias,b,c1_win,a);
  for (int_fast32_t t = 0; t < 8; t++) {
    if (-2 - 4 * b + offset + t < 0 || -2 - 4 * b + offset + t >= length) {
      for (int_fast32_t c = 0; c < 32; c++) {
        a[c * 8 + t] = 0.0f;
      }
    }
  }
  dur_cat1(ctxt,c2_cache,b,c2_win,a);
  dur_conv1(ctxt,c2_weight,c2_weight_scale,c2_bias,b,c2_win,y);
  dur_ln0(ctxt,norm_weight,norm_bias,&c_f32,b,y);
  dur_res0(ctxt,gamma,h,b,c1_win,y,&gamma_b);
  for (int_fast32_t t = 0; t < 8; t++) {
    if (-4 - 4 * b + offset + t < 0 || -4 - 4 * b + offset + t >= length) {
      for (int_fast32_t c = 0; c < 32; c++) {
        h[c * 8 + t] = 0.0f;
      }
    }
  }
}
static float __attribute__((aligned(16))) log_d[1 * 8];
dur_lin0(ctxt,proj_weight,proj_weight_scale,proj_bias,h,log_d);
for (int_fast32_t t = 0; t < 8; t++) {
  float d_f32;
  d_f32 = _lrintf((float)(*s_v * expf((float)(log_d[t]))));
  d_f32 = _select_float((float)d_f32, (float)1.0f, (float)1.0f, (float)d_f32);
  d[t] = (int32_t)(_select_float((float)80.0f, (float)d_f32, (float)80.0f, (float)d_f32));
}
}

// tok_cat0(
//     out : f32[48, 8] @DRAM,
//     c1_cache : f32[3, 48, 2 * 2] @DRAM,
//     b : index,
//     c1_win : f32[48, 12] @DRAM
// )
static void tok_cat0( void *ctxt, const float* out, float* c1_cache, int_fast32_t b, float* c1_win ) {
EXO_ASSUME(0 <= b);
EXO_ASSUME(b < 3);
for (int_fast32_t c = 0; c < 48; c++) {
  {
    const float *src_ptr = &c1_cache[(b) * (192) + (c) * 4];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}
  {
    float *dst_ptr = &c1_win[(c) * (12)];
    __asm__ volatile("ee.vst.128.ip q0, %1, 0" : "=m"(*(float (*)[4])dst_ptr) : "r"(dst_ptr));
}
  {
    const float *src_ptr = &out[(c) * 8];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}
  {
    float *dst_ptr = &c1_win[(c) * (12) + 4];
    __asm__ volatile("ee.vst.128.ip q0, %1, 0" : "=m"(*(float (*)[4])dst_ptr) : "r"(dst_ptr));
}
  {
    const float *src_ptr = &out[(c) * 8 + 4];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}
  {
    float *dst_ptr = &c1_win[(c) * (12) + 8];
    __asm__ volatile("ee.vst.128.ip q0, %1, 0" : "=m"(*(float (*)[4])dst_ptr) : "r"(dst_ptr));
}
  {
    const float *src_ptr = &c1_win[(c) * (12) + 8];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}
  {
    float *dst_ptr = &c1_cache[(b) * (192) + (c) * 4];
    __asm__ volatile("ee.vst.128.ip q0, %1, 0" : "=m"(*(float (*)[4])dst_ptr) : "r"(dst_ptr));
}
}
}

// tok_cat1(
//     c2_cache : f32[3, 48, 2 * 2] @DRAM,
//     b : index,
//     c2_win : f32[48, 12] @DRAM,
//     a : f32[48, 8] @DRAM
// )
static void tok_cat1( void *ctxt, float* c2_cache, int_fast32_t b, float* c2_win, const float* a ) {
EXO_ASSUME(0 <= b);
EXO_ASSUME(b < 3);
for (int_fast32_t c = 0; c < 48; c++) {
  {
    const float *src_ptr = &c2_cache[(b) * (192) + (c) * 4];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}
  {
    float *dst_ptr = &c2_win[(c) * (12)];
    __asm__ volatile("ee.vst.128.ip q0, %1, 0" : "=m"(*(float (*)[4])dst_ptr) : "r"(dst_ptr));
}
  {
    const float *src_ptr = &a[(c) * 8];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}
  {
    float *dst_ptr = &c2_win[(c) * (12) + 4];
    __asm__ volatile("ee.vst.128.ip q0, %1, 0" : "=m"(*(float (*)[4])dst_ptr) : "r"(dst_ptr));
}
  {
    const float *src_ptr = &a[(c) * 8 + 4];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}
  {
    float *dst_ptr = &c2_win[(c) * (12) + 8];
    __asm__ volatile("ee.vst.128.ip q0, %1, 0" : "=m"(*(float (*)[4])dst_ptr) : "r"(dst_ptr));
}
  {
    const float *src_ptr = &c2_win[(c) * (12) + 8];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}
  {
    float *dst_ptr = &c2_cache[(b) * (192) + (c) * 4];
    __asm__ volatile("ee.vst.128.ip q0, %1, 0" : "=m"(*(float (*)[4])dst_ptr) : "r"(dst_ptr));
}
}
}

// tok_conv0(
//     c1_weight : i8[3, 48, 5, 48] @DRAM,
//     c1_weight_scale : f32[3, 48] @DRAM,
//     c1_bias : f32[3, 48] @DRAM,
//     b : index,
//     c1_win : f32[48, 2 * 2 + 8] @DRAM,
//     a : f32[48, 8] @DRAM
// )
static void tok_conv0( void *ctxt, const int8_t* c1_weight, const float* c1_weight_scale, const float* c1_bias, int_fast32_t b, const float* c1_win, float* a ) {
EXO_ASSUME(0 <= b);
EXO_ASSUME(b < 3);
static int8_t __attribute__((aligned(16))) x_i8[12 * 48];
static float __attribute__((aligned(16))) x_scale[12];
static float __attribute__((aligned(16))) amax[12];
static float __attribute__((aligned(16))) inv_scale[12];
for (int_fast32_t to_a = 0; to_a < 2; to_a++) {
  float amax_r_0;
  float amax_r_1;
  float amax_r_2;
  float amax_r_3;
  float amax_r_4;
  float amax_r_5;
  amax_r_0 = amax[6 * to_a];
  amax_r_1 = amax[1 + 6 * to_a];
  amax_r_2 = amax[2 + 6 * to_a];
  amax_r_3 = amax[3 + 6 * to_a];
  amax_r_4 = amax[4 + 6 * to_a];
  amax_r_5 = amax[5 + 6 * to_a];
  amax_r_0 = 0.0f;
  amax_r_1 = 0.0f;
  amax_r_2 = 0.0f;
  amax_r_3 = 0.0f;
  amax_r_4 = 0.0f;
  amax_r_5 = 0.0f;
  for (int_fast32_t c = 0; c < 48; c++) {
    float ax;
    ax = fabsf((float)(c1_win[c * 12 + 6 * to_a]));
    amax_r_0 = _select_float((float)amax_r_0, (float)ax, (float)ax, (float)amax_r_0);
    float ax_1;
    ax_1 = fabsf((float)(c1_win[c * 12 + 1 + 6 * to_a]));
    amax_r_1 = _select_float((float)amax_r_1, (float)ax_1, (float)ax_1, (float)amax_r_1);
    float ax_2;
    ax_2 = fabsf((float)(c1_win[c * 12 + 2 + 6 * to_a]));
    amax_r_2 = _select_float((float)amax_r_2, (float)ax_2, (float)ax_2, (float)amax_r_2);
    float ax_3;
    ax_3 = fabsf((float)(c1_win[c * 12 + 3 + 6 * to_a]));
    amax_r_3 = _select_float((float)amax_r_3, (float)ax_3, (float)ax_3, (float)amax_r_3);
    float ax_4;
    ax_4 = fabsf((float)(c1_win[c * 12 + 4 + 6 * to_a]));
    amax_r_4 = _select_float((float)amax_r_4, (float)ax_4, (float)ax_4, (float)amax_r_4);
    float ax_5;
    ax_5 = fabsf((float)(c1_win[c * 12 + 5 + 6 * to_a]));
    amax_r_5 = _select_float((float)amax_r_5, (float)ax_5, (float)ax_5, (float)amax_r_5);
  }
  amax[6 * to_a] = amax_r_0;
  amax[1 + 6 * to_a] = amax_r_1;
  amax[2 + 6 * to_a] = amax_r_2;
  amax[3 + 6 * to_a] = amax_r_3;
  amax[4 + 6 * to_a] = amax_r_4;
  amax[5 + 6 * to_a] = amax_r_5;
}
for (int_fast32_t t = 0; t < 12; t++) {
  inv_scale[t] = _select_float((float)0.0f, (float)amax[t], (float)127.0f / amax[t], (float)0.0f);
  x_scale[t] = amax[t] / 127.0f;
}
for (int_fast32_t to_q = 0; to_q < 3; to_q++) {
  float is_r_0;
  float is_r_1;
  float is_r_2;
  float is_r_3;
  is_r_0 = inv_scale[4 * to_q];
  is_r_1 = inv_scale[1 + 4 * to_q];
  is_r_2 = inv_scale[2 + 4 * to_q];
  is_r_3 = inv_scale[3 + 4 * to_q];
  for (int_fast32_t c = 0; c < 48; c++) {
    int32_t q;
    q = (int32_t)(_lrintf((float)(c1_win[c * 12 + 4 * to_q] * is_r_0)));
    x_i8[4 * to_q * 48 + c] = (int8_t)(_clamps((int32_t)(q)));
    int32_t q_1;
    q_1 = (int32_t)(_lrintf((float)(c1_win[c * 12 + 1 + 4 * to_q] * is_r_1)));
    x_i8[(1 + 4 * to_q) * 48 + c] = (int8_t)(_clamps((int32_t)(q_1)));
    int32_t q_2;
    q_2 = (int32_t)(_lrintf((float)(c1_win[c * 12 + 2 + 4 * to_q] * is_r_2)));
    x_i8[(2 + 4 * to_q) * 48 + c] = (int8_t)(_clamps((int32_t)(q_2)));
    int32_t q_3;
    q_3 = (int32_t)(_lrintf((float)(c1_win[c * 12 + 3 + 4 * to_q] * is_r_3)));
    x_i8[(3 + 4 * to_q) * 48 + c] = (int8_t)(_clamps((int32_t)(q_3)));
  }
}
for (int_fast32_t o = 0; o < 48; o++) {
  static float __attribute__((aligned(16))) acc[8];
  {
    const int8_t *src_ptr = &c1_weight[(b) * (11520) + (o) * (240)];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c1_weight[(b) * (11520) + (o) * (240) + 16];
    __asm__ volatile("ee.vld.128.ip q1, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c1_weight[(b) * (11520) + (o) * (240) + 32];
    __asm__ volatile("ee.vld.128.ip q2, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c1_weight[(b) * (11520) + (o) * (240) + 48];
    __asm__ volatile("ee.vld.128.ip q3, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c1_weight[(b) * (11520) + (o) * (240) + 48 + 16];
    __asm__ volatile("ee.vld.128.ip q4, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c1_weight[(b) * (11520) + (o) * (240) + 48 + 32];
    __asm__ volatile("ee.vld.128.ip q5, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  for (int_fast32_t t = 0; t < 8; t++) {
    float a_t;
    a_t = 0.0f;
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(t) * (48)];
    __asm__ volatile("ee.vld.128.ip q6, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(t) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q0, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(t) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q6, %0, 0, q1, q7" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(1 + t) * (48)];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q2, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    float dot_f32;
    int32_t dot_r;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r)));
    dot_f32 = (float)(dot_r);
    a_t += dot_f32 * x_scale[t];
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(1 + t) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q6, %0, 0, q3, q7" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(1 + t) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q4, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    __asm__ volatile("ee.vmulas.s8.accx q5, q7");
    float dot_f32_1;
    int32_t dot_r_1;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r_1)));
    dot_f32_1 = (float)(dot_r_1);
    a_t += dot_f32_1 * x_scale[1 + t];
    acc[t] = a_t;
  }
  {
    const int8_t *src_ptr = &c1_weight[(b) * (11520) + (o) * (240) + (2) * (48)];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c1_weight[(b) * (11520) + (o) * (240) + (2) * (48) + 16];
    __asm__ volatile("ee.vld.128.ip q1, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c1_weight[(b) * (11520) + (o) * (240) + (2) * (48) + 32];
    __asm__ volatile("ee.vld.128.ip q2, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c1_weight[(b) * (11520) + (o) * (240) + (3) * (48)];
    __asm__ volatile("ee.vld.128.ip q3, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c1_weight[(b) * (11520) + (o) * (240) + (3) * (48) + 16];
    __asm__ volatile("ee.vld.128.ip q4, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c1_weight[(b) * (11520) + (o) * (240) + (3) * (48) + 32];
    __asm__ volatile("ee.vld.128.ip q5, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  for (int_fast32_t t = 0; t < 8; t++) {
    float a_t;
    a_t = acc[t];
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(2 + t) * (48)];
    __asm__ volatile("ee.vld.128.ip q6, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(2 + t) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q0, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(2 + t) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q6, %0, 0, q1, q7" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(3 + t) * (48)];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q2, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    float dot_f32;
    int32_t dot_r;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r)));
    dot_f32 = (float)(dot_r);
    a_t += dot_f32 * x_scale[2 + t];
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(3 + t) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q6, %0, 0, q3, q7" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(3 + t) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q4, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    __asm__ volatile("ee.vmulas.s8.accx q5, q7");
    float dot_f32_1;
    int32_t dot_r_1;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r_1)));
    dot_f32_1 = (float)(dot_r_1);
    a_t += dot_f32_1 * x_scale[3 + t];
    acc[t] = a_t;
  }
  float ws_o;
  ws_o = c1_weight_scale[b * 48 + o];
  float b_o;
  b_o = c1_bias[b * 48 + o];
  {
    const int8_t *src_ptr = &c1_weight[(b) * (11520) + (o) * (240) + (4) * (48)];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c1_weight[(b) * (11520) + (o) * (240) + (4) * (48) + 16];
    __asm__ volatile("ee.vld.128.ip q1, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c1_weight[(b) * (11520) + (o) * (240) + (4) * (48) + 32];
    __asm__ volatile("ee.vld.128.ip q2, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  for (int_fast32_t to = 0; to < 4; to++) {
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(4 + 2 * to) * (48)];
    __asm__ volatile("ee.vld.128.ip q3, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(4 + 2 * to) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q4, %0, 0, q0, q3" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(4 + 2 * to) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q3, %0, 0, q1, q4" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(5 + 2 * to) * (48)];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q4, %0, 0, q2, q3" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    float dot_f32;
    int32_t dot_r;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r)));
    dot_f32 = (float)(dot_r);
    acc[2 * to] += dot_f32 * x_scale[4 + 2 * to];
    float out_v;
    out_v = acc[2 * to] * ws_o;
    out_v += b_o;
    out_v = _select_float((float)out_v, (float)0.0f, (float)0.0f, (float)out_v);
    a[o * 8 + 2 * to] = out_v;
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(5 + 2 * to) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q3, %0, 0, q0, q4" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(5 + 2 * to) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q4, %0, 0, q1, q3" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    __asm__ volatile("ee.vmulas.s8.accx q2, q4");
    float dot_f32_1;
    int32_t dot_r_1;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r_1)));
    dot_f32_1 = (float)(dot_r_1);
    acc[1 + 2 * to] += dot_f32_1 * x_scale[5 + 2 * to];
    float out_v_1;
    out_v_1 = acc[1 + 2 * to] * ws_o;
    out_v_1 += b_o;
    out_v_1 = _select_float((float)out_v_1, (float)0.0f, (float)0.0f, (float)out_v_1);
    a[o * 8 + 1 + 2 * to] = out_v_1;
  }
}
}

// tok_conv1(
//     c2_weight : i8[3, 48, 5, 48] @DRAM,
//     c2_weight_scale : f32[3, 48] @DRAM,
//     c2_bias : f32[3, 48] @DRAM,
//     b : index,
//     c2_win : f32[48, 12] @DRAM,
//     y : f32[48, 8] @DRAM
// )
static void tok_conv1( void *ctxt, const int8_t* c2_weight, const float* c2_weight_scale, const float* c2_bias, int_fast32_t b, const float* c2_win, float* y ) {
EXO_ASSUME(0 <= b);
EXO_ASSUME(b < 3);
static int8_t __attribute__((aligned(16))) x_i8[12 * 48];
static float __attribute__((aligned(16))) x_scale[12];
static float __attribute__((aligned(16))) amax[12];
static float __attribute__((aligned(16))) inv_scale[12];
for (int_fast32_t to_a = 0; to_a < 2; to_a++) {
  float amax_r_0;
  float amax_r_1;
  float amax_r_2;
  float amax_r_3;
  float amax_r_4;
  float amax_r_5;
  amax_r_0 = amax[6 * to_a];
  amax_r_1 = amax[1 + 6 * to_a];
  amax_r_2 = amax[2 + 6 * to_a];
  amax_r_3 = amax[3 + 6 * to_a];
  amax_r_4 = amax[4 + 6 * to_a];
  amax_r_5 = amax[5 + 6 * to_a];
  amax_r_0 = 0.0f;
  amax_r_1 = 0.0f;
  amax_r_2 = 0.0f;
  amax_r_3 = 0.0f;
  amax_r_4 = 0.0f;
  amax_r_5 = 0.0f;
  for (int_fast32_t c = 0; c < 48; c++) {
    float ax;
    ax = fabsf((float)(c2_win[c * 12 + 6 * to_a]));
    amax_r_0 = _select_float((float)amax_r_0, (float)ax, (float)ax, (float)amax_r_0);
    float ax_1;
    ax_1 = fabsf((float)(c2_win[c * 12 + 1 + 6 * to_a]));
    amax_r_1 = _select_float((float)amax_r_1, (float)ax_1, (float)ax_1, (float)amax_r_1);
    float ax_2;
    ax_2 = fabsf((float)(c2_win[c * 12 + 2 + 6 * to_a]));
    amax_r_2 = _select_float((float)amax_r_2, (float)ax_2, (float)ax_2, (float)amax_r_2);
    float ax_3;
    ax_3 = fabsf((float)(c2_win[c * 12 + 3 + 6 * to_a]));
    amax_r_3 = _select_float((float)amax_r_3, (float)ax_3, (float)ax_3, (float)amax_r_3);
    float ax_4;
    ax_4 = fabsf((float)(c2_win[c * 12 + 4 + 6 * to_a]));
    amax_r_4 = _select_float((float)amax_r_4, (float)ax_4, (float)ax_4, (float)amax_r_4);
    float ax_5;
    ax_5 = fabsf((float)(c2_win[c * 12 + 5 + 6 * to_a]));
    amax_r_5 = _select_float((float)amax_r_5, (float)ax_5, (float)ax_5, (float)amax_r_5);
  }
  amax[6 * to_a] = amax_r_0;
  amax[1 + 6 * to_a] = amax_r_1;
  amax[2 + 6 * to_a] = amax_r_2;
  amax[3 + 6 * to_a] = amax_r_3;
  amax[4 + 6 * to_a] = amax_r_4;
  amax[5 + 6 * to_a] = amax_r_5;
}
for (int_fast32_t t = 0; t < 12; t++) {
  inv_scale[t] = _select_float((float)0.0f, (float)amax[t], (float)127.0f / amax[t], (float)0.0f);
  x_scale[t] = amax[t] / 127.0f;
}
for (int_fast32_t to_q = 0; to_q < 3; to_q++) {
  float is_r_0;
  float is_r_1;
  float is_r_2;
  float is_r_3;
  is_r_0 = inv_scale[4 * to_q];
  is_r_1 = inv_scale[1 + 4 * to_q];
  is_r_2 = inv_scale[2 + 4 * to_q];
  is_r_3 = inv_scale[3 + 4 * to_q];
  for (int_fast32_t c = 0; c < 48; c++) {
    int32_t q;
    q = (int32_t)(_lrintf((float)(c2_win[c * 12 + 4 * to_q] * is_r_0)));
    x_i8[4 * to_q * 48 + c] = (int8_t)(_clamps((int32_t)(q)));
    int32_t q_1;
    q_1 = (int32_t)(_lrintf((float)(c2_win[c * 12 + 1 + 4 * to_q] * is_r_1)));
    x_i8[(1 + 4 * to_q) * 48 + c] = (int8_t)(_clamps((int32_t)(q_1)));
    int32_t q_2;
    q_2 = (int32_t)(_lrintf((float)(c2_win[c * 12 + 2 + 4 * to_q] * is_r_2)));
    x_i8[(2 + 4 * to_q) * 48 + c] = (int8_t)(_clamps((int32_t)(q_2)));
    int32_t q_3;
    q_3 = (int32_t)(_lrintf((float)(c2_win[c * 12 + 3 + 4 * to_q] * is_r_3)));
    x_i8[(3 + 4 * to_q) * 48 + c] = (int8_t)(_clamps((int32_t)(q_3)));
  }
}
for (int_fast32_t o = 0; o < 48; o++) {
  static float __attribute__((aligned(16))) acc[8];
  {
    const int8_t *src_ptr = &c2_weight[(b) * (11520) + (o) * (240)];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c2_weight[(b) * (11520) + (o) * (240) + 16];
    __asm__ volatile("ee.vld.128.ip q1, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c2_weight[(b) * (11520) + (o) * (240) + 32];
    __asm__ volatile("ee.vld.128.ip q2, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c2_weight[(b) * (11520) + (o) * (240) + 48];
    __asm__ volatile("ee.vld.128.ip q3, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c2_weight[(b) * (11520) + (o) * (240) + 48 + 16];
    __asm__ volatile("ee.vld.128.ip q4, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c2_weight[(b) * (11520) + (o) * (240) + 48 + 32];
    __asm__ volatile("ee.vld.128.ip q5, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  for (int_fast32_t t = 0; t < 8; t++) {
    float a_t;
    a_t = 0.0f;
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(t) * (48)];
    __asm__ volatile("ee.vld.128.ip q6, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(t) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q0, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(t) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q6, %0, 0, q1, q7" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(1 + t) * (48)];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q2, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    float dot_f32;
    int32_t dot_r;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r)));
    dot_f32 = (float)(dot_r);
    a_t += dot_f32 * x_scale[t];
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(1 + t) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q6, %0, 0, q3, q7" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(1 + t) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q4, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    __asm__ volatile("ee.vmulas.s8.accx q5, q7");
    float dot_f32_1;
    int32_t dot_r_1;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r_1)));
    dot_f32_1 = (float)(dot_r_1);
    a_t += dot_f32_1 * x_scale[1 + t];
    acc[t] = a_t;
  }
  {
    const int8_t *src_ptr = &c2_weight[(b) * (11520) + (o) * (240) + (2) * (48)];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c2_weight[(b) * (11520) + (o) * (240) + (2) * (48) + 16];
    __asm__ volatile("ee.vld.128.ip q1, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c2_weight[(b) * (11520) + (o) * (240) + (2) * (48) + 32];
    __asm__ volatile("ee.vld.128.ip q2, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c2_weight[(b) * (11520) + (o) * (240) + (3) * (48)];
    __asm__ volatile("ee.vld.128.ip q3, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c2_weight[(b) * (11520) + (o) * (240) + (3) * (48) + 16];
    __asm__ volatile("ee.vld.128.ip q4, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c2_weight[(b) * (11520) + (o) * (240) + (3) * (48) + 32];
    __asm__ volatile("ee.vld.128.ip q5, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  for (int_fast32_t t = 0; t < 8; t++) {
    float a_t;
    a_t = acc[t];
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(2 + t) * (48)];
    __asm__ volatile("ee.vld.128.ip q6, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(2 + t) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q0, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(2 + t) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q6, %0, 0, q1, q7" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(3 + t) * (48)];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q2, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    float dot_f32;
    int32_t dot_r;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r)));
    dot_f32 = (float)(dot_r);
    a_t += dot_f32 * x_scale[2 + t];
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(3 + t) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q6, %0, 0, q3, q7" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(3 + t) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q7, %0, 0, q4, q6" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    __asm__ volatile("ee.vmulas.s8.accx q5, q7");
    float dot_f32_1;
    int32_t dot_r_1;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r_1)));
    dot_f32_1 = (float)(dot_r_1);
    a_t += dot_f32_1 * x_scale[3 + t];
    acc[t] = a_t;
  }
  float ws_o;
  ws_o = c2_weight_scale[b * 48 + o];
  float b_o;
  b_o = c2_bias[b * 48 + o];
  {
    const int8_t *src_ptr = &c2_weight[(b) * (11520) + (o) * (240) + (4) * (48)];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c2_weight[(b) * (11520) + (o) * (240) + (4) * (48) + 16];
    __asm__ volatile("ee.vld.128.ip q1, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  {
    const int8_t *src_ptr = &c2_weight[(b) * (11520) + (o) * (240) + (4) * (48) + 32];
    __asm__ volatile("ee.vld.128.ip q2, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
  for (int_fast32_t to = 0; to < 4; to++) {
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(4 + 2 * to) * (48)];
    __asm__ volatile("ee.vld.128.ip q3, %0, 0" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(4 + 2 * to) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q4, %0, 0, q0, q3" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(4 + 2 * to) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q3, %0, 0, q1, q4" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(5 + 2 * to) * (48)];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q4, %0, 0, q2, q3" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    float dot_f32;
    int32_t dot_r;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r)));
    dot_f32 = (float)(dot_r);
    acc[2 * to] += dot_f32 * x_scale[4 + 2 * to];
    float out_v;
    out_v = acc[2 * to] * ws_o;
    out_v += b_o;
    y[o * 8 + 2 * to] = out_v;
    __asm__ volatile("ee.zero.accx");
    {
    const int8_t *src_ptr = &x_i8[(5 + 2 * to) * (48) + 16];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q3, %0, 0, q0, q4" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    {
    const int8_t *src_ptr = &x_i8[(5 + 2 * to) * (48) + 32];
    __asm__ volatile("ee.vmulas.s8.accx.ld.ip q4, %0, 0, q1, q3" :: "r"(src_ptr), "m"(*(const int8_t (*)[16])src_ptr));
}
    __asm__ volatile("ee.vmulas.s8.accx q2, q4");
    float dot_f32_1;
    int32_t dot_r_1;
    __asm__ volatile("rur.accx_0 %0" : "=r"(*(&dot_r_1)));
    dot_f32_1 = (float)(dot_r_1);
    acc[1 + 2 * to] += dot_f32_1 * x_scale[5 + 2 * to];
    float out_v_1;
    out_v_1 = acc[1 + 2 * to] * ws_o;
    out_v_1 += b_o;
    y[o * 8 + 1 + 2 * to] = out_v_1;
  }
}
}

// tok_cp0(
//     x : f32[48, 8] @DRAM,
//     out : f32[48, 8] @DRAM
// )
static void tok_cp0( void *ctxt, const float* x, float* out ) {
for (int_fast32_t c = 0; c < 48; c++) {
  {
    const float *src_ptr = &x[(c) * 8];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}
  {
    float *dst_ptr = &out[(c) * 8];
    __asm__ volatile("ee.vst.128.ip q0, %1, 0" : "=m"(*(float (*)[4])dst_ptr) : "r"(dst_ptr));
}
  {
    const float *src_ptr = &x[(c) * 8 + 4];
    __asm__ volatile("ee.vld.128.ip q0, %0, 0" :: "r"(src_ptr), "m"(*(const float (*)[4])src_ptr));
}
  {
    float *dst_ptr = &out[(c) * 8 + 4];
    __asm__ volatile("ee.vst.128.ip q0, %1, 0" : "=m"(*(float (*)[4])dst_ptr) : "r"(dst_ptr));
}
}
}

// tok_ln0(
//     norm_weight : f32[3, 48] @DRAM,
//     norm_bias : f32[3, 48] @DRAM,
//     c_f32 : f32 @DRAM,
//     b : index,
//     y : f32[48, 8] @DRAM
// )
static void tok_ln0( void *ctxt, const float* norm_weight, const float* norm_bias, const float* c_f32, int_fast32_t b, float* y ) {
EXO_ASSUME(0 <= b);
EXO_ASSUME(b < 3);
static float __attribute__((aligned(16))) mean[8];
static float __attribute__((aligned(16))) var[8];
static float __attribute__((aligned(16))) rstd[8];
float mean_r_0;
float mean_r_1;
float mean_r_2;
float mean_r_3;
float mean_r_4;
float mean_r_5;
float mean_r_6;
float mean_r_7;
mean_r_0 = mean[0];
mean_r_1 = mean[1];
mean_r_2 = mean[2];
mean_r_3 = mean[3];
mean_r_4 = mean[4];
mean_r_5 = mean[5];
mean_r_6 = mean[6];
mean_r_7 = mean[7];
mean_r_0 = 0.0f;
mean_r_1 = 0.0f;
mean_r_2 = 0.0f;
mean_r_3 = 0.0f;
mean_r_4 = 0.0f;
mean_r_5 = 0.0f;
mean_r_6 = 0.0f;
mean_r_7 = 0.0f;
for (int_fast32_t c = 0; c < 48; c++) {
  mean_r_0 += y[c * 8];
  mean_r_1 += y[c * 8 + 1];
  mean_r_2 += y[c * 8 + 2];
  mean_r_3 += y[c * 8 + 3];
  mean_r_4 += y[c * 8 + 4];
  mean_r_5 += y[c * 8 + 5];
  mean_r_6 += y[c * 8 + 6];
  mean_r_7 += y[c * 8 + 7];
}
mean[0] = mean_r_0;
mean[1] = mean_r_1;
mean[2] = mean_r_2;
mean[3] = mean_r_3;
mean[4] = mean_r_4;
mean[5] = mean_r_5;
mean[6] = mean_r_6;
mean[7] = mean_r_7;
for (int_fast32_t t = 0; t < 8; t++) {
  mean[t] = mean[t] / *c_f32;
}
for (int_fast32_t to2 = 0; to2 < 2; to2++) {
  float var_r_0;
  float var_r_1;
  float var_r_2;
  float var_r_3;
  var_r_0 = var[4 * to2];
  var_r_1 = var[1 + 4 * to2];
  var_r_2 = var[2 + 4 * to2];
  var_r_3 = var[3 + 4 * to2];
  var_r_0 = 0.0f;
  var_r_1 = 0.0f;
  var_r_2 = 0.0f;
  var_r_3 = 0.0f;
  float mean_v_0;
  float mean_v_1;
  float mean_v_2;
  float mean_v_3;
  mean_v_0 = mean[4 * to2];
  mean_v_1 = mean[1 + 4 * to2];
  mean_v_2 = mean[2 + 4 * to2];
  mean_v_3 = mean[3 + 4 * to2];
  for (int_fast32_t c = 0; c < 48; c++) {
    var_r_0 += (y[c * 8 + 4 * to2] - mean_v_0) * (y[c * 8 + 4 * to2] - mean_v_0);
    var_r_1 += (y[c * 8 + 1 + 4 * to2] - mean_v_1) * (y[c * 8 + 1 + 4 * to2] - mean_v_1);
    var_r_2 += (y[c * 8 + 2 + 4 * to2] - mean_v_2) * (y[c * 8 + 2 + 4 * to2] - mean_v_2);
    var_r_3 += (y[c * 8 + 3 + 4 * to2] - mean_v_3) * (y[c * 8 + 3 + 4 * to2] - mean_v_3);
  }
  var[4 * to2] = var_r_0;
  var[1 + 4 * to2] = var_r_1;
  var[2 + 4 * to2] = var_r_2;
  var[3 + 4 * to2] = var_r_3;
}
for (int_fast32_t t = 0; t < 8; t++) {
  var[t] = var[t] / *c_f32;
  rstd[t] = 1.0f / sqrtf((float)(var[t] + 1e-05f));
}
for (int_fast32_t to4 = 0; to4 < 2; to4++) {
  float mean_n_0;
  float mean_n_1;
  float mean_n_2;
  float mean_n_3;
  mean_n_0 = mean[4 * to4];
  mean_n_1 = mean[1 + 4 * to4];
  mean_n_2 = mean[2 + 4 * to4];
  mean_n_3 = mean[3 + 4 * to4];
  float rstd_n_0;
  float rstd_n_1;
  float rstd_n_2;
  float rstd_n_3;
  rstd_n_0 = rstd[4 * to4];
  rstd_n_1 = rstd[1 + 4 * to4];
  rstd_n_2 = rstd[2 + 4 * to4];
  rstd_n_3 = rstd[3 + 4 * to4];
  for (int_fast32_t c = 0; c < 48; c++) {
    y[c * 8 + 4 * to4] = (y[c * 8 + 4 * to4] - mean_n_0) * rstd_n_0 * norm_weight[b * 48 + c] + norm_bias[b * 48 + c];
    y[c * 8 + 1 + 4 * to4] = (y[c * 8 + 1 + 4 * to4] - mean_n_1) * rstd_n_1 * norm_weight[b * 48 + c] + norm_bias[b * 48 + c];
    y[c * 8 + 2 + 4 * to4] = (y[c * 8 + 2 + 4 * to4] - mean_n_2) * rstd_n_2 * norm_weight[b * 48 + c] + norm_bias[b * 48 + c];
    y[c * 8 + 3 + 4 * to4] = (y[c * 8 + 3 + 4 * to4] - mean_n_3) * rstd_n_3 * norm_weight[b * 48 + c] + norm_bias[b * 48 + c];
  }
}
}

// tok_res0(
//     out : f32[48, 8] @DRAM,
//     one : f32 @DRAM,
//     c1_win : f32[48, 12] @DRAM,
//     y : f32[48, 8] @DRAM
// )
static void tok_res0( void *ctxt, float* out, const float* one, const float* c1_win, const float* y ) {
for (int_fast32_t c = 0; c < 48; c++) {
  for (int_fast32_t io = 0; io < 2; io++) {
    float out_v;
    out_v = c1_win[c * 12 + 4 * io];
    out_v += *one * y[c * 8 + 4 * io];
    out[c * 8 + 4 * io] = out_v;
    float out_v_1;
    out_v_1 = c1_win[c * 12 + 1 + 4 * io];
    out_v_1 += *one * y[c * 8 + 1 + 4 * io];
    out[c * 8 + 1 + 4 * io] = out_v_1;
    float out_v_2;
    out_v_2 = c1_win[c * 12 + 2 + 4 * io];
    out_v_2 += *one * y[c * 8 + 2 + 4 * io];
    out[c * 8 + 2 + 4 * io] = out_v_2;
    float out_v_3;
    out_v_3 = c1_win[c * 12 + 3 + 4 * io];
    out_v_3 += *one * y[c * 8 + 3 + 4 * io];
    out[c * 8 + 3 + 4 * io] = out_v_3;
  }
}
}

