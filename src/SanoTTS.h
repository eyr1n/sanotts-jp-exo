#pragma once

#include <array>
#include <cstdint>
#include <span>

#include "StreamingISTFT.h"

class SanoTTS {
public:
  static constexpr int SAMPLE_RATE = 22050;
  static constexpr int CHUNK = 8;
  static constexpr float SPEED = 1.2187f;
  static constexpr int MAX_IDS = 350;
  static constexpr int MAX_PULL_SAMPLES = (CHUNK + 2) * StreamingISTFT::HOP;

  void init(std::span<const uint8_t> blob);
  bool begin(std::span<const int32_t> ids, float speed = SPEED);
  std::span<const float> pull();

private:
  static constexpr int HOP = StreamingISTFT::HOP;
  static constexpr int VOCAB = 57;
  static constexpr int POS_MAX = 88;
  static constexpr int C_DIM = 40;
  static constexpr int SPEC = 3 * StreamingISTFT::BINS;
  static constexpr int DUR_W = 32;
  static constexpr int DUR_BLOCKS = 3;
  static constexpr int AC_W = 48;
  static constexpr int AC_TOK_BLOCKS = 3;
  static constexpr int AC_FRM_BLOCKS = 5;
  static constexpr int BLOCK_PAD = 2;
  static constexpr int DEC_W = 76;
  static constexpr int DEC_BLOCKS = 5;
  static constexpr int DEC_INP_PAD = 1;
  static constexpr int DEC_DW_PAD = 3;

  static constexpr int DUR_LATENCY = DUR_BLOCKS * 2 * BLOCK_PAD;
  static constexpr int TOK_LATENCY = AC_TOK_BLOCKS * 2 * BLOCK_PAD;
  static constexpr int AC_LATENCY = AC_FRM_BLOCKS * 2 * BLOCK_PAD;
  static constexpr int DEC_LATENCY = DEC_INP_PAD + DEC_BLOCKS * DEC_DW_PAD;
  static constexpr int LATENCY = AC_LATENCY + DEC_LATENCY;
  static constexpr int TOK_GROUPS = 2;

  struct DurationState {
    alignas(16) std::array<float, DUR_BLOCKS * DUR_W * 2 * BLOCK_PAD> c1_cache;
    alignas(16) std::array<float, DUR_BLOCKS * DUR_W * 2 * BLOCK_PAD> c2_cache;
    alignas(16) std::array<float, DUR_W * CHUNK> x;
    alignas(16) std::array<int32_t, CHUNK> d;
  };

  struct StreamState {
    alignas(16) std::array<float, AC_TOK_BLOCKS * AC_W * 2 * BLOCK_PAD> tok_c1_cache;
    alignas(16) std::array<float, AC_TOK_BLOCKS * AC_W * 2 * BLOCK_PAD> tok_c2_cache;
    alignas(16) std::array<float, AC_FRM_BLOCKS * AC_W * 2 * BLOCK_PAD> frm_c1_cache;
    alignas(16) std::array<float, AC_FRM_BLOCKS * AC_W * 2 * BLOCK_PAD> frm_c2_cache;
    alignas(16) std::array<std::array<float, AC_W * CHUNK>, TOK_GROUPS> tokens;
    alignas(16) std::array<float, AC_W * CHUNK> x;
    alignas(16) std::array<float, C_DIM * CHUNK> c;

    alignas(16) std::array<float, C_DIM * 2 * DEC_INP_PAD> inp_cache;
    alignas(16) std::array<float, DEC_BLOCKS * DEC_W * 2 * DEC_DW_PAD> dw_cache;
    alignas(16) std::array<float, DEC_BLOCKS * C_DIM * DEC_DW_PAD> c_cache;
    alignas(16) std::array<float, SPEC * CHUNK> spec;

    StreamingISTFT istft;
    std::array<float, MAX_PULL_SAMPLES> obuf;

    int tok_groups;
    int lr_phoneme;
    int lr_pos;
    int pushed;
    int emitted;
  };

  const float *dur_emb_;
  const int8_t *dur_c1_w_;
  const float *dur_c1_s_;
  const float *dur_c1_b_;
  const int8_t *dur_c2_w_;
  const float *dur_c2_s_;
  const float *dur_c2_b_;
  const float *dur_norm_w_;
  const float *dur_norm_b_;
  const float *dur_gamma_;
  const int8_t *dur_proj_w_;
  const float *dur_proj_s_;
  const float *dur_proj_b_;

  const float *ac_emb_;
  const float *ac_pos_;
  const int8_t *tok_c1_w_;
  const float *tok_c1_s_;
  const float *tok_c1_b_;
  const int8_t *tok_c2_w_;
  const float *tok_c2_s_;
  const float *tok_c2_b_;
  const float *tok_norm_w_;
  const float *tok_norm_b_;
  const int8_t *frm_c1_w_;
  const float *frm_c1_s_;
  const float *frm_c1_b_;
  const int8_t *frm_c2_w_;
  const float *frm_c2_s_;
  const float *frm_c2_b_;
  const float *frm_norm_w_;
  const float *frm_norm_b_;
  const int8_t *ac_out_w_;
  const float *ac_out_s_;

  const int8_t *dec_inp_w_;
  const float *dec_inp_s_;
  const float *dec_inp_b_;
  const int8_t *dec_dw_w_;
  const float *dec_dw_s_;
  const int8_t *dec_cdown_w_;
  const float *dec_cdown_s_;
  const float *dec_cdown_b_;
  const int8_t *dec_cup_w_;
  const float *dec_cup_s_;
  const float *dec_cup_b_;
  const int8_t *dec_pw1_w_;
  const float *dec_pw1_s_;
  const float *dec_pw1_b_;
  const int8_t *dec_pw2_w_;
  const float *dec_pw2_s_;
  const float *dec_pw2_b_;
  const float *dec_gamma_;
  const int8_t *dec_hdown_w_;
  const float *dec_hdown_s_;
  const float *dec_hdown_b_;
  const int8_t *dec_hout_w_;
  const float *dec_hout_s_;
  const float *dec_hout_b_;

  DurationState dur_;
  StreamState stream_;

  std::span<const int32_t> ids_;
  std::array<int32_t, MAX_IDS> durations_;
  int total_frames_ = 0;

  void advanceTokens();
  int step();
};
