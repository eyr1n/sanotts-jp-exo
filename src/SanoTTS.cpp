#include "SanoTTS.h"

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstring>

#include <esp_heap_caps.h>

#include "model.h"

namespace {

constexpr size_t HEADER_SIZE = 16;
constexpr size_t NAME_LEN = 64;
constexpr size_t ENTRY_SIZE = NAME_LEN + 4 + 4 + 16 + 8 + 8;

std::span<const uint8_t> weight_blob;
uint32_t weight_count = 0;
uint8_t *weight_buf = nullptr;
size_t weight_pos = 0;

void copyTensor(const char *name) {
  for (uint32_t i = 0; i < weight_count; ++i) {
    const uint8_t *e = weight_blob.data() + HEADER_SIZE + i * ENTRY_SIZE;
    if (std::strncmp(reinterpret_cast<const char *>(e), name, NAME_LEN) != 0) {
      continue;
    }
    uint64_t off;
    uint64_t bytes;
    std::memcpy(&off, e + NAME_LEN + 24, sizeof(off));
    std::memcpy(&bytes, e + NAME_LEN + 32, sizeof(bytes));
    std::memcpy(weight_buf + weight_pos, weight_blob.data() + off, bytes);
    weight_pos += bytes;
    return;
  }
}

template <class T> const T *loadTensor(const char *fmt, int n = 0) {
  weight_pos = (weight_pos + 15) & ~static_cast<size_t>(15);
  size_t start = weight_pos;
  if (n == 0) {
    copyTensor(fmt);
  } else {
    for (int i = 0; i < n; ++i) {
      char name[NAME_LEN];
      std::snprintf(name, sizeof(name), fmt, i);
      copyTensor(name);
    }
  }
  return reinterpret_cast<const T *>(weight_buf + start);
}

void embedding(std::span<const int32_t> ids, int offset, const float *weight, int dim, float *out) {
  for (int m = 0; m < SanoTTS::CHUNK; ++m) {
    int i = offset + m;
    bool in = i < static_cast<int>(ids.size());
    for (int c = 0; c < dim; ++c) {
      out[c * SanoTTS::CHUNK + m] = in ? weight[ids[i] * dim + c] : 0.0f;
    }
  }
}

} // namespace

void SanoTTS::init(std::span<const uint8_t> blob) {
  weight_blob = blob;
  std::memcpy(&weight_count, blob.data() + 8, sizeof(weight_count));
  weight_buf = static_cast<uint8_t *>(heap_caps_aligned_alloc(16, blob.size(), MALLOC_CAP_SPIRAM));
  weight_pos = 0;

  dur_emb_ = loadTensor<float>("duration.emb.weight");
  dur_c1_w_ = loadTensor<int8_t>("duration.blocks.%d.c1.weight", DUR_BLOCKS);
  dur_c1_s_ = loadTensor<float>("duration.blocks.%d.c1.weight.scale", DUR_BLOCKS);
  dur_c1_b_ = loadTensor<float>("duration.blocks.%d.c1.bias", DUR_BLOCKS);
  dur_c2_w_ = loadTensor<int8_t>("duration.blocks.%d.c2.weight", DUR_BLOCKS);
  dur_c2_s_ = loadTensor<float>("duration.blocks.%d.c2.weight.scale", DUR_BLOCKS);
  dur_c2_b_ = loadTensor<float>("duration.blocks.%d.c2.bias", DUR_BLOCKS);
  dur_norm_w_ = loadTensor<float>("duration.blocks.%d.norm.weight", DUR_BLOCKS);
  dur_norm_b_ = loadTensor<float>("duration.blocks.%d.norm.bias", DUR_BLOCKS);
  dur_gamma_ = loadTensor<float>("duration.blocks.%d.gamma", DUR_BLOCKS);
  dur_proj_w_ = loadTensor<int8_t>("duration.proj.weight");
  dur_proj_s_ = loadTensor<float>("duration.proj.weight.scale");
  dur_proj_b_ = loadTensor<float>("duration.proj.bias");

  ac_emb_ = loadTensor<float>("acoustic.emb.weight");
  ac_pos_ = loadTensor<float>("acoustic.pos.weight");
  tok_c1_w_ = loadTensor<int8_t>("acoustic.token.%d.c1.weight", AC_TOK_BLOCKS);
  tok_c1_s_ = loadTensor<float>("acoustic.token.%d.c1.weight.scale", AC_TOK_BLOCKS);
  tok_c1_b_ = loadTensor<float>("acoustic.token.%d.c1.bias", AC_TOK_BLOCKS);
  tok_c2_w_ = loadTensor<int8_t>("acoustic.token.%d.c2.weight", AC_TOK_BLOCKS);
  tok_c2_s_ = loadTensor<float>("acoustic.token.%d.c2.weight.scale", AC_TOK_BLOCKS);
  tok_c2_b_ = loadTensor<float>("acoustic.token.%d.c2.bias", AC_TOK_BLOCKS);
  tok_norm_w_ = loadTensor<float>("acoustic.token.%d.norm.weight", AC_TOK_BLOCKS);
  tok_norm_b_ = loadTensor<float>("acoustic.token.%d.norm.bias", AC_TOK_BLOCKS);
  frm_c1_w_ = loadTensor<int8_t>("acoustic.frame.%d.c1.weight", AC_FRM_BLOCKS);
  frm_c1_s_ = loadTensor<float>("acoustic.frame.%d.c1.weight.scale", AC_FRM_BLOCKS);
  frm_c1_b_ = loadTensor<float>("acoustic.frame.%d.c1.bias", AC_FRM_BLOCKS);
  frm_c2_w_ = loadTensor<int8_t>("acoustic.frame.%d.c2.weight", AC_FRM_BLOCKS);
  frm_c2_s_ = loadTensor<float>("acoustic.frame.%d.c2.weight.scale", AC_FRM_BLOCKS);
  frm_c2_b_ = loadTensor<float>("acoustic.frame.%d.c2.bias", AC_FRM_BLOCKS);
  frm_norm_w_ = loadTensor<float>("acoustic.frame.%d.norm.weight", AC_FRM_BLOCKS);
  frm_norm_b_ = loadTensor<float>("acoustic.frame.%d.norm.bias", AC_FRM_BLOCKS);
  ac_out_w_ = loadTensor<int8_t>("acoustic.out.weight");
  ac_out_s_ = loadTensor<float>("acoustic.out.weight.scale");

  dec_inp_w_ = loadTensor<int8_t>("decoder.inp.weight");
  dec_inp_s_ = loadTensor<float>("decoder.inp.weight.scale");
  dec_inp_b_ = loadTensor<float>("decoder.inp.bias");
  dec_dw_w_ = loadTensor<int8_t>("decoder.dw.%d.weight", DEC_BLOCKS);
  dec_dw_s_ = loadTensor<float>("decoder.dw.%d.weight.scale", DEC_BLOCKS);
  dec_cdown_w_ = loadTensor<int8_t>("decoder.cdown.%d.weight", DEC_BLOCKS);
  dec_cdown_s_ = loadTensor<float>("decoder.cdown.%d.weight.scale", DEC_BLOCKS);
  dec_cdown_b_ = loadTensor<float>("decoder.cdown.%d.bias", DEC_BLOCKS);
  dec_cup_w_ = loadTensor<int8_t>("decoder.cup.%d.weight", DEC_BLOCKS);
  dec_cup_s_ = loadTensor<float>("decoder.cup.%d.weight.scale", DEC_BLOCKS);
  dec_cup_b_ = loadTensor<float>("decoder.cup.%d.bias", DEC_BLOCKS);
  dec_pw1_w_ = loadTensor<int8_t>("decoder.pw1.%d.weight", DEC_BLOCKS);
  dec_pw1_s_ = loadTensor<float>("decoder.pw1.%d.weight.scale", DEC_BLOCKS);
  dec_pw1_b_ = loadTensor<float>("decoder.pw1.%d.bias", DEC_BLOCKS);
  dec_pw2_w_ = loadTensor<int8_t>("decoder.pw2.%d.weight", DEC_BLOCKS);
  dec_pw2_s_ = loadTensor<float>("decoder.pw2.%d.weight.scale", DEC_BLOCKS);
  dec_pw2_b_ = loadTensor<float>("decoder.pw2.%d.bias", DEC_BLOCKS);
  dec_gamma_ = loadTensor<float>("decoder.gamma.%d", DEC_BLOCKS);
  dec_hdown_w_ = loadTensor<int8_t>("decoder.hdown.weight");
  dec_hdown_s_ = loadTensor<float>("decoder.hdown.weight.scale");
  dec_hdown_b_ = loadTensor<float>("decoder.hdown.bias");
  dec_hout_w_ = loadTensor<int8_t>("decoder.hout.weight");
  dec_hout_s_ = loadTensor<float>("decoder.hout.weight.scale");
  dec_hout_b_ = loadTensor<float>("decoder.hout.bias");

  StreamingISTFT::init();
}

bool SanoTTS::begin(std::span<const int32_t> ids, float speed) {
  total_frames_ = 0;
  if (ids.empty() || static_cast<int>(ids.size()) > MAX_IDS) {
    return false;
  }
  for (int32_t id : ids) {
    if (id < 0 || id >= VOCAB) {
      return false;
    }
  }
  ids_ = ids;
  int len = static_cast<int>(ids.size());

  std::memset(&dur_, 0, sizeof(dur_));
  for (int i0 = 0; i0 < len + DUR_LATENCY; i0 += CHUNK) {
    embedding(ids, i0, dur_emb_, DUR_W, dur_.x.data());
    sanotts_duration(nullptr, i0, len, &speed, dur_.x.data(), dur_.d.data(), dur_.c1_cache.data(), dur_.c2_cache.data(),
                     dur_c1_w_, dur_c1_s_, dur_c1_b_, dur_c2_w_, dur_c2_s_, dur_c2_b_, dur_norm_w_, dur_norm_b_,
                     dur_gamma_, dur_proj_w_, dur_proj_s_, dur_proj_b_);
    for (int m = 0; m < CHUNK; ++m) {
      int i = i0 - DUR_LATENCY + m;
      if (i >= 0 && i < len) {
        durations_[i] = dur_.d[m];
      }
    }
  }
  for (int i = 0; i < len; ++i) {
    total_frames_ += durations_[i];
  }

  std::memset(&stream_, 0, sizeof(stream_));
  return true;
}

std::span<const float> SanoTTS::pull() {
  while (stream_.emitted < total_frames_) {
    int n = step();
    if (n > 0) {
      return {stream_.obuf.data(), static_cast<size_t>(n)};
    }
  }
  return {};
}

void SanoTTS::advanceTokens() {
  int i0 = stream_.tok_groups * CHUNK;
  embedding(ids_, i0, ac_emb_, AC_W, stream_.x.data());
  sanotts_acoustic_tokens(nullptr, i0, static_cast<int>(ids_.size()), stream_.x.data(),
                          stream_.tokens[stream_.tok_groups % TOK_GROUPS].data(), stream_.tok_c1_cache.data(),
                          stream_.tok_c2_cache.data(), tok_c1_w_, tok_c1_s_, tok_c1_b_, tok_c2_w_, tok_c2_s_, tok_c2_b_,
                          tok_norm_w_, tok_norm_b_);
  ++stream_.tok_groups;
}

int SanoTTS::step() {
  int f0 = stream_.pushed;
  stream_.pushed += CHUNK;

  std::array<int, CHUNK> phoneme;
  std::array<int, CHUNK> pos;
  for (int m = 0; m < CHUNK; ++m) {
    phoneme[m] = -1;
    if (f0 + m >= total_frames_) {
      continue;
    }
    phoneme[m] = stream_.lr_phoneme;
    pos[m] = stream_.lr_pos;
    if (++stream_.lr_pos == durations_[stream_.lr_phoneme]) {
      ++stream_.lr_phoneme;
      stream_.lr_pos = 0;
    }
  }

  int last = *std::max_element(phoneme.begin(), phoneme.end());
  while (last >= 0 && stream_.tok_groups * CHUNK - TOK_LATENCY <= last) {
    advanceTokens();
  }

  for (int m = 0; m < CHUNK; ++m) {
    if (phoneme[m] < 0) {
      for (int c = 0; c < AC_W; ++c) {
        stream_.x[c * CHUNK + m] = 0.0f;
      }
      continue;
    }
    int u = phoneme[m] + TOK_LATENCY;
    const float *tok = stream_.tokens[u / CHUNK % TOK_GROUPS].data() + u % CHUNK;
    const float *pe = ac_pos_ + std::min(pos[m], POS_MAX - 1) * AC_W;
    for (int c = 0; c < AC_W; ++c) {
      stream_.x[c * CHUNK + m] = tok[c * CHUNK] + pe[c];
    }
  }

  sanotts_acoustic_frames(nullptr, f0, total_frames_, stream_.x.data(), stream_.c.data(), stream_.frm_c1_cache.data(),
                          stream_.frm_c2_cache.data(), frm_c1_w_, frm_c1_s_, frm_c1_b_, frm_c2_w_, frm_c2_s_, frm_c2_b_,
                          frm_norm_w_, frm_norm_b_, ac_out_w_, ac_out_s_);

  sanotts_decoder(nullptr, f0 - AC_LATENCY, total_frames_, stream_.c.data(), stream_.spec.data(),
                  stream_.inp_cache.data(), stream_.dw_cache.data(), stream_.c_cache.data(), dec_inp_w_, dec_inp_s_,
                  dec_inp_b_, dec_dw_w_, dec_dw_s_, dec_cdown_w_, dec_cdown_s_, dec_cdown_b_, dec_cup_w_, dec_cup_s_,
                  dec_cup_b_, dec_pw1_w_, dec_pw1_s_, dec_pw1_b_, dec_pw2_w_, dec_pw2_s_, dec_pw2_b_, dec_gamma_,
                  dec_hdown_w_, dec_hdown_s_, dec_hdown_b_, dec_hout_w_, dec_hout_s_, dec_hout_b_);

  const float *mag = stream_.spec.data();
  const float *cosv = mag + StreamingISTFT::BINS * CHUNK;
  const float *sinv = mag + 2 * StreamingISTFT::BINS * CHUNK;
  int total = 0;
  for (int m = 0; m < CHUNK; ++m) {
    int f = f0 - LATENCY + m;
    if (f < 0 || f >= total_frames_) {
      continue;
    }
    total += stream_.istft.push(mag + m, cosv + m, sinv + m, CHUNK, total_frames_, stream_.obuf.data() + total);
  }
  stream_.emitted += total / HOP;
  return total;
}
