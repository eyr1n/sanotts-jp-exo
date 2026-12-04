#include "StreamingISTFT.h"

#include <algorithm>

#include <dsps_add.h>
#include <dsps_fft2r.h>
#include <dsps_mul.h>
#include <dsps_mulc.h>
#include <dsps_wind_hann.h>

namespace {

constexpr float EPS = 1e-11f;

alignas(16) std::array<float, StreamingISTFT::NFFT> fft_w;
std::array<float, StreamingISTFT::NFFT> win_n;
std::array<float, StreamingISTFT::NFFT> win2;
alignas(16) std::array<float, 2 * StreamingISTFT::NFFT> fft_x;
std::array<float, StreamingISTFT::NFFT> frm;

} // namespace

void StreamingISTFT::init() {
  dsps_fft2r_init_fc32(fft_w.data(), NFFT);
  dsps_wind_hann_f32(fft_x.data(), NFFT + 1);
  dsps_mulc_f32(fft_x.data(), win_n.data(), NFFT, 1.0f / NFFT, 1, 1);
  dsps_mul_f32(fft_x.data(), fft_x.data(), win2.data(), NFFT, 1, 1, 1);
}

int StreamingISTFT::push(const float *mag, const float *cosv, const float *sinv, int stride, int total_frames,
                         float *pcm) {
  float *x = fft_x.data();

  dsps_mul_f32(mag, cosv, x, BINS, stride, stride, 2);
  dsps_mul_f32(mag, sinv, x + 1, BINS, stride, stride, 2);
  x[1] = 0.0f;
  x[NFFT + 1] = 0.0f;
  for (int k = 1; k < NFFT / 2; ++k) {
    x[2 * (NFFT - k)] = x[2 * k];
    x[2 * (NFFT - k) + 1] = x[2 * k + 1];
    x[2 * k + 1] = -x[2 * k + 1];
  }
  dsps_fft2r_fc32(x, NFFT);
  dsps_bit_rev2r_fc32(x, NFFT);

  dsps_mul_f32(x, win_n.data(), frm.data(), NFFT, 2, 1, 1);
  int base = pushed_ * HOP % OLA_LEN;
  int n1 = std::min(NFFT, OLA_LEN - base);
  dsps_add_f32(ola_.data() + base, frm.data(), ola_.data() + base, n1, 1, 1, 1);
  dsps_add_f32(wsum_.data() + base, win2.data(), wsum_.data() + base, n1, 1, 1, 1);
  if (n1 < NFFT) {
    dsps_add_f32(ola_.data(), frm.data() + n1, ola_.data(), NFFT - n1, 1, 1, 1);
    dsps_add_f32(wsum_.data(), win2.data() + n1, wsum_.data(), NFFT - n1, 1, 1, 1);
  }
  ++pushed_;

  int n = 0;
  while (ready(total_frames)) {
    bool skip = out_pos_ < NFFT / 2;
    pop(skip ? frm.data() : pcm + n);
    if (!skip) {
      n += HOP;
    }
  }
  return n;
}

bool StreamingISTFT::ready(int total_frames) const {
  if (out_pos_ >= NFFT / 2 + total_frames * HOP) {
    return false;
  }
  if (pushed_ >= total_frames) {
    return true;
  }
  return pushed_ > (out_pos_ + HOP - 1) / HOP;
}

void StreamingISTFT::pop(float *out) {
  int base = out_pos_ % OLA_LEN;
  for (int i = base; i < base + HOP; ++i) {
    out[i - base] = wsum_[i] > EPS ? ola_[i] / wsum_[i] : 0.0f;
    ola_[i] = 0.0f;
    wsum_[i] = 0.0f;
  }
  out_pos_ += HOP;
}
