#pragma once

#include <array>

class StreamingISTFT {
public:
  static constexpr int NFFT = 1024;
  static constexpr int BINS = NFFT / 2 + 1;
  static constexpr int HOP = 256;

  static void init();
  int push(const float *mag, const float *cosv, const float *sinv, int stride, int total_frames, float *pcm);

private:
  static constexpr int OLA_LEN = NFFT + 2 * HOP;

  std::array<float, OLA_LEN> ola_{};
  std::array<float, OLA_LEN> wsum_{};
  int pushed_ = 0;
  int out_pos_ = 0;

  bool ready(int total_frames) const;
  void pop(float *out);
};
