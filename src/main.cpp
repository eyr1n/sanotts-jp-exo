#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

#include <Arduino.h>
#include <M5Unified.h>

#include "SanoTTS.h"

extern const uint8_t sanotts_model[] asm("_binary_saanotts_jp_v4_int8_bin_start");
extern const uint8_t sanotts_model_end[] asm("_binary_saanotts_jp_v4_int8_bin_end");

namespace {

// 「今日は良い天気ですね。」
constexpr int32_t DEMO_IDS[] = {
    1, 0,  26, 0, 14, 0, 9, 0,  8, 0,  14, 0,  55, 0,  10, 0,  56, 0,  14, 0,  9, 0,  8, 0,  11, 0, 31,
    0, 13, 0,  9, 0,  8, 0, 22, 0, 25, 0,  11, 0,  33, 0,  13, 0,  41, 0,  17, 0, 49, 0, 13, 0,  2,
};

SanoTTS tts;
std::array<std::array<int16_t, SanoTTS::MAX_PULL_SAMPLES>, 3> pcm_buf;

void speak() {
  while (M5.Speaker.isPlaying(0)) {
    delay(1);
  }
  if (!tts.begin(DEMO_IDS)) {
    return;
  }

  for (size_t i = 0;; i = (i + 1) % pcm_buf.size()) {
    auto pcm = tts.pull();
    if (pcm.empty()) {
      break;
    }
    for (size_t j = 0; j < pcm.size(); ++j) {
      pcm_buf[i][j] = std::clamp(pcm[j], -1.0f, 1.0f) * 32767;
    }
    M5.Speaker.playRaw(pcm_buf[i].data(), pcm.size(), SanoTTS::SAMPLE_RATE, false, 1, 0);
  }
}

} // namespace

void setup() {
  M5.begin();
  auto spk_cfg = M5.Speaker.config();
  spk_cfg.sample_rate = SanoTTS::SAMPLE_RATE;
  spk_cfg.stereo = false;
  M5.Speaker.config(spk_cfg);
  M5.Speaker.begin();
  tts.init({sanotts_model, static_cast<size_t>(sanotts_model_end - sanotts_model)});
}

void loop() {
  M5.update();
  if (M5.Touch.getDetail().wasClicked()) {
    speak();
  }
  delay(10);
}
