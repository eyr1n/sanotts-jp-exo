# sanotts-jp-exo

[sanoTTS-jp](https://github.com/ayutaz/sanoTTS-jp)の推論部分を[Exo言語](https://exo-lang.dev/)で再実装し、ESP32-S3 PIE命令向けにスケジュールしてM5Stack CoreS3で音声合成するリポジトリ。

音素IDからのストリーミング合成(W8A8)のみ実装しています。漢字かな交じり文の入力には非対応です。

`erff` はAbramowitz & Stegun 7.1.28に基づく近似、iSTFTにはESP-DSPによる複素FFT実装を使用しています。

## model.{c,h} のビルド

```bash
PYTHONPATH=src uvx --from exo-lang==1.0.0 --with pysmt==0.9.6 \
  exocc -o src --stem model src/model_schedule.py
```

## ベンチマーク

M5Stack CoreS3(ESP32-S3, 240MHz)でデモ文(27,136 sample, 1.231s @ 22.05 kHz)を生成

| 構成 | RTF | RAM | Flash |
|---|---:|---:|---:|
| upstream (upstreamのerf・iSTFT実装) | 0.798 | 180,324 B | 1,210,703 B |
| upstream (本リポジトリのerf・iSTFT実装) | 0.827 | 216,220 B | 1,220,807 B |
| Exo (最適化前) | 4.072 | 175,348 B | 1,222,275 B |
| Exo (最適化後) | 0.578 | 238,644 B | 1,229,663 B |

## ライセンス

- [sanoTTS-jp](https://github.com/ayutaz/sanoTTS-jp): MITライセンス
- `saanotts-jp-v4-int8.bin`: sanoTTS-jp Model License 1.0

```
This model was distilled from a piper-plus teacher model.
sanoTTS-jp — https://github.com/ayutaz/sanoTTS-jp

つくよみちゃんコーパス
  本ソフトウェアの音声合成には、フリー素材キャラクター「つくよみちゃん」
  （© 夢前黎）が無料公開している音声データを使用しています。
  https://tyc.rei-yumesaki.net/material/corpus/

教師 base の学習に使用した音声コーパス
（⚠️ 改変あり: いずれも音声合成モデルの学習に使用しています）:
  - LibriTTS-R (en) — Koizumi et al., 2023 — CC BY 4.0
      素材:       https://www.openslr.org/141/
      ライセンス: https://creativecommons.org/licenses/by/4.0/
  - CML-TTS (es / fr / pt) — freds0 et al. — CC BY 4.0
      素材:       https://github.com/freds0/CML-TTS-Dataset
      ライセンス: https://creativecommons.org/licenses/by/4.0/
  - AISHELL-3 (zh) — Shi et al., 2020 — Apache-2.0
      素材:       https://www.aishelltech.com/aishell_3
      ライセンス: https://www.apache.org/licenses/LICENSE-2.0
  上記 3 素材は現状のまま (AS IS) 提供され、明示・黙示を問わず保証はありません。
```
