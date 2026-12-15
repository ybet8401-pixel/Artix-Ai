# ARTIX AI — On-Device Model Compatibility Study (ARM64 Android)

## 1. Selected Three-Model Stack (Exact Pinned Revisions)

### MODEL 1: Vision Reference Analyzer — `HuggingFaceTB/SmolVLM-256M-Instruct` (ONNX Q4/INT8)
- **Pinned Revision**: `d039ab0d4b9311b617e8ffec1d06c8464364aeb3`
- **License**: `Apache-2.0` (Commercial & redistribution permitted)
- **Runtime**: ONNX Runtime Mobile (`com.microsoft.onnxruntime:onnxruntime-android:1.24.3`, XNNPACK/NNAPI)
- **Artifacts**:
  - `onnx/vision_encoder_q4.onnx` — `63,784,987` bytes (`sha256: 95814e6629ec465e7cf98a44edcee67abc06d41faa0d1acc410cf8a956cab488`)
  - `onnx/embed_tokens_int8.onnx` — `28,385,824` bytes (`sha256: 4b919b829fe2bf225e42431230c56891116f0149e5170e36c99bcc0cfae0d2ef`)
  - `onnx/decoder_model_merged_q4.onnx` — `86,562,901` bytes (`sha256: e3fd81130e30715580cf148398e48e2925b6219bff75e17d2a77add35a363f65`)
  - `tokenizer.json` — `3,548,256` bytes (`sha256: 5ece781dc8d2b2f3e2f289ca0ae50b17cfc27dd27bfe7971bb8241e0b964331a`)
  - `config.json` — `7,353` bytes (`sha256: b70fb4bfde88df9eeebc9d8ff523733b8bf70d6c9b06c610325960e06ae9db52`)
- **Total Size**: `182,289,321` bytes (~173.8 MiB)

### MODEL 2: Conversational Planner & Action JSON — `litert-community/Qwen3-0.6B` (LiteRT-LM INT4)
- **Pinned Revision**: `8d42ab5f1db14cad987fac57aeb17d070f9e180d`
- **License**: `Apache-2.0`
- **Runtime**: Google LiteRT-LM (`com.google.ai.edge.litertlm:litertlm-android:0.20.1`)
- **Artifact**:
  - `Qwen3-0.6B_dynamic_wi4b32_afp32.litertlm` — `343,490,560` bytes (~327.6 MiB, `sha256: bf1aba9ce8d963124407353c6aa4cbf72eba78db21ae133de983eac672ce83e0`)

### MODEL 3: Local Image Generation — `RanaLLC/tiny-sd-onnx-fp16` (Segmind Tiny-SD FP16 ONNX)
- **Pinned Revision**: `2ceee652906dc5382f069977672b3f2eb41e5ae6`
- **Base License**: `CreativeML OpenRAIL-M` (from `segmind/tiny-sd`)
- **Runtime**: ONNX Runtime Mobile (`onnxruntime-android:1.24.3`, sequential stage loading)
- **Why chosen over alternatives**:
  1. `onnx-community/stable-diffusion-v1-5-ONNX` (FP32) has a `3.43 GB` UNet (`weights.pb`), exceeding 6–8 GB phone RAM budgets.
  2. `taobao-mnn/stable-diffusion-v1-5-mnn-general` (`1.15 GB`, `Apache-2.0`) omits `vae_encoder` in the official repository, preventing native Image-to-Image, and requires building custom `libMNN_Diffusion.so` from C++ outside Maven Central.
  3. `RanaLLC/tiny-sd-onnx-fp16` reduces the UNet to `647 MB`, executes directly on Maven Central `onnxruntime-android` (`arm64-v8a`), and includes **`vae_encoder/model.onnx` (65.3 MiB)** so both **Text-to-Image** and **Image-to-Image / Reference-guided generation** run offline.
- **Artifacts**:
  - `text_encoder/model.onnx` — `246,368,629` bytes (`sha256: 10ee490937f4971fb2f34a9c3773153756afe456d5b8e5132918371e60e5b861`)
  - `unet/model.onnx` — `647,372,306` bytes (`sha256: 1a6b80f6bc772314ae62dce60f610b2d0ec2abb3f42b8074600228698e46ae44`)
  - `vae_decoder/model.onnx` — `99,093,889` bytes (`sha256: 8c041386f53d56f4b8b58e8c116d2b77687e1b533419e754c4c7e44d39fae273`)
  - `vae_encoder/model.onnx` — `68,430,178` bytes (`sha256: 1aa67309d6492f40628d8d27a0954c225c322da0050a0449ecfbfcc97d0a06a7`)
  - `tokenizer/vocab.json` — `1,059,962` bytes (`sha256: e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349`)
  - `tokenizer/merges.txt` — `524,619` bytes (`sha256: 9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a`)
  - `scheduler/scheduler_config.json` — `911` bytes (`sha256: afa874e7e383bbdfb716ccfb7073e1ebd873ab7b742f425f8f06f43abb15752c`)
- **Total Size**: `1,062,850,494` bytes (~1.01 GiB)

## 2. Memory & Device Tier Thresholds
- **Total Combined Download**: `1,588,630,375` bytes (~1.48 GiB)
- **Minimum Free Storage Required**: `2.2 GiB`
- **Minimum RAM for Local Diffusion (`Tiny-SD FP16`)**: `5.5 GiB` total device RAM (with sequential `ModelLifecycleManager` unloading text_encoder -> unet -> vae_decoder). Devices with `< 5.5 GiB` total RAM explicitly mark local diffusion as **Incompatible** while permitting SmolVLM-256M and Qwen3-0.6B INT4.
