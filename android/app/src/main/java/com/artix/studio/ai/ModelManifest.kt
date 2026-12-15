package com.artix.studio.ai

enum class ModelId {
    SMOL_VLM_256M,
    QWEN3_0_6B_INT4,
    TINY_SD_FP16
}

data class ModelArtifactFile(
    val relativePath: String,
    val downloadUrl: String,
    val sizeBytes: Long,
    val sha256: String
)

data class ModelSpec(
    val id: ModelId,
    val displayName: String,
    val repository: String,
    val pinnedRevision: String,
    val license: String,
    val runtime: String,
    val minDeviceRamMb: Long,
    val files: List<ModelArtifactFile>
) {
    val totalBytes: Long get() = files.sumOf { it.sizeBytes }
}

object ModelManifest {
    val smolVlm = ModelSpec(
        id = ModelId.SMOL_VLM_256M,
        displayName = "SmolVLM-256M-Instruct (ONNX Q4/INT8)",
        repository = "HuggingFaceTB/SmolVLM-256M-Instruct",
        pinnedRevision = "d039ab0d4b9311b617e8ffec1d06c8464364aeb3",
        license = "Apache-2.0",
        runtime = "ONNX Runtime Mobile",
        minDeviceRamMb = 3072L,
        files = listOf(
            ModelArtifactFile(
                relativePath = "onnx/vision_encoder_q4.onnx",
                downloadUrl = "https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/resolve/d039ab0d4b9311b617e8ffec1d06c8464364aeb3/onnx/vision_encoder_q4.onnx",
                sizeBytes = 63_784_987L,
                sha256 = "95814e6629ec465e7cf98a44edcee67abc06d41faa0d1acc410cf8a956cab488"
            ),
            ModelArtifactFile(
                relativePath = "onnx/embed_tokens_int8.onnx",
                downloadUrl = "https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/resolve/d039ab0d4b9311b617e8ffec1d06c8464364aeb3/onnx/embed_tokens_int8.onnx",
                sizeBytes = 28_385_824L,
                sha256 = "4b919b829fe2bf225e42431230c56891116f0149e5170e36c99bcc0cfae0d2ef"
            ),
            ModelArtifactFile(
                relativePath = "onnx/decoder_model_merged_q4.onnx",
                downloadUrl = "https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/resolve/d039ab0d4b9311b617e8ffec1d06c8464364aeb3/onnx/decoder_model_merged_q4.onnx",
                sizeBytes = 86_562_901L,
                sha256 = "e3fd81130e30715580cf148398e48e2925b6219bff75e17d2a77add35a363f65"
            ),
            ModelArtifactFile(
                relativePath = "tokenizer.json",
                downloadUrl = "https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/resolve/d039ab0d4b9311b617e8ffec1d06c8464364aeb3/tokenizer.json",
                sizeBytes = 3_548_256L,
                sha256 = "5ece781dc8d2b2f3e2f289ca0ae50b17cfc27dd27bfe7971bb8241e0b964331a"
            ),
            ModelArtifactFile(
                relativePath = "config.json",
                downloadUrl = "https://huggingface.co/HuggingFaceTB/SmolVLM-256M-Instruct/resolve/d039ab0d4b9311b617e8ffec1d06c8464364aeb3/config.json",
                sizeBytes = 7_353L,
                sha256 = "b70fb4bfde88df9eeebc9d8ff523733b8bf70d6c9b06c610325960e06ae9db52"
            )
        )
    )

    val qwen3 = ModelSpec(
        id = ModelId.QWEN3_0_6B_INT4,
        displayName = "Qwen3-0.6B INT4 (LiteRT-LM)",
        repository = "litert-community/Qwen3-0.6B",
        pinnedRevision = "8d42ab5f1db14cad987fac57aeb17d070f9e180d",
        license = "Apache-2.0",
        runtime = "LiteRT-LM 0.20.1",
        minDeviceRamMb = 3072L,
        files = listOf(
            ModelArtifactFile(
                relativePath = "Qwen3-0.6B_dynamic_wi4b32_afp32.litertlm",
                downloadUrl = "https://huggingface.co/litert-community/Qwen3-0.6B/resolve/8d42ab5f1db14cad987fac57aeb17d070f9e180d/Qwen3-0.6B_dynamic_wi4b32_afp32.litertlm",
                sizeBytes = 343_490_560L,
                sha256 = "bf1aba9ce8d963124407353c6aa4cbf72eba78db21ae133de983eac672ce83e0"
            )
        )
    )

    val tinySd = ModelSpec(
        id = ModelId.TINY_SD_FP16,
        displayName = "Tiny-SD FP16 ONNX (Txt2Img + Img2Img)",
        repository = "RanaLLC/tiny-sd-onnx-fp16",
        pinnedRevision = "2ceee652906dc5382f069977672b3f2eb41e5ae6",
        license = "CreativeML OpenRAIL-M",
        runtime = "ONNX Runtime Mobile",
        minDeviceRamMb = 5500L,
        files = listOf(
            ModelArtifactFile(
                relativePath = "text_encoder/model.onnx",
                downloadUrl = "https://huggingface.co/RanaLLC/tiny-sd-onnx-fp16/resolve/2ceee652906dc5382f069977672b3f2eb41e5ae6/text_encoder/model.onnx",
                sizeBytes = 246_368_629L,
                sha256 = "10ee490937f4971fb2f34a9c3773153756afe456d5b8e5132918371e60e5b861"
            ),
            ModelArtifactFile(
                relativePath = "unet/model.onnx",
                downloadUrl = "https://huggingface.co/RanaLLC/tiny-sd-onnx-fp16/resolve/2ceee652906dc5382f069977672b3f2eb41e5ae6/unet/model.onnx",
                sizeBytes = 647_372_306L,
                sha256 = "1a6b80f6bc772314ae62dce60f610b2d0ec2abb3f42b8074600228698e46ae44"
            ),
            ModelArtifactFile(
                relativePath = "vae_decoder/model.onnx",
                downloadUrl = "https://huggingface.co/RanaLLC/tiny-sd-onnx-fp16/resolve/2ceee652906dc5382f069977672b3f2eb41e5ae6/vae_decoder/model.onnx",
                sizeBytes = 99_093_889L,
                sha256 = "8c041386f53d56f4b8b58e8c116d2b77687e1b533419e754c4c7e44d39fae273"
            ),
            ModelArtifactFile(
                relativePath = "vae_encoder/model.onnx",
                downloadUrl = "https://huggingface.co/RanaLLC/tiny-sd-onnx-fp16/resolve/2ceee652906dc5382f069977672b3f2eb41e5ae6/vae_encoder/model.onnx",
                sizeBytes = 68_430_178L,
                sha256 = "1aa67309d6492f40628d8d27a0954c225c322da0050a0449ecfbfcc97d0a06a7"
            ),
            ModelArtifactFile(
                relativePath = "tokenizer/vocab.json",
                downloadUrl = "https://huggingface.co/RanaLLC/tiny-sd-onnx-fp16/resolve/2ceee652906dc5382f069977672b3f2eb41e5ae6/tokenizer/vocab.json",
                sizeBytes = 1_059_962L,
                sha256 = "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349"
            ),
            ModelArtifactFile(
                relativePath = "tokenizer/merges.txt",
                downloadUrl = "https://huggingface.co/RanaLLC/tiny-sd-onnx-fp16/resolve/2ceee652906dc5382f069977672b3f2eb41e5ae6/tokenizer/merges.txt",
                sizeBytes = 524_619L,
                sha256 = "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a"
            ),
            ModelArtifactFile(
                relativePath = "scheduler/scheduler_config.json",
                downloadUrl = "https://huggingface.co/RanaLLC/tiny-sd-onnx-fp16/resolve/2ceee652906dc5382f069977672b3f2eb41e5ae6/scheduler/scheduler_config.json",
                sizeBytes = 911L,
                sha256 = "afa874e7e383bbdfb716ccfb7073e1ebd873ab7b742f425f8f06f43abb15752c"
            )
        )
    )

    val allModels: List<ModelSpec> = listOf(smolVlm, qwen3, tinySd)

    fun byId(id: ModelId): ModelSpec = allModels.first { it.id == id }
}
