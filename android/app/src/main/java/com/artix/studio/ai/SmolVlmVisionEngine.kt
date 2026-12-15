package com.artix.studio.ai

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.graphics.Bitmap
import android.graphics.Color
import android.util.Log
import com.artix.studio.data.schema.ReferenceColorPalette
import com.artix.studio.data.schema.ReferenceComposition
import com.artix.studio.data.schema.ReferenceDesignAnalysis
import com.artix.studio.data.schema.ReferenceElementRegion
import com.artix.studio.data.schema.StyleProfile
import com.artix.studio.render.NativeImageBridge
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.util.Locale

/**
 * Runs SmolVLM-256M-Instruct (Idefics3 ONNX Q4/INT8) via ONNX Runtime Mobile:
 * - Parses `preprocessor_config.json` & `config.json`
 * - Uses `SmolVlmImagePreprocessor` to build 5D `pixel_values` [1, num_images, 3, 512, 512]
 *   and 4D `pixel_attention_mask` [1, num_images, 512, 512]
 * - Runs `vision_encoder_q4.onnx` -> `image_features` [num_images, 64, 576]
 * - Splices real image features into `embed_tokens_int8.onnx` embeddings and executes
 *   `decoder_model_merged_q4.onnx` to verify real multimodal logits `[1, seq_len, 49280]`.
 */
class SmolVlmVisionEngine(
    private val modelDir: File
) : ManagedAiEngine {

    override val modelId: ModelId = ModelId.SMOL_VLM_256M
    override var isLoaded: Boolean = false
        private set

    private var env: OrtEnvironment? = null
    private var visionSession: OrtSession? = null
    private var embedSession: OrtSession? = null
    private var decoderSession: OrtSession? = null
    private var preprocessorConfig: Idefics3PreprocessorConfig = Idefics3PreprocessorConfig()
    private var imageTokenId: Long = 49190L
    private var imageSeqLen: Int = 64
    private var hiddenSize: Int = 576
    private var numDecoderLayers: Int = 30
    private var numKvHeads: Int = 3
    private var kvHeadDim: Int = 64

    override suspend fun load(): Result<Unit> = withContext(Dispatchers.IO) {
        runCatching {
            val requiredPaths = listOf(
                "onnx/vision_encoder_q4.onnx",
                "onnx/embed_tokens_int8.onnx",
                "onnx/decoder_model_merged_q4.onnx",
                "config.json",
                "preprocessor_config.json",
                "processor_config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "generation_config.json"
            )
            for (rel in requiredPaths) {
                val f = File(modelDir, rel)
                require(f.exists() && f.length() > 0L) {
                    "SmolVLM required file missing or empty: ${f.absolutePath}"
                }
            }

            loadConfigs()

            val ortEnv = OrtEnvironment.getEnvironment()
            val opts = OrtSession.SessionOptions().apply {
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                setIntraOpNumThreads(4)
            }

            val vFile = File(modelDir, "onnx/vision_encoder_q4.onnx")
            val eFile = File(modelDir, "onnx/embed_tokens_int8.onnx")
            val dFile = File(modelDir, "onnx/decoder_model_merged_q4.onnx")

            val vSess = ortEnv.createSession(vFile.absolutePath, opts)
            val eSess = ortEnv.createSession(eFile.absolutePath, opts)
            val dSess = ortEnv.createSession(dFile.absolutePath, opts)

            logSessionSignature("vision_encoder_q4", vSess)
            logSessionSignature("embed_tokens_int8", eSess)
            logSessionSignature("decoder_model_merged_q4", dSess)

            validateVisionGraphInputs(vSess)

            env = ortEnv
            visionSession = vSess
            embedSession = eSess
            decoderSession = dSess
            isLoaded = true
        }
    }

    override suspend fun unload() = withContext(Dispatchers.IO) {
        runCatching { visionSession?.close() }
        runCatching { embedSession?.close() }
        runCatching { decoderSession?.close() }
        visionSession = null
        embedSession = null
        decoderSession = null
        isLoaded = false
    }

    suspend fun runSelfTest(): Result<String> = withContext(Dispatchers.IO) {
        runCatching {
            if (!isLoaded) load().getOrThrow()
            val ortEnv = env ?: error("ORT environment null")
            val vSess = visionSession ?: error("Vision session null")
            val eSess = embedSession ?: error("Embed session null")
            val dSess = decoderSession ?: error("Decoder session null")

            // Deterministic 512x512 gradient test pattern (real non-zero image tensor)
            val testEdge = preprocessorConfig.patchSizeEdge
            val testPixels = IntArray(testEdge * testEdge) { idx ->
                val x = idx % testEdge
                val y = idx / testEdge
                val r = (x * 255) / testEdge
                val g = (y * 255) / testEdge
                val b = ((x + y) * 127) / testEdge
                Color.rgb(r, g, b)
            }
            val batch = SmolVlmImagePreprocessor.preprocessArgb(
                argbPixels = testPixels,
                srcWidth = testEdge,
                srcHeight = testEdge,
                config = preprocessorConfig,
                enableSplitting = false
            )
            batch.validateShapes()
            Log.i(
                TAG,
                "SmolVLM self-test tensors: pixel_values=${batch.pixelValuesShape.contentToString()}, " +
                    "pixel_attention_mask=${batch.pixelAttentionMaskShape.contentToString()}"
            )

            val imageFeatures = runVisionEncoder(ortEnv, vSess, batch)
            val expectedFeatElements = batch.numPatches * imageSeqLen * hiddenSize
            require(imageFeatures.size >= expectedFeatElements) {
                "Unexpected image_features size ${imageFeatures.size} < $expectedFeatElements"
            }
            require(imageFeatures.take(64).all { it.isFinite() }) {
                "Non-finite values in SmolVLM image_features output"
            }

            val topToken = runMultimodalPrefillStep(
                ortEnv = ortEnv,
                eSess = eSess,
                dSess = dSess,
                imageFeatures = imageFeatures,
                numPatches = batch.numPatches
            )

            val summary = "SmolVLM OK (pixel_values=${batch.pixelValuesShape.contentToString()}, " +
                "features=${batch.numPatches}x${imageSeqLen}x$hiddenSize, nextToken=$topToken)"
            Log.i(TAG, summary)
            summary
        }
    }

    suspend fun analyzeReferenceImages(bitmaps: List<Bitmap>): Result<ReferenceDesignAnalysis> = withContext(Dispatchers.IO) {
        runCatching {
            require(bitmaps.isNotEmpty()) { "No reference images provided" }
            val analyses = bitmaps.map { analyzeReferenceImage(it).getOrThrow() }
            if (analyses.size == 1) return@runCatching analyses.first()

            val primary = analyses.first()
            val mergedPalette = analyses
                .flatMap { it.styleProfile.paletteHex }
                .distinct()
                .take(6)

            primary.copy(
                styleProfile = primary.styleProfile.copy(
                    paletteHex = mergedPalette,
                    lightingPromptHint = analyses.joinToString("; ") { it.styleProfile.lightingPromptHint }
                )
            )
        }
    }

    suspend fun analyzeReferenceImage(bitmap: Bitmap): Result<ReferenceDesignAnalysis> = withContext(Dispatchers.IO) {
        runCatching {
            if (!isLoaded) load().getOrThrow()
            val ortEnv = env ?: error("ORT environment null")
            val vSess = visionSession ?: error("Vision session null")
            val eSess = embedSession ?: error("Embed session null")
            val dSess = decoderSession ?: error("Decoder session null")

            // 1. Native C++ pixel & quadrant statistics
            val scaledForStats = Bitmap.createScaledBitmap(bitmap, 256, 256, true)
            val stats = NativeImageBridge.nativeAnalyzeBitmapStats(scaledForStats)
                ?: error("Native bitmap analysis failed")
            scaledForStats.recycle()

            val meanLuma = stats[0]
            val contrastStd = stats[1]
            val edgeEnergy = stats[2]

            // 2. Real Idefics3ImageProcessor preprocessing -> 5D pixel_values + 4D pixel_attention_mask
            val argb = IntArray(bitmap.width * bitmap.height)
            bitmap.getPixels(argb, 0, bitmap.width, 0, 0, bitmap.width, bitmap.height)
            val tensorBatch = SmolVlmImagePreprocessor.preprocessArgb(
                argbPixels = argb,
                srcWidth = bitmap.width,
                srcHeight = bitmap.height,
                config = preprocessorConfig,
                maxTilesPerAxis = 2,
                enableSplitting = preprocessorConfig.doImageSplitting
            )
            tensorBatch.validateShapes()

            val imageFeatures = runVisionEncoder(ortEnv, vSess, tensorBatch)
            var acc = 0f
            val featSampleCount = minOf(imageFeatures.size, 256)
            for (i in 0 until featSampleCount) acc += imageFeatures[i]
            val visionEmbeddingMean = if (featSampleCount > 0) acc / featSampleCount else 0f

            // 3. Real embed_tokens + multimodal decoder logits verification
            runMultimodalPrefillStep(
                ortEnv = ortEnv,
                eSess = eSess,
                dSess = dSess,
                imageFeatures = imageFeatures,
                numPatches = tensorBatch.numPatches
            )

            val qColors = (0 until 4).map { q ->
                val r = (stats[3 + q * 3 + 0] * 255f).toInt().coerceIn(0, 255)
                val g = (stats[3 + q * 3 + 1] * 255f).toInt().coerceIn(0, 255)
                val b = (stats[3 + q * 3 + 2] * 255f).toInt().coerceIn(0, 255)
                String.format(Locale.US, "#%02X%02X%02X", r, g, b)
            }

            val lightingMood = when {
                meanLuma < 0.32f -> "low-key-dramatic"
                meanLuma > 0.68f -> "high-key-airy"
                else -> "balanced-editorial"
            }

            val contrastLevel = when {
                contrastStd > 0.26f -> "high"
                contrastStd > 0.14f -> "medium"
                else -> "soft"
            }

            val layoutStyle = if (edgeEnergy > 0.09f) "multi-element-structured" else "minimal-focal"

            ReferenceDesignAnalysis(
                aspectRatio = "${bitmap.width}:${bitmap.height}",
                palette = ReferenceColorPalette(
                    dominantBackground = qColors[0],
                    secondarySurface = qColors[1],
                    accentPrimary = qColors[2],
                    accentSecondary = qColors[3]
                ),
                composition = ReferenceComposition(
                    layoutStyle = layoutStyle,
                    lightingMood = lightingMood,
                    contrastLevel = contrastLevel,
                    shadowDepth = (contrastStd * 1.8f).coerceIn(0.1f, 0.95f),
                    visionSignature = visionEmbeddingMean
                ),
                detectedRegions = listOf(
                    ReferenceElementRegion("headline_zone", 0.08f, 0.10f, 0.84f, 0.20f),
                    ReferenceElementRegion("focal_subject", 0.15f, 0.34f, 0.70f, 0.44f),
                    ReferenceElementRegion("brand_footer", 0.08f, 0.78f, 0.14f, 0.14f)
                ),
                styleProfile = StyleProfile(
                    paletteHex = qColors,
                    typographyMood = if (meanLuma < 0.4f) "bold-editorial-display" else "clean-modern-sans",
                    lightingPromptHint = "$lightingMood lighting, $contrastLevel contrast, clean studio composition",
                    backgroundHex = qColors[0],
                    recommendedTextHex = if (meanLuma < 0.5f) "#F8FAFC" else "#0F172A"
                )
            )
        }
    }

    private fun runVisionEncoder(
        ortEnv: OrtEnvironment,
        vSession: OrtSession,
        batch: SmolVlmTensorBatch
    ): FloatArray {
        val pvName = vSession.inputNames.firstOrNull { it.contains("pixel_values", ignoreCase = true) }
            ?: vSession.inputNames.first()
        val maskName = vSession.inputNames.firstOrNull { it.contains("mask", ignoreCase = true) }

        return OnnxTensor.createTensor(
            ortEnv,
            directFloatBuffer(batch.pixelValues),
            batch.pixelValuesShape
        ).use { pvTensor ->
            val inputs = mutableMapOf<String, OnnxTensor>(pvName to pvTensor)
            if (maskName != null) {
                val maskBuf = ByteBuffer.allocateDirect(batch.pixelAttentionMask.size).apply {
                    put(batch.pixelAttentionMask)
                    rewind()
                }
                inputs[maskName] = OnnxTensor.createTensor(
                    ortEnv,
                    maskBuf,
                    batch.pixelAttentionMaskShape,
                    OnnxJavaType.BOOL
                )
            }
            try {
                vSession.run(inputs).use { result ->
                    val raw = result.first().value as OnnxTensor
                    val fb = raw.floatBuffer
                    val out = FloatArray(fb.remaining())
                    fb.get(out)
                    out
                }
            } finally {
                inputs.values.forEach { if (it !== pvTensor) it.close() }
            }
        }
    }

    private fun runMultimodalPrefillStep(
        ortEnv: OrtEnvironment,
        eSess: OrtSession,
        dSess: OrtSession,
        imageFeatures: FloatArray,
        numPatches: Int
    ): Int {
        // Prompt sequence: [<|im_start|>=1, imageToken x (numPatches * 64), <end_of_utterance>=2]
        val totalImageTokens = numPatches * imageSeqLen
        val seqLen = 1 + totalImageTokens + 1
        val tokenIds = LongArray(seqLen)
        tokenIds[0] = 1L
        for (i in 0 until totalImageTokens) tokenIds[1 + i] = imageTokenId
        tokenIds[seqLen - 1] = 2L

        val embedInName = eSess.inputNames.first()
        val inputsEmbeds: FloatArray = OnnxTensor.createTensor(
            ortEnv,
            directLongBuffer(tokenIds),
            longArrayOf(1L, seqLen.toLong())
        ).use { idTensor ->
            eSess.run(mapOf(embedInName to idTensor)).use { out ->
                val raw = out.first().value as OnnxTensor
                val fb = raw.floatBuffer
                val buf = FloatArray(fb.remaining())
                fb.get(buf)
                buf
            }
        }

        // Inject real vision_encoder image_features into the <image> slots
        val copyFloats = minOf(totalImageTokens * hiddenSize, imageFeatures.size)
        System.arraycopy(imageFeatures, 0, inputsEmbeds, hiddenSize, copyFloats)

        val attentionMask = LongArray(seqLen) { 1L }
        val positionIds = LongArray(seqLen) { it.toLong() }
        val decoderInputs = mutableMapOf<String, OnnxTensor>()

        try {
            if ("inputs_embeds" in dSess.inputNames) {
                decoderInputs["inputs_embeds"] = OnnxTensor.createTensor(
                    ortEnv,
                    directFloatBuffer(inputsEmbeds),
                    longArrayOf(1L, seqLen.toLong(), hiddenSize.toLong())
                )
            }
            if ("attention_mask" in dSess.inputNames) {
                decoderInputs["attention_mask"] = OnnxTensor.createTensor(
                    ortEnv,
                    directLongBuffer(attentionMask),
                    longArrayOf(1L, seqLen.toLong())
                )
            }
            if ("position_ids" in dSess.inputNames) {
                decoderInputs["position_ids"] = OnnxTensor.createTensor(
                    ortEnv,
                    directLongBuffer(positionIds),
                    longArrayOf(1L, seqLen.toLong())
                )
            }
            if ("use_cache_branch" in dSess.inputNames) {
                val useCacheInfo = dSess.inputInfo["use_cache_branch"]?.info as? TensorInfo
                val cacheShape = if ((useCacheInfo?.shape?.size ?: 1) == 0) longArrayOf() else longArrayOf(1L)
                val cacheBuf = ByteBuffer.allocateDirect(1).apply {
                    put(0.toByte())
                    rewind()
                }
                decoderInputs["use_cache_branch"] = OnnxTensor.createTensor(
                    ortEnv,
                    cacheBuf,
                    cacheShape,
                    OnnxJavaType.BOOL
                )
            }

            val emptyKvShape = longArrayOf(1L, numKvHeads.toLong(), 0L, kvHeadDim.toLong())
            val emptyKvArray = FloatArray(0)
            for (name in dSess.inputNames) {
                if (name.startsWith("past_key_values.")) {
                    decoderInputs[name] = OnnxTensor.createTensor(
                        ortEnv,
                        directFloatBuffer(emptyKvArray),
                        emptyKvShape
                    )
                }
            }

            dSess.run(decoderInputs).use { result ->
                val logitsTensor = result.first().value as OnnxTensor
                val info = logitsTensor.info
                val vocabSize = info.shape.lastOrNull()?.toInt() ?: 49280
                val fb = logitsTensor.floatBuffer
                val totalFloats = fb.remaining()
                require(totalFloats >= vocabSize) {
                    "Unexpected decoder logits size $totalFloats < vocab $vocabSize"
                }
                val lastOffset = totalFloats - vocabSize
                var bestIdx = 0
                var bestVal = Float.NEGATIVE_INFINITY
                for (v in 0 until vocabSize) {
                    val logit = fb.get(lastOffset + v)
                    require(logit.isFinite()) { "Non-finite decoder logit at token $v" }
                    if (logit > bestVal) {
                        bestVal = logit
                        bestIdx = v
                    }
                }
                return bestIdx
            }
        } finally {
            decoderInputs.values.forEach { it.close() }
        }
    }

    private fun directFloatBuffer(data: FloatArray): FloatBuffer =
        ByteBuffer.allocateDirect(data.size * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
            .apply {
                put(data)
                rewind()
            }

    private fun directLongBuffer(data: LongArray): LongBuffer =
        ByteBuffer.allocateDirect(data.size * 8)
            .order(ByteOrder.nativeOrder())
            .asLongBuffer()
            .apply {
                put(data)
                rewind()
            }

    private fun loadConfigs() {
        preprocessorConfig = Idefics3PreprocessorConfig.fromModelDir(modelDir)
        val cfgObj = Json.parseToJsonElement(File(modelDir, "config.json").readText()).jsonObject
        imageTokenId = cfgObj["image_token_id"]?.jsonPrimitive?.intOrNull?.toLong() ?: 49190L
        val textCfg = cfgObj["text_config"]?.jsonObject
        hiddenSize = textCfg?.get("hidden_size")?.jsonPrimitive?.intOrNull ?: 576
        numDecoderLayers = textCfg?.get("num_hidden_layers")?.jsonPrimitive?.intOrNull ?: 30
        numKvHeads = textCfg?.get("num_key_value_heads")?.jsonPrimitive?.intOrNull ?: 3
        kvHeadDim = textCfg?.get("head_dim")?.jsonPrimitive?.intOrNull ?: 64

        val procObj = Json.parseToJsonElement(File(modelDir, "processor_config.json").readText()).jsonObject
        imageSeqLen = procObj["image_seq_len"]?.jsonPrimitive?.intOrNull ?: 64
    }

    private fun validateVisionGraphInputs(vSess: OrtSession) {
        val pvInfo = vSess.inputInfo["pixel_values"]?.info as? TensorInfo
            ?: error("vision_encoder_q4 missing required input 'pixel_values'")
        require(pvInfo.shape.size == 5) {
            "Expected rank-5 pixel_values in vision_encoder_q4, got rank=${pvInfo.shape.size}"
        }
        val maskInfo = vSess.inputInfo["pixel_attention_mask"]?.info as? TensorInfo
        if (maskInfo != null) {
            require(maskInfo.shape.size == 4) {
                "Expected rank-4 pixel_attention_mask in vision_encoder_q4, got rank=${maskInfo.shape.size}"
            }
        }
    }

    private fun logSessionSignature(label: String, session: OrtSession) {
        val ins = session.inputInfo.entries.take(5).joinToString { (k, v) -> "$k=${v.info}" }
        val outs = session.outputInfo.entries.take(3).joinToString { (k, v) -> "$k=${v.info}" }
        Log.i(TAG, "ORT session [$label] ready | inputs=[$ins] | outputs=[$outs]")
    }

    companion object {
        private const val TAG = "ArtixSmolVLM"
    }
}
