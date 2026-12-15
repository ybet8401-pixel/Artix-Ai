package com.artix.studio.ai

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.graphics.Bitmap
import android.util.Log
import com.artix.studio.render.NativeImageBridge
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.ShortBuffer
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * Real offline Stable Diffusion (Tiny-SD FP16 ONNX) engine via ONNX Runtime Mobile.
 * Uses CPU ALL_OPT sequential session lifecycle (text_encoder -> vae_encoder -> unet -> vae_decoder)
 * so peak memory stays within 6GB RAM phones, with BPE tokenization from vocab.json + merges.txt
 * and matched batch=2 UNet timestep tensors.
 */
class TinySdImageEngine(
    private val modelDir: File
) : ManagedAiEngine {

    override val modelId: ModelId = ModelId.TINY_SD_FP16
    override var isLoaded: Boolean = false
        private set

    private var env: OrtEnvironment? = null
    private var vocab: Map<String, Int> = emptyMap()
    private var bpeRanks: Map<Pair<String, String>, Int> = emptyMap()

    override suspend fun load(): Result<Unit> = withContext(Dispatchers.IO) {
        runCatching {
            val required = listOf(
                "model_index.json",
                "scheduler/scheduler_config.json",
                "text_encoder/model.onnx",
                "unet/model.onnx",
                "vae_decoder/model.onnx",
                "vae_encoder/model.onnx",
                "tokenizer/vocab.json",
                "tokenizer/merges.txt",
                "tokenizer/tokenizer_config.json",
                "tokenizer/special_tokens_map.json"
            )
            for (rel in required) {
                val f = File(modelDir, rel)
                require(f.exists() && f.length() > 0L) { "Missing or empty Tiny-SD file: $rel" }
            }
            env = OrtEnvironment.getEnvironment()
            val vocabText = File(modelDir, "tokenizer/vocab.json").readText()
            val jsonObj = Json.parseToJsonElement(vocabText).jsonObject
            vocab = jsonObj.mapValues { it.value.jsonPrimitive.content.toIntOrNull() ?: 0 }

            val mergeLines = File(modelDir, "tokenizer/merges.txt").readLines()
                .drop(1)
                .filter { it.isNotBlank() && !it.startsWith("#") }
            val ranks = HashMap<Pair<String, String>, Int>(mergeLines.size)
            mergeLines.forEachIndexed { idx, line ->
                val parts = line.split(' ')
                if (parts.size == 2) ranks[parts[0] to parts[1]] = idx
            }
            bpeRanks = ranks
            isLoaded = true
            Log.i(TAG, "Tiny-SD metadata loaded: vocab=${vocab.size}, merges=${bpeRanks.size}")
        }
    }

    override suspend fun unload() = withContext(Dispatchers.IO) {
        vocab = emptyMap()
        bpeRanks = emptyMap()
        isLoaded = false
    }

    /**
     * Sequentially verifies text_encoder, unet, and vae_decoder with real ONNX Runtime sessions
     * and valid inputs, releasing each session immediately to stay safe on 6GB devices.
     */
    suspend fun runSelfTest(): Result<String> = withContext(Dispatchers.IO) {
        runCatching {
            if (!isLoaded) load().getOrThrow()
            val ortEnv = env ?: error("ORT environment null")
            val opts = sessionOptions()

            // 1. text_encoder: input_ids [1, 77] -> [1, 77, 768]
            val embFloats = ortEnv.createSession(File(modelDir, "text_encoder/model.onnx").absolutePath, opts).use { textEnc ->
                val tokens = tokenizeClip("studio graphic background")
                val out = runTextEncoder(ortEnv, textEnc, tokens)
                require(out.size >= 77 * 768 && out.take(64).all { it.isFinite() }) {
                    "Tiny-SD text_encoder returned invalid embeddings (${out.size})"
                }
                out
            }

            // 2. unet: sample [1, 4, 16, 16], timestep [1], encoder_hidden_states [1, 77, 768]
            val hiddenDim = embFloats.size / 77
            val dummyLatent = FloatArray(1 * 4 * 16 * 16) { 0.1f }
            val unetOutFloats = ortEnv.createSession(File(modelDir, "unet/model.onnx").absolutePath, opts).use { unet ->
                val inputNames = unet.inputNames.toList()
                val sampleName = inputNames.firstOrNull { it.contains("sample", true) } ?: inputNames[0]
                val timestepName = inputNames.firstOrNull { it.contains("time", true) } ?: inputNames[1]
                val embName = inputNames.firstOrNull { it.contains("hidden", true) || it.contains("encoder", true) } ?: inputNames[2]

                createFloatLikeTensor(ortEnv, unet, sampleName, dummyLatent, longArrayOf(1, 4, 16, 16)).use { sampleT ->
                    createTimestepTensor(ortEnv, unet, timestepName, 500L, 1).use { tT ->
                        createFloatLikeTensor(ortEnv, unet, embName, embFloats, longArrayOf(1, 77, hiddenDim.toLong())).use { embT ->
                            unet.run(mapOf(sampleName to sampleT, timestepName to tT, embName to embT)).use { out ->
                                val pred = readTensorAsFloats(out.first().value as OnnxTensor)
                                require(pred.size == dummyLatent.size && pred.take(64).all { it.isFinite() }) {
                                    "Tiny-SD unet output mismatch: ${pred.size}"
                                }
                                pred
                            }
                        }
                    }
                }
            }

            // 3. vae_decoder: [1, 4, 16, 16] -> [1, 3, 128, 128]
            val decodedSize = ortEnv.createSession(File(modelDir, "vae_decoder/model.onnx").absolutePath, opts).use { vaeDec ->
                val inName = vaeDec.inputNames.first()
                createFloatLikeTensor(ortEnv, vaeDec, inName, unetOutFloats, longArrayOf(1, 4, 16, 16)).use { zT ->
                    vaeDec.run(mapOf(inName to zT)).use { out ->
                        val img = readTensorAsFloats(out.first().value as OnnxTensor)
                        require(img.size == 3 * 128 * 128 && img.take(64).all { it.isFinite() }) {
                            "Tiny-SD vae_decoder output mismatch: ${img.size}"
                        }
                        img.size
                    }
                }
            }

            val summary = "Tiny-SD verified (text_encoder=77x$hiddenDim, unet=1x4x16x16, vae_decoder=$decodedSize floats)"
            Log.i(TAG, summary)
            summary
        }
    }

    suspend fun generateImage(
        prompt: String,
        width: Int = 512,
        height: Int = 512,
        steps: Int = 12,
        guidanceScale: Float = 7.5f,
        seed: Long = System.currentTimeMillis(),
        initImage: Bitmap? = null,
        strength: Float = 0.65f,
        onProgress: (Float, String) -> Unit
    ): Result<Bitmap> = withContext(Dispatchers.IO) {
        runCatching {
            if (!isLoaded) load().getOrThrow()
            val ortEnv = env ?: error("ORT environment null")
            val opts = sessionOptions()

            val targetW = if (width >= 512) 512 else 384
            val targetH = if (height >= 512) 512 else 384
            val latentW = targetW / 8
            val latentH = targetH / 8
            val latentCount = 4 * latentH * latentW

            onProgress(0.05f, "Encoding prompt")
            val condTokens = tokenizeClip(prompt)
            val uncondTokens = tokenizeClip("")

            // 1. Run text_encoder and release immediately
            val (promptEmbeddings, uncondEmbeddings) = ortEnv.createSession(
                File(modelDir, "text_encoder/model.onnx").absolutePath,
                opts
            ).use { textSession ->
                runTextEncoder(ortEnv, textSession, condTokens) to
                    runTextEncoder(ortEnv, textSession, uncondTokens)
            }
            currentCoroutineContext().ensureActive()

            // 2. Initialize latents (Gaussian noise or Img2Img VAE Encoder)
            val rng = Random(seed)
            val latents = FloatArray(latentCount) { gaussian(rng) }
            val startStep: Int = if (initImage != null) {
                onProgress(0.15f, "Encoding reference image")
                val resizedInit = Bitmap.createScaledBitmap(initImage, targetW, targetH, true)
                val initChw = NativeImageBridge.nativeBitmapToNormalizedChw(resizedInit, true)
                    ?: error("Native Img2Img tensor conversion failed")
                resizedInit.recycle()
                ortEnv.createSession(File(modelDir, "vae_encoder/model.onnx").absolutePath, opts).use { vaeEnc ->
                    val inName = vaeEnc.inputNames.first()
                    createFloatLikeTensor(ortEnv, vaeEnc, inName, initChw, longArrayOf(1, 3, targetH.toLong(), targetW.toLong())).use { imgTensor ->
                        vaeEnc.run(mapOf(inName to imgTensor)).use { out ->
                            val encodedFloats = readTensorAsFloats(out.first().value as OnnxTensor)
                            val alpha = (1f - strength).coerceIn(0.1f, 0.9f)
                            for (i in 0 until minOf(latentCount, encodedFloats.size)) {
                                val scaled = encodedFloats[i] * 0.18215f
                                latents[i] = scaled * alpha + latents[i] * (1f - alpha)
                            }
                        }
                    }
                }
                (steps * (1f - strength)).toInt().coerceIn(0, steps - 1)
            } else {
                0
            }

            // 3. UNet iterative denoising (batch = 2 across sample, timestep, and encoder_hidden_states)
            val combinedEmb = FloatArray(uncondEmbeddings.size + promptEmbeddings.size).apply {
                System.arraycopy(uncondEmbeddings, 0, this, 0, uncondEmbeddings.size)
                System.arraycopy(promptEmbeddings, 0, this, uncondEmbeddings.size, promptEmbeddings.size)
            }
            val embHiddenDim = promptEmbeddings.size / 77

            ortEnv.createSession(File(modelDir, "unet/model.onnx").absolutePath, opts).use { unetSession ->
                val inputNames = unetSession.inputNames.toList()
                val sampleName = inputNames.firstOrNull { it.contains("sample", true) } ?: inputNames[0]
                val timestepName = inputNames.firstOrNull { it.contains("time", true) } ?: inputNames[1]
                val embName = inputNames.firstOrNull { it.contains("hidden", true) || it.contains("encoder", true) } ?: inputNames[2]

                val totalActiveSteps = (steps - startStep).coerceAtLeast(1)
                for (stepIdx in startStep until steps) {
                    currentCoroutineContext().ensureActive()
                    val t = ((1000L * (steps - stepIdx)) / steps).coerceAtLeast(1L)
                    val progress = 0.20f + 0.65f * ((stepIdx - startStep + 1).toFloat() / totalActiveSteps)
                    onProgress(progress, "Generating step ${stepIdx + 1}/$steps")

                    val doubledLatents = FloatArray(latentCount * 2).apply {
                        System.arraycopy(latents, 0, this, 0, latentCount)
                        System.arraycopy(latents, 0, this, latentCount, latentCount)
                    }

                    val sampleShape = longArrayOf(2, 4, latentH.toLong(), latentW.toLong())
                    val embShape = longArrayOf(2, 77, embHiddenDim.toLong())

                    createFloatLikeTensor(ortEnv, unetSession, sampleName, doubledLatents, sampleShape).use { sampleTensor ->
                        createTimestepTensor(ortEnv, unetSession, timestepName, t, batchSize = 2).use { tTensor ->
                            createFloatLikeTensor(ortEnv, unetSession, embName, combinedEmb, embShape).use { embTensor ->
                                val inputs = mapOf(
                                    sampleName to sampleTensor,
                                    timestepName to tTensor,
                                    embName to embTensor
                                )
                                unetSession.run(inputs).use { unetOut ->
                                    val pred = readTensorAsFloats(unetOut.first().value as OnnxTensor)
                                    val stepScale = 1.0f / steps
                                    for (i in 0 until latentCount) {
                                        val noiseUncond = pred[i]
                                        val noiseText = pred[latentCount + i]
                                        val guidedNoise = noiseUncond + guidanceScale * (noiseText - noiseUncond)
                                        latents[i] -= guidedNoise * stepScale
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // 4. VAE Decoder -> native C++ RGB Bitmap
            onProgress(0.90f, "Decoding image")
            val scaledLatents = FloatArray(latentCount) { i -> latents[i] / 0.18215f }
            val outBitmap = Bitmap.createBitmap(targetW, targetH, Bitmap.Config.ARGB_8888)
            ortEnv.createSession(File(modelDir, "vae_decoder/model.onnx").absolutePath, opts).use { vaeDec ->
                val decInName = vaeDec.inputNames.first()
                val shape = longArrayOf(1, 4, latentH.toLong(), latentW.toLong())
                createFloatLikeTensor(ortEnv, vaeDec, decInName, scaledLatents, shape).use { latentTensor ->
                    vaeDec.run(mapOf(decInName to latentTensor)).use { decOut ->
                        val chwOut = readTensorAsFloats(decOut.first().value as OnnxTensor)
                        NativeImageBridge.nativeChwToBitmap(chwOut, outBitmap)
                    }
                }
            }

            onProgress(1.0f, "Completed")
            outBitmap
        }
    }

    private fun sessionOptions(): OrtSession.SessionOptions =
        OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            setIntraOpNumThreads(4)
        }

    private fun runTextEncoder(
        ortEnv: OrtEnvironment,
        session: OrtSession,
        tokens: IntArray
    ): FloatArray {
        val inName = session.inputNames.first()
        createIntLikeTensor(ortEnv, session, inName, tokens, longArrayOf(1, 77)).use { tokTensor ->
            session.run(mapOf(inName to tokTensor)).use { result ->
                return readTensorAsFloats(result.first().value as OnnxTensor)
            }
        }
    }

    private fun createIntLikeTensor(
        env: OrtEnvironment,
        session: OrtSession,
        name: String,
        values: IntArray,
        shape: LongArray
    ): OnnxTensor {
        val info = session.inputInfo[name]?.info as? TensorInfo
        return if (info?.type == OnnxJavaType.INT64) {
            val buf = ByteBuffer.allocateDirect(values.size * 8)
                .order(ByteOrder.nativeOrder())
                .asLongBuffer()
                .apply {
                    for (v in values) put(v.toLong())
                    rewind()
                }
            OnnxTensor.createTensor(env, buf, shape)
        } else {
            val buf = ByteBuffer.allocateDirect(values.size * 4)
                .order(ByteOrder.nativeOrder())
                .asIntBuffer()
                .apply {
                    put(values)
                    rewind()
                }
            OnnxTensor.createTensor(env, buf, shape)
        }
    }

    private fun createTimestepTensor(
        env: OrtEnvironment,
        session: OrtSession,
        name: String,
        timestep: Long,
        batchSize: Int
    ): OnnxTensor {
        val info = session.inputInfo[name]?.info as? TensorInfo
        val shape = if ((info?.shape?.size ?: 1) == 0) longArrayOf() else longArrayOf(batchSize.toLong())
        val count = if (shape.isEmpty()) 1 else batchSize
        return when (info?.type) {
            OnnxJavaType.FLOAT16 -> {
                val half = floatToHalf(timestep.toFloat())
                val buf = ByteBuffer.allocateDirect(count * 2).order(ByteOrder.nativeOrder()).asShortBuffer().apply {
                    for (i in 0 until count) put(half)
                    rewind()
                }
                OnnxTensor.createTensor(env, buf, shape, OnnxJavaType.FLOAT16)
            }
            OnnxJavaType.FLOAT -> {
                val buf = ByteBuffer.allocateDirect(count * 4).order(ByteOrder.nativeOrder()).asFloatBuffer().apply {
                    for (i in 0 until count) put(timestep.toFloat())
                    rewind()
                }
                OnnxTensor.createTensor(env, buf, shape)
            }
            OnnxJavaType.INT32 -> {
                val buf = ByteBuffer.allocateDirect(count * 4).order(ByteOrder.nativeOrder()).asIntBuffer().apply {
                    for (i in 0 until count) put(timestep.toInt())
                    rewind()
                }
                OnnxTensor.createTensor(env, buf, shape)
            }
            else -> {
                val buf = ByteBuffer.allocateDirect(count * 8).order(ByteOrder.nativeOrder()).asLongBuffer().apply {
                    for (i in 0 until count) put(timestep)
                    rewind()
                }
                OnnxTensor.createTensor(env, buf, shape)
            }
        }
    }

    private fun createFloatLikeTensor(
        env: OrtEnvironment,
        session: OrtSession,
        name: String,
        values: FloatArray,
        shape: LongArray
    ): OnnxTensor {
        val info = session.inputInfo[name]?.info as? TensorInfo
        return if (info?.type == OnnxJavaType.FLOAT16) {
            val buf = ByteBuffer.allocateDirect(values.size * 2)
                .order(ByteOrder.nativeOrder())
                .asShortBuffer()
            for (v in values) buf.put(floatToHalf(v))
            buf.rewind()
            OnnxTensor.createTensor(env, buf, shape, OnnxJavaType.FLOAT16)
        } else {
            val buf = ByteBuffer.allocateDirect(values.size * 4)
                .order(ByteOrder.nativeOrder())
                .asFloatBuffer()
                .apply {
                    put(values)
                    rewind()
                }
            OnnxTensor.createTensor(env, buf, shape)
        }
    }

    private fun readTensorAsFloats(tensor: OnnxTensor): FloatArray {
        return when (tensor.info.type) {
            OnnxJavaType.FLOAT16 -> {
                val sb: ShortBuffer = tensor.shortBuffer
                val out = FloatArray(sb.remaining())
                for (i in out.indices) out[i] = halfToFloat(sb.get(i))
                out
            }
            else -> {
                val fb = tensor.floatBuffer
                val out = FloatArray(fb.remaining())
                fb.get(out)
                out
            }
        }
    }

    private fun floatToHalf(value: Float): Short {
        val bits = java.lang.Float.floatToIntBits(value)
        val sign = (bits ushr 16) and 0x8000
        var valBits = (bits and 0x7fffffff) + 0x1000
        if (valBits >= 0x47800000) {
            return if ((bits and 0x7fffffff) >= 0x47800000) {
                if (valBits < 0x7f800000) (sign or 0x7c00).toShort()
                else (sign or 0x7c00 or ((bits and 0x007fffff) ushr 13)).toShort()
            } else {
                (sign or 0x7bff).toShort()
            }
        }
        if (valBits >= 0x38800000) {
            return (sign or ((valBits - 0x38000000) ushr 13)).toShort()
        }
        if (valBits < 0x33000000) return sign.toShort()
        valBits = (bits and 0x7fffffff) ushr 23
        val mantissa = (bits and 0x007fffff) or 0x00800000
        return (sign or ((mantissa + (0x7f - valBits).let { if (it > 0) (1 shl (it - 1)) else 0 }) ushr (126 - valBits + 13))).toShort()
    }

    private fun halfToFloat(half: Short): Float {
        val h = half.toInt() and 0xFFFF
        val sign = (h and 0x8000) shl 16
        val exp = (h ushr 10) and 0x1F
        val mant = h and 0x03FF
        val bits = when (exp) {
            0 -> if (mant == 0) sign else {
                var m = mant
                var e = 127 - 14
                while ((m and 0x0400) == 0) {
                    m = m shl 1
                    e--
                }
                sign or (e shl 23) or ((m and 0x03FF) shl 13)
            }
            31 -> sign or 0x7F800000 or (mant shl 13)
            else -> sign or ((exp + 112) shl 23) or (mant shl 13)
        }
        return java.lang.Float.intBitsToFloat(bits)
    }

    private fun tokenizeClip(text: String): IntArray {
        val sot = 49406
        val eot = 49407
        val ids = IntArray(77) { eot }
        ids[0] = sot
        val words = text.lowercase().trim().split(Regex("\\s+")).filter { it.isNotEmpty() }
        var pos = 1
        for (rawWord in words) {
            if (pos >= 76) break
            val bpeTokens = applyBpe(rawWord)
            for (tok in bpeTokens) {
                if (pos >= 76) break
                val id = vocab[tok] ?: vocab["$rawWord</w>"] ?: vocab[rawWord] ?: 266
                ids[pos++] = id
            }
        }
        return ids
    }

    private fun applyBpe(token: String): List<String> {
        if (token.isEmpty()) return emptyList()
        if (bpeRanks.isEmpty()) return listOf("$token</w>")
        var word = token.mapIndexed { idx, ch ->
            if (idx == token.lastIndex) "$ch</w>" else ch.toString()
        }
        if (word.size == 1) return word

        while (true) {
            var bestPair: Pair<String, String>? = null
            var bestRank = Int.MAX_VALUE
            for (i in 0 until word.size - 1) {
                val pair = word[i] to word[i + 1]
                val rank = bpeRanks[pair] ?: Int.MAX_VALUE
                if (rank < bestRank) {
                    bestRank = rank
                    bestPair = pair
                }
            }
            if (bestPair == null || bestRank == Int.MAX_VALUE) break
            val (first, second) = bestPair
            val next = ArrayList<String>(word.size)
            var i = 0
            while (i < word.size) {
                if (i < word.size - 1 && word[i] == first && word[i + 1] == second) {
                    next.add(first + second)
                    i += 2
                } else {
                    next.add(word[i])
                    i += 1
                }
            }
            word = next
            if (word.size == 1) break
        }
        return word
    }

    private fun gaussian(rng: Random): Float {
        val u1 = rng.nextFloat().coerceAtLeast(1e-6f)
        val u2 = rng.nextFloat()
        return (sqrt(-2.0 * ln(u1.toDouble())) * cos(2.0 * Math.PI * u2.toDouble())).toFloat()
    }

    companion object {
        private const val TAG = "ArtixTinySD"
    }
}
