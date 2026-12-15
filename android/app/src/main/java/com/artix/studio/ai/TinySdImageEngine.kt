package com.artix.studio.ai

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.graphics.Bitmap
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
import java.nio.FloatBuffer
import java.nio.IntBuffer
import java.nio.LongBuffer
import java.nio.ShortBuffer
import kotlin.math.cos
import kotlin.math.ln
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * Real offline Stable Diffusion (Tiny-SD FP16 ONNX) engine via ONNX Runtime Mobile.
 * Dynamically adapts tensors to FLOAT / FLOAT16 / INT32 / INT64 based on ONNX graph inputInfo,
 * and loads/disposes text_encoder -> vae_encoder -> unet -> vae_decoder sequentially.
 */
class TinySdImageEngine(
    private val modelDir: File
) : ManagedAiEngine {

    override val modelId: ModelId = ModelId.TINY_SD_FP16
    override var isLoaded: Boolean = false
        private set

    private var env: OrtEnvironment? = null
    private var vocab: Map<String, Int> = emptyMap()

    override suspend fun load(): Result<Unit> = withContext(Dispatchers.IO) {
        runCatching {
            val required = listOf(
                "text_encoder/model.onnx",
                "unet/model.onnx",
                "vae_decoder/model.onnx",
                "vae_encoder/model.onnx",
                "tokenizer/vocab.json"
            )
            for (rel in required) {
                require(File(modelDir, rel).exists()) { "Missing Tiny-SD file: $rel" }
            }
            env = OrtEnvironment.getEnvironment()
            val vocabText = File(modelDir, "tokenizer/vocab.json").readText()
            val jsonObj = Json.parseToJsonElement(vocabText).jsonObject
            vocab = jsonObj.mapValues { it.value.jsonPrimitive.content.toIntOrNull() ?: 0 }
            isLoaded = true
        }
    }

    override suspend fun unload() = withContext(Dispatchers.IO) {
        vocab = emptyMap()
        isLoaded = false
    }

    suspend fun runSelfTest(): Result<String> = withContext(Dispatchers.IO) {
        runCatching {
            if (!isLoaded) load().getOrThrow()
            val ortEnv = env ?: error("ORT environment null")
            val opts = sessionOptions()
            ortEnv.createSession(File(modelDir, "text_encoder/model.onnx").absolutePath, opts).use { textEnc ->
                val tokens = tokenizeClip("studio graphic background")
                val inputName = textEnc.inputNames.first()
                createIntLikeTensor(ortEnv, textEnc, inputName, tokens, longArrayOf(1, 77)).use { tokTensor ->
                    textEnc.run(mapOf(inputName to tokTensor)).use { out ->
                        "Tiny-SD text_encoder verified: ${out.first().value.info}"
                    }
                }
            }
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
            val promptEmbeddings: FloatArray
            val uncondEmbeddings: FloatArray
            ortEnv.createSession(File(modelDir, "text_encoder/model.onnx").absolutePath, opts).use { textSession ->
                promptEmbeddings = runTextEncoder(ortEnv, textSession, condTokens)
                uncondEmbeddings = runTextEncoder(ortEnv, textSession, uncondTokens)
            }
            currentCoroutineContext().ensureActive()

            // 2. Initialize latents (Gaussian noise or Img2Img VAE Encoder)
            val rng = Random(seed)
            val latents = FloatArray(latentCount) { gaussian(rng) }
            val startStep: Int
            if (initImage != null) {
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
                startStep = (steps * (1f - strength)).toInt().coerceIn(0, steps - 1)
            } else {
                startStep = 0
            }

            // 3. UNet iterative denoising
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
                    val timestepShape = longArrayOf(1)
                    val embShape = longArrayOf(2, 77, embHiddenDim.toLong())

                    createFloatLikeTensor(ortEnv, unetSession, sampleName, doubledLatents, sampleShape).use { sampleTensor ->
                        createScalarTimestepTensor(ortEnv, unetSession, timestepName, t, timestepShape).use { tTensor ->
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
            runCatching { addNnapi() }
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
            val longs = LongArray(values.size) { values[it].toLong() }
            OnnxTensor.createTensor(env, LongBuffer.wrap(longs), shape)
        } else {
            OnnxTensor.createTensor(env, IntBuffer.wrap(values), shape)
        }
    }

    private fun createScalarTimestepTensor(
        env: OrtEnvironment,
        session: OrtSession,
        name: String,
        timestep: Long,
        shape: LongArray
    ): OnnxTensor {
        val info = session.inputInfo[name]?.info as? TensorInfo
        return when (info?.type) {
            OnnxJavaType.FLOAT16 -> {
                val half = floatToHalf(timestep.toFloat())
                val buf = ByteBuffer.allocateDirect(2).order(ByteOrder.nativeOrder()).asShortBuffer().apply {
                    put(half)
                    rewind()
                }
                OnnxTensor.createTensor(env, buf, shape, OnnxJavaType.FLOAT16)
            }
            OnnxJavaType.FLOAT -> OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArrayOf(timestep.toFloat())), shape)
            OnnxJavaType.INT32 -> OnnxTensor.createTensor(env, IntBuffer.wrap(intArrayOf(timestep.toInt())), shape)
            else -> OnnxTensor.createTensor(env, LongBuffer.wrap(longArrayOf(timestep)), shape)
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
            OnnxTensor.createTensor(env, FloatBuffer.wrap(values), shape)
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
        for (w in words) {
            if (pos >= 76) break
            val id = vocab["$w</w>"] ?: vocab[w] ?: 266
            ids[pos++] = id
        }
        return ids
    }

    private fun gaussian(rng: Random): Float {
        val u1 = rng.nextFloat().coerceAtLeast(1e-6f)
        val u2 = rng.nextFloat()
        return (sqrt(-2.0 * ln(u1.toDouble())) * cos(2.0 * Math.PI * u2.toDouble())).toFloat()
    }
}
