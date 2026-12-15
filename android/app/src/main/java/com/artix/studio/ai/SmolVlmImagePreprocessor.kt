package com.artix.studio.ai

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.booleanOrNull
import kotlinx.serialization.json.floatOrNull
import kotlinx.serialization.json.intOrNull
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import java.io.File
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Configuration parsed directly from SmolVLM-256M-Instruct's `preprocessor_config.json`
 * (`Idefics3ImageProcessor`).
 */
data class Idefics3PreprocessorConfig(
    val doImageSplitting: Boolean = true,
    val patchSizeEdge: Int = 512,
    val resizeLongestEdge: Int = 2048,
    val rescaleFactor: Float = 1f / 255f,
    val imageMean: FloatArray = floatArrayOf(0.5f, 0.5f, 0.5f),
    val imageStd: FloatArray = floatArrayOf(0.5f, 0.5f, 0.5f)
) {
    companion object {
        fun fromModelDir(modelDir: File): Idefics3PreprocessorConfig {
            val file = File(modelDir, "preprocessor_config.json")
            if (!file.exists()) return Idefics3PreprocessorConfig()
            return parseJson(file.readText())
        }

        fun parseJson(rawJson: String): Idefics3PreprocessorConfig {
            val obj = Json.parseToJsonElement(rawJson).jsonObject
            val doSplit = obj["do_image_splitting"]?.jsonPrimitive?.booleanOrNull ?: true
            val maxEdge = obj["max_image_size"]?.jsonObject?.get("longest_edge")?.jsonPrimitive?.intOrNull ?: 512
            val longestEdge = obj["size"]?.jsonObject?.get("longest_edge")?.jsonPrimitive?.intOrNull ?: 2048
            val rescale = obj["rescale_factor"]?.jsonPrimitive?.floatOrNull ?: (1f / 255f)
            val meanArr = obj["image_mean"]?.jsonArray?.mapNotNull { it.jsonPrimitive.floatOrNull }
            val stdArr = obj["image_std"]?.jsonArray?.mapNotNull { it.jsonPrimitive.floatOrNull }

            return Idefics3PreprocessorConfig(
                doImageSplitting = doSplit,
                patchSizeEdge = maxEdge.coerceIn(128, 1024),
                resizeLongestEdge = longestEdge.coerceAtLeast(maxEdge),
                rescaleFactor = rescale,
                imageMean = if (meanArr != null && meanArr.size == 3) meanArr.toFloatArray() else floatArrayOf(0.5f, 0.5f, 0.5f),
                imageStd = if (stdArr != null && stdArr.size == 3) stdArr.toFloatArray() else floatArrayOf(0.5f, 0.5f, 0.5f)
            )
        }
    }
}

data class SmolVlmTensorBatch(
    val pixelValues: FloatArray,
    val pixelValuesShape: LongArray,
    val pixelAttentionMask: ByteArray,
    val pixelAttentionMaskShape: LongArray,
    val numPatches: Int,
    val tileEdge: Int
) {
    fun validateShapes() {
        require(pixelValuesShape.size == 5) {
            "SmolVLM pixel_values must be rank 5 [batch, num_images, 3, H, W], got rank=${pixelValuesShape.size}"
        }
        require(pixelAttentionMaskShape.size == 4) {
            "SmolVLM pixel_attention_mask must be rank 4 [batch, num_images, H, W], got rank=${pixelAttentionMaskShape.size}"
        }
        val expectedPixelCount = pixelValuesShape.fold(1L) { acc, d -> acc * d }.toInt()
        val expectedMaskCount = pixelAttentionMaskShape.fold(1L) { acc, d -> acc * d }.toInt()
        require(pixelValues.size == expectedPixelCount) {
            "pixel_values buffer length (${pixelValues.size}) != shape product ($expectedPixelCount)"
        }
        require(pixelAttentionMask.size == expectedMaskCount) {
            "pixel_attention_mask buffer length (${pixelAttentionMask.size}) != shape product ($expectedMaskCount)"
        }
        require(pixelValuesShape[0] == pixelAttentionMaskShape[0] &&
            pixelValuesShape[1] == pixelAttentionMaskShape[1] &&
            pixelValuesShape[3] == pixelAttentionMaskShape[2] &&
            pixelValuesShape[4] == pixelAttentionMaskShape[3] &&
            pixelValuesShape[2] == 3L
        ) {
            "SmolVLM shape mismatch between pixel_values ${pixelValuesShape.contentToString()} and mask ${pixelAttentionMaskShape.contentToString()}"
        }
        for (v in pixelValues) {
            require(v.isFinite()) { "Non-finite pixel_values entry detected" }
        }
    }
}

/**
 * Pure Kotlin implementation of Hugging Face's `Idefics3ImageProcessor` for SmolVLM-256M-Instruct:
 * - Resizes preserving aspect ratio up to `size.longest_edge`
 * - Splits into `patchSizeEdge x patchSizeEdge` (512x512) crops + global overview patch (if splitting enabled)
 * - Zero-pads each tile to [512, 512] with exact `pixel_attention_mask` (1 for real pixels, 0 for padding)
 * - Emits 5D `pixel_values` [1, num_images, 3, 512, 512] and 4D `pixel_attention_mask` [1, num_images, 512, 512]
 */
object SmolVlmImagePreprocessor {

    fun preprocessArgb(
        argbPixels: IntArray,
        srcWidth: Int,
        srcHeight: Int,
        config: Idefics3PreprocessorConfig = Idefics3PreprocessorConfig(),
        maxTilesPerAxis: Int = 2,
        enableSplitting: Boolean = config.doImageSplitting
    ): SmolVlmTensorBatch {
        require(srcWidth > 0 && srcHeight > 0) { "Invalid image dimensions: ${srcWidth}x${srcHeight}" }
        require(argbPixels.size == srcWidth * srcHeight) {
            "Expected ${srcWidth * srcHeight} ARGB pixels, got ${argbPixels.size}"
        }

        val edge = config.patchSizeEdge
        val patches = mutableListOf<PatchPixels>()

        val shouldSplit = enableSplitting && max(srcWidth, srcHeight) > edge
        if (shouldSplit) {
            val maxAllowedEdge = min(config.resizeLongestEdge, edge * maxTilesPerAxis.coerceIn(1, 4))
            val (fitW, fitH) = computeAspectFitSize(srcWidth, srcHeight, maxAllowedEdge)
            val cols = ceil(fitW.toDouble() / edge).toInt().coerceAtLeast(1)
            val rows = ceil(fitH.toDouble() / edge).toInt().coerceAtLeast(1)
            val resizedAll = resizeBilinear(argbPixels, srcWidth, srcHeight, fitW, fitH)

            val tileW = ceil(fitW.toDouble() / cols).toInt().coerceAtMost(edge)
            val tileH = ceil(fitH.toDouble() / rows).toInt().coerceAtMost(edge)

            for (r in 0 until rows) {
                for (c in 0 until cols) {
                    val x0 = c * tileW
                    val y0 = r * tileH
                    val x1 = min(x0 + tileW, fitW)
                    val y1 = min(y0 + tileH, fitH)
                    val cw = (x1 - x0).coerceAtLeast(1)
                    val ch = (y1 - y0).coerceAtLeast(1)
                    val crop = IntArray(cw * ch)
                    for (yy in 0 until ch) {
                        System.arraycopy(resizedAll, (y0 + yy) * fitW + x0, crop, yy * cw, cw)
                    }
                    patches += PatchPixels(crop, cw, ch)
                }
            }
        }

        // Global overview patch (scaled preserving aspect ratio inside 512x512)
        val (globalW, globalH) = computeAspectFitSize(srcWidth, srcHeight, edge)
        val globalPixels = resizeBilinear(argbPixels, srcWidth, srcHeight, globalW, globalH)
        patches += PatchPixels(globalPixels, globalW, globalH)

        val numPatches = patches.size
        val planeSize = edge * edge
        val patchFloats = 3 * planeSize
        val pixelValues = FloatArray(numPatches * patchFloats)
        val mask = ByteArray(numPatches * planeSize)

        val mean0 = config.imageMean[0]
        val mean1 = config.imageMean[1]
        val mean2 = config.imageMean[2]
        val std0 = config.imageStd[0].coerceAtLeast(1e-6f)
        val std1 = config.imageStd[1].coerceAtLeast(1e-6f)
        val std2 = config.imageStd[2].coerceAtLeast(1e-6f)
        val scale = config.rescaleFactor

        patches.forEachIndexed { patchIdx, patch ->
            val floatBase = patchIdx * patchFloats
            val maskBase = patchIdx * planeSize
            for (y in 0 until patch.height) {
                for (x in 0 until patch.width) {
                    val argb = patch.argb[y * patch.width + x]
                    val r = ((argb ushr 16) and 0xFF) * scale
                    val g = ((argb ushr 8) and 0xFF) * scale
                    val b = (argb and 0xFF) * scale

                    val dstIdx = y * edge + x
                    pixelValues[floatBase + dstIdx] = (r - mean0) / std0
                    pixelValues[floatBase + planeSize + dstIdx] = (g - mean1) / std1
                    pixelValues[floatBase + planeSize * 2 + dstIdx] = (b - mean2) / std2
                    mask[maskBase + dstIdx] = 1
                }
            }
        }

        return SmolVlmTensorBatch(
            pixelValues = pixelValues,
            pixelValuesShape = longArrayOf(1L, numPatches.toLong(), 3L, edge.toLong(), edge.toLong()),
            pixelAttentionMask = mask,
            pixelAttentionMaskShape = longArrayOf(1L, numPatches.toLong(), edge.toLong(), edge.toLong()),
            numPatches = numPatches,
            tileEdge = edge
        ).apply { validateShapes() }
    }

    private data class PatchPixels(val argb: IntArray, val width: Int, val height: Int)

    private fun computeAspectFitSize(srcW: Int, srcH: Int, longestEdge: Int): Pair<Int, Int> {
        val maxSide = max(srcW, srcH).toDouble()
        if (maxSide <= 0.0) return longestEdge to longestEdge
        val ratio = longestEdge.toDouble() / maxSide
        val w = (srcW * ratio).roundToInt().coerceIn(1, longestEdge)
        val h = (srcH * ratio).roundToInt().coerceIn(1, longestEdge)
        return w to h
    }

    private fun resizeBilinear(src: IntArray, srcW: Int, srcH: Int, dstW: Int, dstH: Int): IntArray {
        if (srcW == dstW && srcH == dstH) return src.copyOf()
        val out = IntArray(dstW * dstH)
        val xScale = if (dstW > 1) (srcW - 1).toFloat() / (dstW - 1) else 0f
        val yScale = if (dstH > 1) (srcH - 1).toFloat() / (dstH - 1) else 0f

        for (y in 0 until dstH) {
            val fy = y * yScale
            val y0 = fy.toInt().coerceIn(0, srcH - 1)
            val y1 = min(y0 + 1, srcH - 1)
            val dy = fy - y0

            for (x in 0 until dstW) {
                val fx = x * xScale
                val x0 = fx.toInt().coerceIn(0, srcW - 1)
                val x1 = min(x0 + 1, srcW - 1)
                val dx = fx - x0

                val c00 = src[y0 * srcW + x0]
                val c10 = src[y0 * srcW + x1]
                val c01 = src[y1 * srcW + x0]
                val c11 = src[y1 * srcW + x1]

                val r = bilerp((c00 ushr 16) and 0xFF, (c10 ushr 16) and 0xFF, (c01 ushr 16) and 0xFF, (c11 ushr 16) and 0xFF, dx, dy)
                val g = bilerp((c00 ushr 8) and 0xFF, (c10 ushr 8) and 0xFF, (c01 ushr 8) and 0xFF, (c11 ushr 8) and 0xFF, dx, dy)
                val b = bilerp(c00 and 0xFF, c10 and 0xFF, c01 and 0xFF, c11 and 0xFF, dx, dy)
                out[y * dstW + x] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
        return out
    }

    private fun bilerp(c00: Int, c10: Int, c01: Int, c11: Int, dx: Float, dy: Float): Int {
        val top = c00 + (c10 - c00) * dx
        val bot = c01 + (c11 - c01) * dx
        return (top + (bot - top) * dy).roundToInt().coerceIn(0, 255)
    }
}
