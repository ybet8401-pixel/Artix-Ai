package com.artix.studio

import com.artix.studio.ai.DeviceCapabilityInspector
import com.artix.studio.ai.Idefics3PreprocessorConfig
import com.artix.studio.ai.ManagedAiEngine
import com.artix.studio.ai.ModelId
import com.artix.studio.ai.ModelInstallState
import com.artix.studio.ai.ModelLifecycleManager
import com.artix.studio.ai.ModelManifest
import com.artix.studio.ai.OperatingMode
import com.artix.studio.ai.SmolVlmImagePreprocessor
import com.artix.studio.data.schema.ActionCommand
import com.artix.studio.data.schema.ActionType
import com.artix.studio.data.schema.DesignDocument
import com.artix.studio.data.schema.DesignPreset
import com.artix.studio.data.schema.LayerType
import com.artix.studio.engine.DocumentEngine
import kotlinx.coroutines.test.runTest
import kotlinx.serialization.json.Json
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

class ArtixCoreTests {

    @Test
    fun modelManifestContainsAllWeightsAndConfigFilesWithSha256() {
        assertEquals(3, ModelManifest.allModels.size)
        assertEquals(10, ModelManifest.smolVlm.files.size)
        assertEquals(1, ModelManifest.qwen3.files.size)
        assertEquals(10, ModelManifest.tinySd.files.size)

        val shaRegex = Regex("^[0-9a-f]{64}$")
        ModelManifest.allModels.forEach { spec ->
            assertTrue(spec.files.isNotEmpty())
            assertEquals(spec.files.sumOf { it.sizeBytes }, spec.totalBytes)
            assertTrue(spec.totalBytes > 0L)
            assertTrue(ModelManifest.manifestFingerprint(spec).isNotBlank())
            spec.files.forEach { file ->
                assertTrue(file.downloadUrl.startsWith("https://huggingface.co/"))
                assertTrue(file.downloadUrl.contains(spec.pinnedRevision))
                assertTrue("Invalid SHA-256 for ${file.relativePath}", shaRegex.matches(file.sha256))
                assertTrue(file.sizeBytes > 0L)
            }
        }
    }

    @Test
    fun modelInstallStateCoversAllEightRequiredLifecycleStages() {
        val expected = setOf(
            "NOT_DOWNLOADED",
            "DOWNLOADING",
            "VERIFYING",
            "INSTALLING",
            "INITIALIZING",
            "RUNNING_INFERENCE_TEST",
            "READY",
            "FAILED"
        )
        assertEquals(expected, ModelInstallState.entries.map { it.name }.toSet())
    }

    @Test
    fun smolVlmPreprocessorEmitsRank5PixelValuesAndRank4AttentionMask() {
        val rawPreprocessorJson = """
            {
              "do_image_splitting": true,
              "max_image_size": {"longest_edge": 512},
              "size": {"longest_edge": 2048},
              "rescale_factor": 0.00392156862745098,
              "image_mean": [0.5, 0.5, 0.5],
              "image_std": [0.5, 0.5, 0.5]
            }
        """.trimIndent()
        val config = Idefics3PreprocessorConfig.parseJson(rawPreprocessorJson)
        assertTrue(config.doImageSplitting)
        assertEquals(512, config.patchSizeEdge)
        assertEquals(2048, config.resizeLongestEdge)

        // Wide 1200x600 image exercises both multi-patch splitting and zero-padding mask boundaries
        val srcW = 1200
        val srcH = 600
        val argb = IntArray(srcW * srcH) { (0xFF shl 24) or (200 shl 16) or (100 shl 8) or 50 }
        val batch = SmolVlmImagePreprocessor.preprocessArgb(
            argbPixels = argb,
            srcWidth = srcW,
            srcHeight = srcH,
            config = config,
            maxTilesPerAxis = 2,
            enableSplitting = true
        )
        batch.validateShapes()

        assertEquals(5, batch.pixelValuesShape.size)
        assertEquals(4, batch.pixelAttentionMaskShape.size)
        assertEquals(1L, batch.pixelValuesShape[0])
        assertTrue(batch.numPatches >= 2)
        assertEquals(batch.numPatches.toLong(), batch.pixelValuesShape[1])
        assertEquals(3L, batch.pixelValuesShape[2])
        assertEquals(512L, batch.pixelValuesShape[3])
        assertEquals(512L, batch.pixelValuesShape[4])

        // Global patch (last tile) is 512x256 -> top rows mask=1, bottom padded rows mask=0
        val lastPatchMaskOffset = (batch.numPatches - 1) * 512 * 512
        assertEquals(1.toByte(), batch.pixelAttentionMask[lastPatchMaskOffset])
        assertEquals(0.toByte(), batch.pixelAttentionMask[lastPatchMaskOffset + 400 * 512])

        // Normalized pixel values stay within [-1.01, 1.01]
        for (v in batch.pixelValues) {
            assertTrue("Normalized pixel out of bounds: $v", v in -1.01f..1.01f)
        }
    }

    @Test
    fun deviceCapabilityBlocksDiffusionOnLowRamOrNonArm64() {
        val lowRam = DeviceCapabilityInspector.evaluateCapabilities(
            totalRamMb = 4096L,
            availableRamMb = 1600L,
            freeStorageMb = 12000L,
            primaryAbi = "arm64-v8a",
            isArm64 = true,
            gpuRenderer = "Adreno 619",
            supportsOpenGlEs3 = true,
            supportsNnapi = true
        )
        assertFalse(lowRam.canRunLocalImageGeneration)
        assertEquals(OperatingMode.LOW_MEMORY, lowRam.recommendedMode)
        assertNotNull(lowRam.imageGenerationIncompatibilityReason)

        val flagship = DeviceCapabilityInspector.evaluateCapabilities(
            totalRamMb = 12288L,
            availableRamMb = 6200L,
            freeStorageMb = 32000L,
            primaryAbi = "arm64-v8a",
            isArm64 = true,
            gpuRenderer = "Adreno 750",
            supportsOpenGlEs3 = true,
            supportsNnapi = true
        )
        assertTrue(flagship.canRunLocalImageGeneration)
        assertEquals(OperatingMode.HIGH_PERFORMANCE, flagship.recommendedMode)
    }

    @Test
    fun documentEngineMutatesOnlyTargetLogoLayerAndPreservesArabicTashkeel() {
        val arabicHeadline = "تَصْمِيمٌ إِبْدَاعِيٌّ مُلْهِمٌ"
        val doc = DocumentEngine.createNewDesign(
            title = "اختبار التصميم",
            prompt = "Luxury dark product stage",
            headlineText = arabicHeadline,
            preset = DesignPreset.INSTAGRAM_POST,
            languageCode = "ar"
        )

        val logoBefore = doc.layers.first { it.type == LayerType.LOGO }
        val textBefore = doc.layers.first { it.type == LayerType.TEXT }
        assertTrue(textBefore.isRtl)
        assertEquals(arabicHeadline, textBefore.textContent)

        val updated = DocumentEngine.applyActionCommand(
            doc,
            ActionCommand(
                action = ActionType.UPDATE_LAYER,
                layer_id = logoBefore.id,
                property = "scale",
                old_value = "1.0",
                new_value = "1.5"
            )
        )

        val logoAfter = updated.layers.first { it.type == LayerType.LOGO }
        val textAfter = updated.layers.first { it.type == LayerType.TEXT }

        assertEquals(logoBefore.width * 1.5f, logoAfter.width, 0.01f)
        assertEquals(textBefore.textContent, textAfter.textContent)
        assertEquals(textBefore.x, textAfter.x, 0.01f)

        val encoded = Json.encodeToString(DesignDocument.serializer(), updated)
        val decoded = Json.decodeFromString(DesignDocument.serializer(), encoded)
        assertEquals(updated.layers.size, decoded.layers.size)
        assertEquals(arabicHeadline, decoded.layers.first { it.type == LayerType.TEXT }.textContent)
    }

    @Test
    fun lifecycleManagerUnloadsPreviousModelInBalancedMode() = runTest {
        val manager = ModelLifecycleManager(OperatingMode.BALANCED)
        val fakeVlm = FakeEngine(ModelId.SMOL_VLM_256M)
        val fakeQwen = FakeEngine(ModelId.QWEN3_0_6B_INT4)
        manager.register(fakeVlm)
        manager.register(fakeQwen)

        manager.withEngine(ModelId.SMOL_VLM_256M) {
            assertTrue(fakeVlm.isLoaded)
        }
        assertTrue(fakeVlm.isLoaded)

        manager.withEngine(ModelId.QWEN3_0_6B_INT4) {
            assertFalse(fakeVlm.isLoaded)
            assertTrue(fakeQwen.isLoaded)
        }

        manager.releaseAll()
        assertTrue(manager.activeLoadedModels().isEmpty())
    }

    private class FakeEngine(override val modelId: ModelId) : ManagedAiEngine {
        override var isLoaded: Boolean = false
        override suspend fun load(): Result<Unit> {
            isLoaded = true
            return Result.success(Unit)
        }
        override suspend fun unload() {
            isLoaded = false
        }
    }
}
