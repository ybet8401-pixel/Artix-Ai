package com.artix.studio

import com.artix.studio.ai.DeviceCapabilityInspector
import com.artix.studio.ai.ManagedAiEngine
import com.artix.studio.ai.ModelId
import com.artix.studio.ai.ModelLifecycleManager
import com.artix.studio.ai.ModelManifest
import com.artix.studio.ai.OperatingMode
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
    fun modelManifestContainsExactlyThreeVerifiedModels() {
        assertEquals(3, ModelManifest.allModels.size)
        ModelManifest.allModels.forEach { spec ->
            assertTrue(spec.files.isNotEmpty())
            assertTrue(spec.totalBytes > 0L)
            spec.files.forEach { file ->
                assertTrue(file.downloadUrl.startsWith("https://huggingface.co/"))
                assertEquals(64, file.sha256.length)
                assertTrue(file.sizeBytes > 0L)
            }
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
