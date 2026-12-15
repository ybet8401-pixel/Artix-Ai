package com.artix.studio

import android.app.Application
import com.artix.studio.ai.DeviceCapabilities
import com.artix.studio.ai.DeviceCapabilityInspector
import com.artix.studio.ai.ModelLifecycleManager
import com.artix.studio.ai.QwenPlannerEngine
import com.artix.studio.ai.ResumableModelDownloader
import com.artix.studio.ai.SmolVlmVisionEngine
import com.artix.studio.ai.TinySdImageEngine
import com.artix.studio.data.SettingsDataStore
import com.artix.studio.data.db.ArtixDatabase
import com.artix.studio.data.db.ProjectRepository

class ArtixApplication : Application() {
    lateinit var downloader: ResumableModelDownloader
        private set
    lateinit var settingsDataStore: SettingsDataStore
        private set
    lateinit var projectRepository: ProjectRepository
        private set
    lateinit var deviceCapabilities: DeviceCapabilities
        private set
    lateinit var lifecycleManager: ModelLifecycleManager
        private set
    lateinit var smolVlmEngine: SmolVlmVisionEngine
        private set
    lateinit var qwenEngine: QwenPlannerEngine
        private set
    lateinit var tinySdEngine: TinySdImageEngine
        private set

    override fun onCreate() {
        super.onCreate()
        downloader = ResumableModelDownloader(this).apply { refreshDiskState() }
        settingsDataStore = SettingsDataStore(this)
        projectRepository = ProjectRepository(ArtixDatabase.getInstance(this).projectDao())
        deviceCapabilities = DeviceCapabilityInspector.inspect(this)

        lifecycleManager = ModelLifecycleManager(deviceCapabilities.recommendedMode)

        smolVlmEngine = SmolVlmVisionEngine(
            modelDir = downloader.modelRootDir(com.artix.studio.ai.ModelId.SMOL_VLM_256M)
        )
        qwenEngine = QwenPlannerEngine(
            modelFile = java.io.File(
                downloader.modelRootDir(com.artix.studio.ai.ModelId.QWEN3_0_6B_INT4),
                com.artix.studio.ai.ModelManifest.qwen3.files.first().relativePath
            ),
            cacheDir = cacheDir
        )
        tinySdEngine = TinySdImageEngine(
            modelDir = downloader.modelRootDir(com.artix.studio.ai.ModelId.TINY_SD_FP16)
        )

        lifecycleManager.register(smolVlmEngine)
        lifecycleManager.register(qwenEngine)
        lifecycleManager.register(tinySdEngine)
    }
}
