package com.artix.studio.ui

import android.app.Application
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.artix.studio.ArtixApplication
import com.artix.studio.ai.DeviceCapabilities
import com.artix.studio.ai.ModelId
import com.artix.studio.ai.ModelInstallState
import com.artix.studio.ai.ModelRuntimeStatus
import com.artix.studio.ai.OperatingMode
import com.artix.studio.data.UserSettings
import com.artix.studio.data.schema.ActionCommand
import com.artix.studio.data.schema.DesignDocument
import com.artix.studio.data.schema.DesignLayer
import com.artix.studio.data.schema.DesignPreset
import com.artix.studio.data.schema.LayerType
import com.artix.studio.data.schema.ReferenceDesignAnalysis
import com.artix.studio.engine.DocumentEngine
import com.artix.studio.render.DesignExporter
import com.artix.studio.render.ExportFormat
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream

data class GenerationProgressState(
    val isRunning: Boolean = false,
    val progress: Float = 0f,
    val stageLabel: String = "",
    val error: String? = null
)

data class DownloadFlowState(
    val isRunning: Boolean = false,
    val activeModelName: String = "",
    val phaseLabel: String = "",
    val downloadedBytes: Long = 0L,
    val totalBytes: Long = 0L,
    val progress: Float = 0f,
    val errorMessage: String? = null
)

class ArtixViewModel(application: Application) : AndroidViewModel(application) {
    private val app = application as ArtixApplication

    val capabilities: DeviceCapabilities = app.deviceCapabilities
    val modelStatuses: StateFlow<Map<ModelId, ModelRuntimeStatus>> = app.downloader.statuses
    val userSettings: StateFlow<UserSettings> = app.settingsDataStore.settingsFlow
        .stateIn(viewModelScope, SharingStarted.Eagerly, UserSettings())

    private val _downloadFlow = MutableStateFlow(DownloadFlowState())
    val downloadFlow: StateFlow<DownloadFlowState> = _downloadFlow.asStateFlow()

    private val _referencePaths = MutableStateFlow<List<String>>(emptyList())
    val referencePaths: StateFlow<List<String>> = _referencePaths.asStateFlow()

    private val _referenceAnalysis = MutableStateFlow<ReferenceDesignAnalysis?>(null)
    val referenceAnalysis: StateFlow<ReferenceDesignAnalysis?> = _referenceAnalysis.asStateFlow()

    private val _currentDocument = MutableStateFlow<DesignDocument?>(null)
    val currentDocument: StateFlow<DesignDocument?> = _currentDocument.asStateFlow()

    private val _selectedLayerId = MutableStateFlow<String?>(null)
    val selectedLayerId: StateFlow<String?> = _selectedLayerId.asStateFlow()

    private val _generationState = MutableStateFlow(GenerationProgressState())
    val generationState: StateFlow<GenerationProgressState> = _generationState.asStateFlow()

    private val _lastActionJson = MutableStateFlow<ActionCommand?>(null)
    val lastActionJson: StateFlow<ActionCommand?> = _lastActionJson.asStateFlow()

    private val _saveBanner = MutableStateFlow<String?>(null)
    val saveBanner: StateFlow<String?> = _saveBanner.asStateFlow()

    private var downloadJob: Job? = null
    private var generationJob: Job? = null

    init {
        // Restore last saved project on restart if present
        viewModelScope.launch {
            val existing = app.projectRepository.allProjects.first()
            val latest = existing.firstOrNull()
            if (latest != null && _currentDocument.value == null) {
                app.projectRepository.loadDocument(latest.id)?.let { doc ->
                    _currentDocument.value = doc
                    _selectedLayerId.value = doc.layers.lastOrNull()?.id
                }
            }
        }
    }

    fun allRequiredModelsReady(statuses: Map<ModelId, ModelRuntimeStatus> = modelStatuses.value): Boolean {
        val vlmReady = statuses[ModelId.SMOL_VLM_256M]?.state == ModelInstallState.READY
        val qwenReady = statuses[ModelId.QWEN3_0_6B_INT4]?.state == ModelInstallState.READY
        val diffusionReady = if (capabilities.canRunLocalImageGeneration) {
            statuses[ModelId.TINY_SD_FP16]?.state == ModelInstallState.READY
        } else {
            true
        }
        return vlmReady && qwenReady && diffusionReady
    }

    fun startSingleButtonDownloadFlow() {
        if (_downloadFlow.value.isRunning) return
        downloadJob?.cancel()
        downloadJob = viewModelScope.launch {
            val targets = buildList {
                add(ModelId.SMOL_VLM_256M)
                add(ModelId.QWEN3_0_6B_INT4)
                if (capabilities.canRunLocalImageGeneration) add(ModelId.TINY_SD_FP16)
            }
            val totalRequiredBytes = targets.sumOf { com.artix.studio.ai.ModelManifest.byId(it).totalBytes }

            val monitorJob = launch {
                modelStatuses.collect { map ->
                    val currentDownloaded = targets.sumOf { id -> map[id]?.downloadedBytes ?: 0L }
                    val active = targets
                        .mapNotNull { map[it] }
                        .firstOrNull {
                            it.state == ModelInstallState.DOWNLOADING ||
                                it.state == ModelInstallState.VERIFYING ||
                                it.state == ModelInstallState.TESTING
                        }
                    if (active != null) {
                        val phase = when (active.state) {
                            ModelInstallState.DOWNLOADING -> "Downloading"
                            ModelInstallState.VERIFYING -> "Verifying SHA-256"
                            ModelInstallState.TESTING -> "Running inference test"
                            else -> "Preparing"
                        }
                        _downloadFlow.value = DownloadFlowState(
                            isRunning = true,
                            activeModelName = active.spec.displayName,
                            phaseLabel = phase,
                            downloadedBytes = currentDownloaded,
                            totalBytes = totalRequiredBytes,
                            progress = if (totalRequiredBytes > 0L) {
                                (currentDownloaded.toFloat() / totalRequiredBytes).coerceIn(0f, 1f)
                            } else 0f,
                            errorMessage = null
                        )
                    }
                }
            }

            try {
                for (id in targets) {
                    val st = modelStatuses.value[id]?.state
                    if (st == ModelInstallState.READY) continue

                    if (st != ModelInstallState.INSTALLED) {
                        val dlRes = app.downloader.downloadAndVerifyModel(id)
                        if (dlRes.isFailure) {
                            throw IllegalStateException(
                                dlRes.exceptionOrNull()?.message ?: "Download failed for ${id.name}"
                            )
                        }
                    }

                    app.downloader.markTesting(id)
                    val testRes = runCatching {
                        app.lifecycleManager.withEngine(id) {
                            when (id) {
                                ModelId.SMOL_VLM_256M -> app.smolVlmEngine.runSelfTest().getOrThrow()
                                ModelId.QWEN3_0_6B_INT4 -> app.qwenEngine.runSelfTest().getOrThrow()
                                ModelId.TINY_SD_FP16 -> app.tinySdEngine.runSelfTest().getOrThrow()
                            }
                        }
                    }

                    testRes.onSuccess { msg ->
                        app.downloader.markTestPassed(id, msg)
                    }.onFailure { err ->
                        val msg = err.message ?: "Inference self-test failed for ${id.name}"
                        app.downloader.markTestFailed(id, msg)
                        throw IllegalStateException(msg)
                    }
                }

                if (allRequiredModelsReady(modelStatuses.value)) {
                    app.settingsDataStore.setOnboardingCompleted(true)
                    _downloadFlow.value = DownloadFlowState(
                        isRunning = false,
                        activeModelName = "All AI Models Ready",
                        phaseLabel = "Verified & Tested",
                        downloadedBytes = totalRequiredBytes,
                        totalBytes = totalRequiredBytes,
                        progress = 1f,
                        errorMessage = null
                    )
                }
            } catch (err: Throwable) {
                _downloadFlow.value = _downloadFlow.value.copy(
                    isRunning = false,
                    phaseLabel = "Failed",
                    errorMessage = err.message ?: "Model setup failed"
                )
            } finally {
                monitorJob.cancel()
            }
        }
    }

    fun addReferenceUris(uris: List<Uri>) {
        if (uris.isEmpty()) return
        viewModelScope.launch(Dispatchers.IO) {
            val savedPaths = uris.mapNotNull { uri ->
                runCatching {
                    val bmp = app.contentResolver.openInputStream(uri)?.use { stream ->
                        BitmapFactory.decodeStream(stream)
                    } ?: return@mapNotNull null
                    val out = File(app.filesDir, "projects/ref_${System.currentTimeMillis()}_${uri.hashCode()}.png").apply {
                        parentFile?.mkdirs()
                        FileOutputStream(this).use { bmp.compress(Bitmap.CompressFormat.PNG, 95, it) }
                    }
                    bmp.recycle()
                    out.absolutePath
                }.getOrNull()
            }
            _referencePaths.value = (_referencePaths.value + savedPaths).distinct().take(4)
        }
    }

    fun removeReferencePath(path: String) {
        _referencePaths.value = _referencePaths.value.filterNot { it == path }
    }

    fun createDesign(description: String) {
        val cleanPrompt = description.trim()
        if (cleanPrompt.isEmpty()) {
            _generationState.value = GenerationProgressState(
                isRunning = false,
                error = "Please describe the design you want to create."
            )
            return
        }

        generationJob?.cancel()
        generationJob = viewModelScope.launch {
            _saveBanner.value = null
            _generationState.value = GenerationProgressState(true, 0.08f, "Preparing pipeline")
            try {
                // Step 1: Analyze reference images if provided
                val refPaths = _referencePaths.value
                var analysis: ReferenceDesignAnalysis? = null
                if (refPaths.isNotEmpty()) {
                    _generationState.value = GenerationProgressState(true, 0.18f, "Analyzing reference design")
                    val bitmaps = withContext(Dispatchers.IO) {
                        refPaths.mapNotNull { BitmapFactory.decodeFile(it) }
                    }
                    try {
                        if (bitmaps.isNotEmpty()) {
                            analysis = app.lifecycleManager.withEngine(ModelId.SMOL_VLM_256M) {
                                app.smolVlmEngine.analyzeReferenceImages(bitmaps).getOrThrow()
                            }
                            _referenceAnalysis.value = analysis
                        }
                    } finally {
                        bitmaps.forEach { it.recycle() }
                    }
                } else {
                    _referenceAnalysis.value = null
                }

                // Step 2: Plan structured visual prompt via Qwen3-0.6B INT4
                _generationState.value = GenerationProgressState(true, 0.35f, "Planning design structure")
                val preset = DesignPreset.INSTAGRAM_POST
                val refinedVisualPrompt = app.lifecycleManager.withEngine(ModelId.QWEN3_0_6B_INT4) {
                    app.qwenEngine.synthesizeVisualPrompt(cleanPrompt, preset, analysis?.styleProfile).getOrThrow()
                }

                // Step 3: Real local image generation via Tiny-SD FP16 (only when device is compatible)
                var bgImagePath: String? = null
                if (capabilities.canRunLocalImageGeneration &&
                    modelStatuses.value[ModelId.TINY_SD_FP16]?.state == ModelInstallState.READY
                ) {
                    val primaryRefBmp = withContext(Dispatchers.IO) {
                        refPaths.firstOrNull()?.let { BitmapFactory.decodeFile(it) }
                    }
                    val generatedBmp = try {
                        app.lifecycleManager.withEngine(ModelId.TINY_SD_FP16) {
                            app.tinySdEngine.generateImage(
                                prompt = refinedVisualPrompt,
                                width = capabilities.recommendedDiffusionResolution,
                                height = capabilities.recommendedDiffusionResolution,
                                steps = if (capabilities.recommendedMode == OperatingMode.LOW_MEMORY) 8 else 12,
                                initImage = primaryRefBmp,
                                strength = 0.65f
                            ) { p, label ->
                                val mapped = 0.40f + p * 0.52f
                                _generationState.value = GenerationProgressState(true, mapped, label)
                            }.getOrThrow()
                        }
                    } finally {
                        primaryRefBmp?.recycle()
                    }

                    val outFile = withContext(Dispatchers.IO) {
                        File(app.filesDir, "projects/bg_${System.currentTimeMillis()}.png").apply {
                            parentFile?.mkdirs()
                            FileOutputStream(this).use { generatedBmp.compress(Bitmap.CompressFormat.PNG, 95, it) }
                        }
                    }
                    generatedBmp.recycle()
                    bgImagePath = outFile.absolutePath
                }

                // Step 4: Composite multi-layer DesignDocument
                _generationState.value = GenerationProgressState(true, 0.95f, "Compositing layers")
                val languageCode = if (DocumentEngine.containsArabic(cleanPrompt)) "ar" else "en"
                val doc = DocumentEngine.createNewDesign(
                    title = cleanPrompt.take(40),
                    prompt = cleanPrompt,
                    headlineText = cleanPrompt.take(64),
                    preset = preset,
                    languageCode = languageCode,
                    referenceAnalysis = analysis,
                    generatedBackgroundPath = bgImagePath
                )

                _currentDocument.value = doc
                _selectedLayerId.value = doc.layers.firstOrNull { it.type == LayerType.TEXT }?.id
                _lastActionJson.value = null
                persistDocument(doc)
                _generationState.value = GenerationProgressState(false, 1f, "Completed")
            } catch (err: Throwable) {
                _generationState.value = GenerationProgressState(
                    isRunning = false,
                    progress = 0f,
                    stageLabel = "",
                    error = err.message ?: "Generation cancelled or failed"
                )
            }
        }
    }

    fun cancelGeneration() {
        generationJob?.cancel()
        _generationState.value = GenerationProgressState(false, 0f, "")
    }

    fun clearActiveResultForNewDesign() {
        _currentDocument.value = null
        _lastActionJson.value = null
        _saveBanner.value = null
    }

    fun selectLayer(layerId: String) {
        _selectedLayerId.value = layerId
    }

    fun updateSelectedLayer(transform: (DesignLayer) -> DesignLayer) {
        val doc = _currentDocument.value ?: return
        val targetId = _selectedLayerId.value ?: return
        val updated = DocumentEngine.updateLayer(doc, targetId, transform)
        _currentDocument.value = updated
        viewModelScope.launch { persistDocument(updated) }
    }

    fun deleteSelectedLayer() {
        val doc = _currentDocument.value ?: return
        val targetId = _selectedLayerId.value ?: return
        val updated = DocumentEngine.deleteLayer(doc, targetId)
        _currentDocument.value = updated
        _selectedLayerId.value = updated.layers.lastOrNull()?.id
        viewModelScope.launch { persistDocument(updated) }
    }

    fun sendSmartEditCommand(commandText: String) {
        val doc = _currentDocument.value ?: return
        if (commandText.isBlank()) return
        viewModelScope.launch {
            _generationState.value = GenerationProgressState(true, 0.35f, "Applying edit")
            runCatching {
                val action = app.lifecycleManager.withEngine(ModelId.QWEN3_0_6B_INT4) {
                    app.qwenEngine.planEditAction(commandText, doc, _selectedLayerId.value).getOrThrow()
                }
                _lastActionJson.value = action
                val nextDoc = DocumentEngine.applyActionCommand(doc, action)
                _currentDocument.value = nextDoc
                persistDocument(nextDoc)
            }.onSuccess {
                _generationState.value = GenerationProgressState(false, 1f, "")
            }.onFailure { err ->
                _generationState.value = GenerationProgressState(false, 0f, "", err.message)
            }
        }
    }

    fun saveResult(format: ExportFormat, excludeBackground: Boolean = false) {
        val doc = _currentDocument.value ?: return
        viewModelScope.launch(Dispatchers.IO) {
            val res = DesignExporter.saveToDeviceGallery(app, doc, format, excludeBackground)
            _saveBanner.value = res.fold(
                onSuccess = { it },
                onFailure = { "Save failed: ${it.message}" }
            )
        }
    }

    private suspend fun persistDocument(doc: DesignDocument) {
        withContext(Dispatchers.IO) {
            val thumbFile = File(app.filesDir, "projects/thumb_${doc.id}.png")
            DesignExporter.exportToFile(doc, thumbFile, ExportFormat.PNG, 320, 320, false, 85)
            app.projectRepository.saveDocument(doc, thumbFile.absolutePath)
        }
    }
}
