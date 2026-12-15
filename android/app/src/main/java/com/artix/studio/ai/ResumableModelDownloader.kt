package com.artix.studio.ai

import android.content.Context
import android.os.StatFs
import android.util.Log
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request
import java.io.File
import java.io.RandomAccessFile
import java.security.MessageDigest
import java.util.concurrent.TimeUnit

enum class ModelInstallState {
    NOT_DOWNLOADED,
    DOWNLOADING,
    VERIFYING,
    INSTALLING,
    INITIALIZING,
    RUNNING_INFERENCE_TEST,
    READY,
    FAILED
}

data class ModelRuntimeStatus(
    val spec: ModelSpec,
    val state: ModelInstallState = ModelInstallState.NOT_DOWNLOADED,
    val downloadedBytes: Long = 0L,
    val completedFiles: Int = 0,
    val currentFile: String = "",
    val errorMessage: String? = null,
    val lastTestOutput: String? = null
) {
    val progress: Float
        get() = if (spec.totalBytes <= 0L) 0f else (downloadedBytes.toFloat() / spec.totalBytes).coerceIn(0f, 1f)
}

/**
 * Resumable HTTP Range downloader with SHA-256 verification, pre-download storage checks,
 * per-model concurrency lock, atomic `.part` promotion, and strict 8-state lifecycle tracking.
 */
class ResumableModelDownloader(private val context: Context) {

    private val client = OkHttpClient.Builder()
        .connectTimeout(30, TimeUnit.SECONDS)
        .readTimeout(90, TimeUnit.SECONDS)
        .followRedirects(true)
        .followSslRedirects(true)
        .build()

    private val modelMutexes: Map<ModelId, Mutex> = ModelId.entries.associateWith { Mutex() }
    private val pauseFlags = mutableMapOf<ModelId, Boolean>()
    private val cancelFlags = mutableMapOf<ModelId, Boolean>()

    private val _statuses = MutableStateFlow(
        ModelManifest.allModels.associate { it.id to ModelRuntimeStatus(it) }
    )
    val statuses: StateFlow<Map<ModelId, ModelRuntimeStatus>> = _statuses.asStateFlow()

    fun modelRootDir(modelId: ModelId): File =
        File(context.filesDir, "models/${modelId.name.lowercase()}").apply { mkdirs() }

    fun refreshDiskState() {
        ModelManifest.allModels.forEach { spec ->
            val root = modelRootDir(spec.id)
            var downloaded = 0L
            var completedCount = 0
            var allComplete = true
            for (artifact in spec.files) {
                val target = File(root, artifact.relativePath)
                val part = File(root, "${artifact.relativePath}.part")
                when {
                    target.exists() && target.length() == artifact.sizeBytes -> {
                        downloaded += target.length()
                        completedCount++
                    }
                    part.exists() -> {
                        downloaded += part.length().coerceAtMost(artifact.sizeBytes)
                        allComplete = false
                    }
                    else -> allComplete = false
                }
            }
            val expectedFingerprint = ModelManifest.manifestFingerprint(spec)
            val markerFile = File(root, ".verified_tested")
            val markerMatches = markerFile.exists() && runCatching {
                markerFile.readText().startsWith(expectedFingerprint)
            }.getOrDefault(false)

            val nextState = when {
                allComplete && markerMatches -> ModelInstallState.READY
                allComplete -> ModelInstallState.INSTALLING
                else -> ModelInstallState.NOT_DOWNLOADED
            }
            updateStatus(spec.id) {
                it.copy(
                    state = nextState,
                    downloadedBytes = downloaded,
                    completedFiles = completedCount,
                    errorMessage = null
                )
            }
            Log.i(
                TAG,
                "Disk check [${spec.displayName}]: state=$nextState, files=$completedCount/${spec.files.size}, " +
                    "bytes=$downloaded/${spec.totalBytes}"
            )
        }
    }

    fun checkStorageForTargets(targets: List<ModelId>): Result<Long> {
        val safetyMarginBytes = 256L * 1024L * 1024L
        var remainingBytesNeeded = 0L
        for (id in targets) {
            val spec = ModelManifest.byId(id)
            val root = modelRootDir(id)
            for (artifact in spec.files) {
                val target = File(root, artifact.relativePath)
                if (target.exists() && target.length() == artifact.sizeBytes) continue
                val part = File(root, "${artifact.relativePath}.part")
                val already = if (part.exists()) part.length().coerceAtMost(artifact.sizeBytes) else 0L
                remainingBytesNeeded += (artifact.sizeBytes - already).coerceAtLeast(0L)
            }
        }
        val statFs = StatFs(context.filesDir.absolutePath)
        val availableBytes = statFs.availableBlocksLong * statFs.blockSizeLong
        val requiredWithMargin = remainingBytesNeeded + safetyMarginBytes
        if (availableBytes < requiredWithMargin) {
            val availMb = availableBytes / (1024L * 1024L)
            val reqMb = requiredWithMargin / (1024L * 1024L)
            return Result.failure(
                IllegalStateException(
                    "Insufficient storage space: ${availMb} MB available, requires at least ${reqMb} MB " +
                        "(including 256 MB safety headroom)."
                )
            )
        }
        return Result.success(remainingBytesNeeded)
    }

    /**
     * Downloads, verifies SHA-256 + byte sizes, and atomically installs all files for a single model.
     * Uses per-model mutex to prevent duplicate concurrent downloads or simultaneous writes.
     * Never deletes intact valid files when another file or network fails.
     */
    suspend fun downloadVerifyAndInstallModel(modelId: ModelId): Result<Unit> = withContext(Dispatchers.IO) {
        val lock = modelMutexes.getValue(modelId)
        if (lock.isLocked) {
            return@withContext Result.failure(IllegalStateException("Download already in progress for ${modelId.name}"))
        }
        lock.withLock {
            val spec = ModelManifest.byId(modelId)
            val root = modelRootDir(modelId)
            pauseFlags[modelId] = false
            cancelFlags[modelId] = false

            try {
                checkStorageForTargets(listOf(modelId)).getOrThrow()

                updateStatus(modelId) {
                    it.copy(
                        state = ModelInstallState.DOWNLOADING,
                        errorMessage = null,
                        completedFiles = countCompletedFiles(spec, root),
                        downloadedBytes = computeCurrentDiskBytes(spec, root)
                    )
                }

                for ((index, artifact) in spec.files.withIndex()) {
                    if (cancelFlags[modelId] == true) throw CancellationException("Cancelled by user")
                    if (pauseFlags[modelId] == true) {
                        updateStatus(modelId) { it.copy(state = ModelInstallState.NOT_DOWNLOADED) }
                        return@withLock Result.failure(IllegalStateException("Download paused by user"))
                    }

                    val targetFile = File(root, artifact.relativePath)
                    targetFile.parentFile?.mkdirs()
                    if (targetFile.exists() && targetFile.length() == artifact.sizeBytes) {
                        continue
                    }
                    if (targetFile.exists() && targetFile.length() != artifact.sizeBytes) {
                        Log.w(TAG, "Removing incomplete target ${artifact.relativePath} (${targetFile.length()} != ${artifact.sizeBytes})")
                        targetFile.delete()
                    }

                    val partFile = File(root, "${artifact.relativePath}.part")
                    partFile.parentFile?.mkdirs()

                    var existingBytes = if (partFile.exists()) partFile.length() else 0L
                    if (existingBytes > artifact.sizeBytes) {
                        Log.w(TAG, "Truncating oversized .part ${artifact.relativePath} ($existingBytes > ${artifact.sizeBytes})")
                        partFile.delete()
                        existingBytes = 0L
                    }

                    // Recover cleanly if .part finished downloading right before rename
                    if (existingBytes < artifact.sizeBytes) {
                        val requestBuilder = Request.Builder().url(artifact.downloadUrl)
                        if (existingBytes in 1 until artifact.sizeBytes) {
                            requestBuilder.addHeader("Range", "bytes=$existingBytes-")
                        }

                        client.newCall(requestBuilder.build()).execute().use { response ->
                            if (!response.isSuccessful && response.code != 206) {
                                error("HTTP ${response.code} downloading ${artifact.relativePath}")
                            }
                            val body = response.body ?: error("Empty HTTP body for ${artifact.relativePath}")
                            val appendMode = response.code == 206 && existingBytes > 0L
                            var lastUiEmitMs = System.currentTimeMillis()
                            var bytesSinceUiEmit = 0L

                            RandomAccessFile(partFile, "rw").use { raf ->
                                if (appendMode) {
                                    raf.seek(existingBytes)
                                } else {
                                    raf.setLength(0L)
                                }
                                val buffer = ByteArray(64 * 1024)
                                body.byteStream().use { input ->
                                    while (true) {
                                        if (cancelFlags[modelId] == true) throw CancellationException("Cancelled")
                                        if (pauseFlags[modelId] == true) {
                                            updateStatus(modelId) { it.copy(state = ModelInstallState.NOT_DOWNLOADED) }
                                            return@withLock Result.failure(IllegalStateException("Paused"))
                                        }
                                        val read = input.read(buffer)
                                        if (read == -1) break
                                        raf.write(buffer, 0, read)
                                        bytesSinceUiEmit += read
                                        val now = System.currentTimeMillis()
                                        if (bytesSinceUiEmit >= 262_144L || now - lastUiEmitMs >= 150L) {
                                            bytesSinceUiEmit = 0L
                                            lastUiEmitMs = now
                                            val totalNow = computeCurrentDiskBytes(spec, root)
                                            updateStatus(modelId) {
                                                it.copy(
                                                    state = ModelInstallState.DOWNLOADING,
                                                    downloadedBytes = totalNow,
                                                    completedFiles = index,
                                                    currentFile = artifact.relativePath
                                                )
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }

                    if (partFile.length() != artifact.sizeBytes) {
                        error(
                            "Incomplete download for ${artifact.relativePath}: " +
                                "got ${partFile.length()} bytes, expected ${artifact.sizeBytes}"
                        )
                    }

                    updateStatus(modelId) {
                        it.copy(
                            state = ModelInstallState.VERIFYING,
                            downloadedBytes = computeCurrentDiskBytes(spec, root),
                            currentFile = artifact.relativePath
                        )
                    }

                    val partSha = sha256(partFile)
                    if (!partSha.equals(artifact.sha256, ignoreCase = true)) {
                        partFile.delete()
                        error(
                            "SHA-256 mismatch for ${artifact.relativePath}: " +
                                "got $partSha, expected ${artifact.sha256}"
                        )
                    }

                    updateStatus(modelId) {
                        it.copy(state = ModelInstallState.INSTALLING, currentFile = artifact.relativePath)
                    }
                    if (!partFile.renameTo(targetFile)) {
                        partFile.copyTo(targetFile, overwrite = true)
                        partFile.delete()
                    }
                }

                verifyModelFiles(modelId).getOrThrow()
                updateStatus(modelId) {
                    it.copy(
                        state = ModelInstallState.INSTALLING,
                        downloadedBytes = spec.totalBytes,
                        completedFiles = spec.files.size,
                        currentFile = ""
                    )
                }
                Log.i(
                    TAG,
                    "Model verified & installed [${spec.displayName}]: " +
                        "${spec.files.size}/${spec.files.size} files, ${spec.totalBytes} bytes"
                )
                Result.success(Unit)
            } catch (ce: CancellationException) {
                if (cancelFlags[modelId] == true) {
                    deleteModel(modelId)
                }
                Result.failure(ce)
            } catch (t: Throwable) {
                Log.e(TAG, "Model download/verify failed [${spec.displayName}]: ${t.message}", t)
                updateStatus(modelId) {
                    it.copy(
                        state = ModelInstallState.FAILED,
                        downloadedBytes = computeCurrentDiskBytes(spec, root),
                        completedFiles = countCompletedFiles(spec, root),
                        errorMessage = t.message ?: "Download or verification failed"
                    )
                }
                Result.failure(t)
            }
        }
    }

    suspend fun verifyModelFiles(modelId: ModelId): Result<Unit> = withContext(Dispatchers.IO) {
        val spec = ModelManifest.byId(modelId)
        val root = modelRootDir(modelId)
        updateStatus(modelId) { it.copy(state = ModelInstallState.VERIFYING, errorMessage = null) }
        try {
            var verifiedCount = 0
            for (artifact in spec.files) {
                val file = File(root, artifact.relativePath)
                if (!file.exists()) error("Missing required file: ${artifact.relativePath}")
                if (file.length() != artifact.sizeBytes) {
                    file.delete()
                    error(
                        "Size mismatch for ${artifact.relativePath}: " +
                            "got ${file.length()}, expected ${artifact.sizeBytes}"
                    )
                }
                val digest = sha256(file)
                if (!digest.equals(artifact.sha256, ignoreCase = true)) {
                    file.delete()
                    error("SHA-256 verification failed for ${artifact.relativePath}")
                }
                verifiedCount++
            }
            updateStatus(modelId) {
                it.copy(
                    state = ModelInstallState.INSTALLING,
                    downloadedBytes = spec.totalBytes,
                    completedFiles = verifiedCount
                )
            }
            Result.success(Unit)
        } catch (t: Throwable) {
            updateStatus(modelId) {
                it.copy(
                    state = ModelInstallState.FAILED,
                    completedFiles = countCompletedFiles(spec, root),
                    errorMessage = t.message
                )
            }
            Result.failure(t)
        }
    }

    fun pauseDownload(modelId: ModelId) {
        pauseFlags[modelId] = true
    }

    fun cancelDownload(modelId: ModelId) {
        cancelFlags[modelId] = true
    }

    fun markInitializing(modelId: ModelId) {
        updateStatus(modelId) {
            it.copy(state = ModelInstallState.INITIALIZING, errorMessage = null, currentFile = "")
        }
    }

    fun markRunningInferenceTest(modelId: ModelId) {
        updateStatus(modelId) {
            it.copy(state = ModelInstallState.RUNNING_INFERENCE_TEST, errorMessage = null, currentFile = "")
        }
    }

    fun markTestPassed(modelId: ModelId, output: String) {
        val spec = ModelManifest.byId(modelId)
        val markerPayload = "${ModelManifest.manifestFingerprint(spec)}\n$output"
        File(modelRootDir(modelId), ".verified_tested").writeText(markerPayload)
        updateStatus(modelId) {
            it.copy(
                state = ModelInstallState.READY,
                downloadedBytes = spec.totalBytes,
                completedFiles = spec.files.size,
                lastTestOutput = output,
                errorMessage = null
            )
        }
        Log.i(TAG, "Model READY [${spec.displayName}]: $output")
    }

    fun markTestFailed(modelId: ModelId, error: String) {
        File(modelRootDir(modelId), ".verified_tested").delete()
        val spec = ModelManifest.byId(modelId)
        val root = modelRootDir(modelId)
        updateStatus(modelId) {
            it.copy(
                state = ModelInstallState.FAILED,
                downloadedBytes = computeCurrentDiskBytes(spec, root),
                completedFiles = countCompletedFiles(spec, root),
                errorMessage = error
            )
        }
        Log.e(TAG, "Model FAILED [${spec.displayName}]: $error")
    }

    fun deleteModel(modelId: ModelId) {
        modelRootDir(modelId).deleteRecursively()
        updateStatus(modelId) {
            ModelRuntimeStatus(
                spec = it.spec,
                state = ModelInstallState.NOT_DOWNLOADED,
                downloadedBytes = 0L,
                completedFiles = 0
            )
        }
    }

    private fun countCompletedFiles(spec: ModelSpec, root: File): Int =
        spec.files.count { a ->
            val f = File(root, a.relativePath)
            f.exists() && f.length() == a.sizeBytes
        }

    private fun computeCurrentDiskBytes(spec: ModelSpec, root: File): Long {
        var total = 0L
        for (a in spec.files) {
            val f = File(root, a.relativePath)
            val p = File(root, "${a.relativePath}.part")
            if (f.exists()) total += f.length().coerceAtMost(a.sizeBytes)
            else if (p.exists()) total += p.length().coerceAtMost(a.sizeBytes)
        }
        return total
    }

    private fun sha256(file: File): String {
        val md = MessageDigest.getInstance("SHA-256")
        val buf = ByteArray(1024 * 1024)
        file.inputStream().use { input ->
            while (true) {
                val read = input.read(buf)
                if (read <= 0) break
                md.update(buf, 0, read)
            }
        }
        return md.digest().joinToString("") { "%02x".format(it) }
    }

    private fun updateStatus(modelId: ModelId, transform: (ModelRuntimeStatus) -> ModelRuntimeStatus) {
        _statuses.update { map ->
            val current = map[modelId] ?: return@update map
            map + (modelId to transform(current))
        }
    }

    companion object {
        private const val TAG = "ArtixDownloader"
    }
}
