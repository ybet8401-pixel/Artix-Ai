package com.artix.studio.ai

import android.content.Context
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request
import java.io.File
import java.io.RandomAccessFile
import java.security.MessageDigest
import java.util.concurrent.TimeUnit

enum class ModelInstallState {
    NOT_INSTALLED,
    DOWNLOADING,
    PAUSED,
    VERIFYING,
    INSTALLED,
    TESTING,
    READY,
    FAILED
}

data class ModelRuntimeStatus(
    val spec: ModelSpec,
    val state: ModelInstallState = ModelInstallState.NOT_INSTALLED,
    val downloadedBytes: Long = 0L,
    val currentFile: String = "",
    val errorMessage: String? = null,
    val lastTestOutput: String? = null
) {
    val progress: Float
        get() = if (spec.totalBytes <= 0L) 0f else (downloadedBytes.toFloat() / spec.totalBytes).coerceIn(0f, 1f)
}

/**
 * Resumable HTTP Range downloader with SHA-256 verification and atomic install in app private filesDir.
 * Supports Download, Pause, Resume, Cancel, Verify, Install, Test, and Delete per model.
 */
class ResumableModelDownloader(private val context: Context) {

    private val client = OkHttpClient.Builder()
        .connectTimeout(30, TimeUnit.SECONDS)
        .readTimeout(60, TimeUnit.SECONDS)
        .followRedirects(true)
        .build()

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
            var allComplete = true
            for (artifact in spec.files) {
                val target = File(root, artifact.relativePath)
                val part = File(root, "${artifact.relativePath}.part")
                when {
                    target.exists() && target.length() == artifact.sizeBytes -> downloaded += target.length()
                    part.exists() -> {
                        downloaded += part.length()
                        allComplete = false
                    }
                    else -> allComplete = false
                }
            }
            val nextState = when {
                allComplete && File(root, ".verified_tested").exists() -> ModelInstallState.READY
                allComplete -> ModelInstallState.INSTALLED
                downloaded > 0L -> ModelInstallState.PAUSED
                else -> ModelInstallState.NOT_INSTALLED
            }
            updateStatus(spec.id) {
                it.copy(state = nextState, downloadedBytes = downloaded, errorMessage = null)
            }
        }
    }

    suspend fun downloadAndVerifyModel(modelId: ModelId): Result<Unit> = withContext(Dispatchers.IO) {
        val spec = ModelManifest.byId(modelId)
        val root = modelRootDir(modelId)
        pauseFlags[modelId] = false
        cancelFlags[modelId] = false

        try {
            updateStatus(modelId) { it.copy(state = ModelInstallState.DOWNLOADING, errorMessage = null) }

            for (artifact in spec.files) {
                if (cancelFlags[modelId] == true) throw CancellationException("Cancelled by user")
                if (pauseFlags[modelId] == true) {
                    updateStatus(modelId) { it.copy(state = ModelInstallState.PAUSED) }
                    return@withContext Result.failure(IllegalStateException("Paused"))
                }

                val targetFile = File(root, artifact.relativePath)
                targetFile.parentFile?.mkdirs()
                if (targetFile.exists() && targetFile.length() == artifact.sizeBytes) {
                    continue
                }

                val partFile = File(root, "${artifact.relativePath}.part")
                partFile.parentFile?.mkdirs()
                val existingBytes = if (partFile.exists()) partFile.length() else 0L

                val requestBuilder = Request.Builder().url(artifact.downloadUrl)
                if (existingBytes in 1 until artifact.sizeBytes) {
                    requestBuilder.addHeader("Range", "bytes=$existingBytes-")
                }

                client.newCall(requestBuilder.build()).execute().use { response ->
                    if (!response.isSuccessful && response.code != 206) {
                        error("HTTP ${response.code} for ${artifact.relativePath}")
                    }
                    val body = response.body ?: error("Empty response body for ${artifact.relativePath}")
                    val appendMode = response.code == 206 && existingBytes > 0L
                    var writtenForFile = if (appendMode) existingBytes else 0L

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
                                    updateStatus(modelId) { it.copy(state = ModelInstallState.PAUSED) }
                                    return@withContext Result.failure(IllegalStateException("Paused"))
                                }
                                val read = input.read(buffer)
                                if (read == -1) break
                                raf.write(buffer, 0, read)
                                writtenForFile += read
                                val totalNow = computeCurrentDiskBytes(spec, root)
                                updateStatus(modelId) {
                                    it.copy(
                                        state = ModelInstallState.DOWNLOADING,
                                        downloadedBytes = totalNow,
                                        currentFile = artifact.relativePath
                                    )
                                }
                            }
                        }
                    }
                }

                if (!partFile.renameTo(targetFile)) {
                    partFile.copyTo(targetFile, overwrite = true)
                    partFile.delete()
                }
            }

            verifyModelFiles(modelId).getOrThrow()
            updateStatus(modelId) { it.copy(state = ModelInstallState.INSTALLED, currentFile = "") }
            Result.success(Unit)
        } catch (ce: CancellationException) {
            if (cancelFlags[modelId] == true) {
                deleteModel(modelId)
            }
            Result.failure(ce)
        } catch (t: Throwable) {
            updateStatus(modelId) {
                it.copy(state = ModelInstallState.FAILED, errorMessage = t.message ?: "Download failed")
            }
            Result.failure(t)
        }
    }

    suspend fun verifyModelFiles(modelId: ModelId): Result<Unit> = withContext(Dispatchers.IO) {
        val spec = ModelManifest.byId(modelId)
        val root = modelRootDir(modelId)
        updateStatus(modelId) { it.copy(state = ModelInstallState.VERIFYING, errorMessage = null) }
        try {
            for (artifact in spec.files) {
                val file = File(root, artifact.relativePath)
                if (!file.exists()) error("Missing file: ${artifact.relativePath}")
                if (file.length() != artifact.sizeBytes) {
                    error("Size mismatch for ${artifact.relativePath}: got ${file.length()}, expected ${artifact.sizeBytes}")
                }
                val digest = sha256(file)
                if (!digest.equals(artifact.sha256, ignoreCase = true)) {
                    file.delete()
                    error("SHA-256 verification failed for ${artifact.relativePath}")
                }
            }
            updateStatus(modelId) {
                it.copy(state = ModelInstallState.INSTALLED, downloadedBytes = spec.totalBytes)
            }
            Result.success(Unit)
        } catch (t: Throwable) {
            updateStatus(modelId) {
                it.copy(state = ModelInstallState.FAILED, errorMessage = t.message)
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

    fun markTesting(modelId: ModelId) {
        updateStatus(modelId) { it.copy(state = ModelInstallState.TESTING, errorMessage = null) }
    }

    fun markTestPassed(modelId: ModelId, output: String) {
        File(modelRootDir(modelId), ".verified_tested").writeText(output)
        updateStatus(modelId) {
            it.copy(state = ModelInstallState.READY, lastTestOutput = output, errorMessage = null)
        }
    }

    fun markTestFailed(modelId: ModelId, error: String) {
        File(modelRootDir(modelId), ".verified_tested").delete()
        updateStatus(modelId) {
            it.copy(state = ModelInstallState.FAILED, errorMessage = error)
        }
    }

    fun deleteModel(modelId: ModelId) {
        modelRootDir(modelId).deleteRecursively()
        updateStatus(modelId) {
            ModelRuntimeStatus(spec = it.spec, state = ModelInstallState.NOT_INSTALLED, downloadedBytes = 0L)
        }
    }

    private fun computeCurrentDiskBytes(spec: ModelSpec, root: File): Long {
        var total = 0L
        for (a in spec.files) {
            val f = File(root, a.relativePath)
            val p = File(root, "${a.relativePath}.part")
            if (f.exists()) total += f.length()
            else if (p.exists()) total += p.length()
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
}
