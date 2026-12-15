package com.artix.studio.ai

import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock

interface ManagedAiEngine {
    val modelId: ModelId
    val isLoaded: Boolean
    suspend fun load(): Result<Unit>
    suspend fun unload()
}

/**
 * Coordinates sequential model residency in RAM based on the active OperatingMode.
 * In LOW_MEMORY and BALANCED modes, ensures only one heavy model resides in memory at a time
 * and explicitly closes previous sessions before loading the next model.
 */
class ModelLifecycleManager(
    private var operatingMode: OperatingMode
) {
    private val mutex = Mutex()
    private val registeredEngines = mutableMapOf<ModelId, ManagedAiEngine>()

    fun register(engine: ManagedAiEngine) {
        registeredEngines[engine.modelId] = engine
    }

    fun updateOperatingMode(mode: OperatingMode) {
        operatingMode = mode
    }

    fun activeLoadedModels(): List<ModelId> =
        registeredEngines.values.filter { it.isLoaded }.map { it.modelId }

    suspend fun <T> withEngine(modelId: ModelId, block: suspend (ManagedAiEngine) -> T): T = mutex.withLock {
        val target = registeredEngines[modelId]
            ?: error("Engine $modelId is not registered")

        if (operatingMode != OperatingMode.HIGH_PERFORMANCE) {
            registeredEngines.values
                .filter { it.modelId != modelId && it.isLoaded }
                .forEach { it.unload() }
            System.gc()
        }

        if (!target.isLoaded) {
            target.load().getOrThrow()
        }

        try {
            block(target)
        } finally {
            if (operatingMode == OperatingMode.LOW_MEMORY) {
                target.unload()
                System.gc()
            }
        }
    }

    suspend fun releaseAll() = mutex.withLock {
        registeredEngines.values.filter { it.isLoaded }.forEach { it.unload() }
        System.gc()
    }
}
