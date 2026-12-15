package com.artix.studio.ai

import android.app.ActivityManager
import android.content.Context
import android.opengl.GLES30
import android.os.Build
import android.os.StatFs
import javax.microedition.khronos.egl.EGL10
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.egl.EGLContext

enum class OperatingMode {
    LOW_MEMORY,
    BALANCED,
    HIGH_PERFORMANCE
}

data class DeviceCapabilities(
    val totalRamMb: Long,
    val availableRamMb: Long,
    val freeStorageMb: Long,
    val primaryAbi: String,
    val isArm64: Boolean,
    val gpuRenderer: String,
    val supportsOpenGlEs3: Boolean,
    val supportsNnapi: Boolean,
    val recommendedMode: OperatingMode,
    val canRunLocalImageGeneration: Boolean,
    val imageGenerationIncompatibilityReason: String?,
    val recommendedDiffusionResolution: Int,
    val maxBackdropScale: Float
)

object DeviceCapabilityInspector {

    fun inspect(context: Context): DeviceCapabilities {
        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val memInfo = ActivityManager.MemoryInfo()
        am.getMemoryInfo(memInfo)

        val totalRamMb = memInfo.totalMem / (1024L * 1024L)
        val availableRamMb = memInfo.availMem / (1024L * 1024L)

        val statFs = StatFs(context.filesDir.absolutePath)
        val freeStorageMb = (statFs.availableBlocksLong * statFs.blockSizeLong) / (1024L * 1024L)

        val primaryAbi = Build.SUPPORTED_ABIS.firstOrNull() ?: "unknown"
        val isArm64 = Build.SUPPORTED_64_BIT_ABIS.any { it.contains("arm64-v8a") }
        val gpuRenderer = queryGpuRenderer()
        val supportsEs3 = (am.deviceConfigurationInfo.reqGlEsVersion >= 0x30000)
        val supportsNnapi = Build.VERSION.SDK_INT >= Build.VERSION_CODES.O_MR1

        return evaluateCapabilities(
            totalRamMb = totalRamMb,
            availableRamMb = availableRamMb,
            freeStorageMb = freeStorageMb,
            primaryAbi = primaryAbi,
            isArm64 = isArm64,
            gpuRenderer = gpuRenderer,
            supportsOpenGlEs3 = supportsEs3,
            supportsNnapi = supportsNnapi
        )
    }

    /**
     * Pure deterministic compatibility evaluator (also covered directly by unit tests).
     */
    fun evaluateCapabilities(
        totalRamMb: Long,
        availableRamMb: Long,
        freeStorageMb: Long,
        primaryAbi: String,
        isArm64: Boolean,
        gpuRenderer: String,
        supportsOpenGlEs3: Boolean,
        supportsNnapi: Boolean
    ): DeviceCapabilities {
        val requiredStorageMb = 2250L
        val canRunDiffusion = isArm64 && totalRamMb >= 5500L && freeStorageMb >= requiredStorageMb
        val incompatibilityReason = when {
            !isArm64 -> "Local diffusion requires ARM64 (arm64-v8a) ABI; detected $primaryAbi."
            totalRamMb < 5500L -> "Insufficient RAM (${totalRamMb} MB). Local Tiny-SD FP16 requires >= 5500 MB total RAM."
            freeStorageMb < requiredStorageMb -> "Insufficient free storage (${freeStorageMb} MB). Requires >= $requiredStorageMb MB."
            else -> null
        }

        val mode = when {
            totalRamMb < 5500L || availableRamMb < 2200L -> OperatingMode.LOW_MEMORY
            totalRamMb >= 9500L && availableRamMb >= 4000L -> OperatingMode.HIGH_PERFORMANCE
            else -> OperatingMode.BALANCED
        }

        val diffusionSize = when (mode) {
            OperatingMode.LOW_MEMORY -> 384
            OperatingMode.BALANCED -> 512
            OperatingMode.HIGH_PERFORMANCE -> 512
        }

        val backdropScale = when (mode) {
            OperatingMode.LOW_MEMORY -> 0.60f
            OperatingMode.BALANCED -> 0.85f
            OperatingMode.HIGH_PERFORMANCE -> 1.00f
        }

        return DeviceCapabilities(
            totalRamMb = totalRamMb,
            availableRamMb = availableRamMb,
            freeStorageMb = freeStorageMb,
            primaryAbi = primaryAbi,
            isArm64 = isArm64,
            gpuRenderer = gpuRenderer,
            supportsOpenGlEs3 = supportsOpenGlEs3,
            supportsNnapi = supportsNnapi,
            recommendedMode = mode,
            canRunLocalImageGeneration = canRunDiffusion,
            imageGenerationIncompatibilityReason = incompatibilityReason,
            recommendedDiffusionResolution = diffusionSize,
            maxBackdropScale = backdropScale
        )
    }

    private fun queryGpuRenderer(): String {
        return try {
            val egl = EGLContext.getEGL() as EGL10
            val display = egl.eglGetDisplay(EGL10.EGL_DEFAULT_DISPLAY)
            egl.eglInitialize(display, IntArray(2))
            val configs = arrayOfNulls<EGLConfig>(1)
            val numConfig = IntArray(1)
            val attribs = intArrayOf(
                EGL10.EGL_RENDERABLE_TYPE, 4,
                EGL10.EGL_NONE
            )
            egl.eglChooseConfig(display, attribs, configs, 1, numConfig)
            val config = configs[0] ?: return "Unknown Mobile GPU"
            val pbuffer = egl.eglCreatePbufferSurface(display, config, intArrayOf(EGL10.EGL_WIDTH, 1, EGL10.EGL_HEIGHT, 1, EGL10.EGL_NONE))
            val ctx = egl.eglCreateContext(display, config, EGL10.EGL_NO_CONTEXT, intArrayOf(0x3098, 3, EGL10.EGL_NONE))
            egl.eglMakeCurrent(display, pbuffer, pbuffer, ctx)
            val renderer = GLES30.glGetString(GLES30.GL_RENDERER) ?: "OpenGL ES 3.0 GPU"
            egl.eglMakeCurrent(display, EGL10.EGL_NO_SURFACE, EGL10.EGL_NO_SURFACE, EGL10.EGL_NO_CONTEXT)
            egl.eglDestroySurface(display, pbuffer)
            egl.eglDestroyContext(display, ctx)
            egl.eglTerminate(display)
            renderer
        } catch (_: Throwable) {
            "Software / Unknown GLES"
        }
    }
}
