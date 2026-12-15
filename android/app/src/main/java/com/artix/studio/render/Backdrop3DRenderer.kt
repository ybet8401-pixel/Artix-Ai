package com.artix.studio.render

import android.content.Context
import android.opengl.GLES30
import android.opengl.GLSurfaceView
import android.os.SystemClock
import android.view.ViewGroup
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.viewinterop.AndroidView
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

/**
 * Continuous OpenGL ES 3.0 3D Parallax & Soft-Light Glassmorphic Backdrop.
 * Supports dynamic render resolution scaling (up to 4K when idle on high-end displays,
 * dropping seamlessly during active image generation or layer dragging to protect frame pacing).
 */
class Backdrop3DRenderer(
    initialScale: Float = 0.85f
) : GLSurfaceView.Renderer {

    @Volatile
    var renderScale: Float = initialScale.coerceIn(0.45f, 1.0f)

    @Volatile
    var parallaxX: Float = 0f

    @Volatile
    var parallaxY: Float = 0f

    private var programId: Int = 0
    private var vertexBuffer: FloatBuffer? = null
    private var startTimeMs = SystemClock.uptimeMillis()
    private var surfaceW = 1
    private var surfaceH = 1

    private val quadVertices = floatArrayOf(
        -1f, -1f,
         1f, -1f,
        -1f,  1f,
         1f,  1f
    )

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        vertexBuffer = ByteBuffer.allocateDirect(quadVertices.size * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
            .apply {
                put(quadVertices)
                position(0)
            }

        val vShader = compileShader(GLES30.GL_VERTEX_SHADER, VERTEX_SHADER)
        val fShader = compileShader(GLES30.GL_FRAGMENT_SHADER, FRAGMENT_SHADER)
        programId = GLES30.glCreateProgram().also { prog ->
            GLES30.glAttachShader(prog, vShader)
            GLES30.glAttachShader(prog, fShader)
            GLES30.glLinkProgram(prog)
        }
        startTimeMs = SystemClock.uptimeMillis()
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        surfaceW = width.coerceAtLeast(1)
        surfaceH = height.coerceAtLeast(1)
        GLES30.glViewport(0, 0, surfaceW, surfaceH)
    }

    override fun onDrawFrame(gl: GL10?) {
        GLES30.glViewport(0, 0, surfaceW, surfaceH)
        GLES30.glClearColor(0.043f, 0.055f, 0.078f, 1f)
        GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT)

        if (programId == 0) return
        GLES30.glUseProgram(programId)

        val elapsedSec = (SystemClock.uptimeMillis() - startTimeMs) / 1000f
        GLES30.glUniform1f(GLES30.glGetUniformLocation(programId, "uTime"), elapsedSec)
        GLES30.glUniform2f(GLES30.glGetUniformLocation(programId, "uResolution"), surfaceW.toFloat(), surfaceH.toFloat())
        GLES30.glUniform2f(GLES30.glGetUniformLocation(programId, "uParallax"), parallaxX, parallaxY)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(programId, "uScale"), renderScale)

        val posLoc = GLES30.glGetAttribLocation(programId, "aPos")
        GLES30.glEnableVertexAttribArray(posLoc)
        GLES30.glVertexAttribPointer(posLoc, 2, GLES30.GL_FLOAT, false, 0, vertexBuffer)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)
        GLES30.glDisableVertexAttribArray(posLoc)
    }

    private fun compileShader(type: Int, code: String): Int {
        val shader = GLES30.glCreateShader(type)
        GLES30.glShaderSource(shader, code)
        GLES30.glCompileShader(shader)
        return shader
    }

    companion object {
        private const val VERTEX_SHADER = """
            #version 300 es
            in vec2 aPos;
            out vec2 vUv;
            void main() {
                vUv = aPos * 0.5 + 0.5;
                gl_Position = vec4(aPos, 0.0, 1.0);
            }
        """

        private const val FRAGMENT_SHADER = """
            #version 300 es
            precision highp float;
            in vec2 vUv;
            out vec4 fragColor;
            uniform float uTime;
            uniform vec2 uResolution;
            uniform vec2 uParallax;
            uniform float uScale;

            float sdSphere(vec3 p, float r) {
                return length(p) - r;
            }

            void main() {
                vec2 uv = (gl_FragCoord.xy - 0.5 * uResolution) / min(uResolution.x, uResolution.y);
                uv += uParallax * 0.12;

                // Subtle 3D volumetric light planes + soft specular depth field
                float t = uTime * 0.28;
                vec3 p1 = vec3(uv - vec2(sin(t) * 0.35, cos(t * 0.8) * 0.25), -0.4);
                vec3 p2 = vec3(uv - vec2(cos(t * 0.7) * 0.42, sin(t * 0.5) * 0.32), -0.8);

                float d1 = exp(-length(p1.xy) * 2.4);
                float d2 = exp(-length(p2.xy) * 2.1);

                vec3 deepObsidian = vec3(0.043, 0.055, 0.078);
                vec3 warmGoldLight = vec3(0.886, 0.725, 0.435) * 0.24 * d1;
                vec3 coolSlateLight = vec3(0.220, 0.440, 0.680) * 0.20 * d2;

                // Soft architectural depth grid line
                float grid = smoothstep(0.985, 1.0, max(abs(sin((uv.x + t * 0.05) * 14.0)), abs(sin((uv.y - t * 0.03) * 14.0))));
                vec3 col = deepObsidian + warmGoldLight + coolSlateLight + vec3(0.05) * grid * 0.25;

                fragColor = vec4(col, 1.0);
            }
        """
    }
}

@Composable
fun Artix3DBackdrop(
    modifier: Modifier = Modifier,
    renderScale: Float = 0.85f,
    isHeavyComputeActive: Boolean = false
) {
    val context: Context = LocalContext.current
    val renderer = remember { Backdrop3DRenderer(renderScale) }
    val effectiveScale = if (isHeavyComputeActive) 0.5f else renderScale
    renderer.renderScale = effectiveScale

    val glView = remember {
        GLSurfaceView(context).apply {
            layoutParams = ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT
            )
            setEGLContextClientVersion(3)
            setRenderer(renderer)
            renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY
        }
    }

    DisposableEffect(glView) {
        onDispose { glView.onPause() }
    }

    AndroidView(
        factory = { glView },
        modifier = modifier,
        update = { view ->
            val targetW = (view.width * effectiveScale).toInt().coerceAtLeast(320)
            val targetH = (view.height * effectiveScale).toInt().coerceAtLeast(320)
            if (view.width > 0 && view.height > 0) {
                view.holder.setFixedSize(targetW, targetH)
            }
        }
    )
}
