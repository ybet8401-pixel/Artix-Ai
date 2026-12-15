package com.artix.studio.render

import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.LinearGradient
import android.graphics.Paint
import android.graphics.Path
import android.graphics.RectF
import android.graphics.Shader
import android.graphics.Typeface
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import android.text.Layout
import android.text.StaticLayout
import android.text.TextDirectionHeuristics
import android.text.TextPaint
import androidx.core.text.BidiFormatter
import com.artix.studio.data.schema.DesignDocument
import com.artix.studio.data.schema.DesignLayer
import com.artix.studio.data.schema.LayerType
import java.io.File
import java.io.FileOutputStream

enum class ExportFormat(val extension: String, val mimeType: String) {
    PNG("png", "image/png"),
    JPG("jpg", "image/jpeg")
}

/**
 * Multi-layer Design Renderer & Exporter.
 * Shapes Arabic RTL + Tashkeel text via Android StaticLayout + BidiFormatter and
 * exports PNG (with optional transparent background) and JPG directly to Gallery / app storage.
 */
object DesignExporter {

    fun renderDocumentToBitmap(
        document: DesignDocument,
        targetWidth: Int = document.canvasWidth,
        targetHeight: Int = document.canvasHeight,
        excludeBackground: Boolean = false
    ): Bitmap {
        val outW = targetWidth.coerceIn(128, 4096)
        val outH = targetHeight.coerceIn(128, 4096)
        val bitmap = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bitmap)
        if (!excludeBackground) {
            canvas.drawColor(Color.parseColor("#0F172A"))
        } else {
            canvas.drawColor(Color.TRANSPARENT)
        }

        val scaleX = outW.toFloat() / document.canvasWidth.toFloat()
        val scaleY = outH.toFloat() / document.canvasHeight.toFloat()

        canvas.save()
        canvas.scale(scaleX, scaleY)

        document.layers
            .filter { it.visible }
            .filterNot { excludeBackground && it.type == LayerType.BACKGROUND }
            .sortedBy { it.zIndex }
            .forEach { layer ->
                drawLayer(canvas, layer)
            }

        canvas.restore()
        return bitmap
    }

    fun exportToFile(
        document: DesignDocument,
        outputFile: File,
        format: ExportFormat,
        width: Int = document.canvasWidth,
        height: Int = document.canvasHeight,
        excludeBackground: Boolean = false,
        quality: Int = 96
    ): Result<File> = runCatching {
        outputFile.parentFile?.mkdirs()
        val transparent = excludeBackground && format == ExportFormat.PNG
        val bitmap = renderDocumentToBitmap(document, width, height, transparent)
        try {
            FileOutputStream(outputFile).use { fos ->
                val compressFmt = if (format == ExportFormat.PNG) {
                    Bitmap.CompressFormat.PNG
                } else {
                    Bitmap.CompressFormat.JPEG
                }
                check(bitmap.compress(compressFmt, quality.coerceIn(70, 100), fos)) {
                    "Bitmap.compress returned false"
                }
            }
            outputFile
        } finally {
            bitmap.recycle()
        }
    }

    fun saveToDeviceGallery(
        context: Context,
        document: DesignDocument,
        format: ExportFormat,
        excludeBackground: Boolean = false
    ): Result<String> = runCatching {
        val fileName = "ARTIX_${System.currentTimeMillis()}.${format.extension}"
        val transparent = excludeBackground && format == ExportFormat.PNG
        val bitmap = renderDocumentToBitmap(document, document.canvasWidth, document.canvasHeight, transparent)
        try {
            val compressFmt = if (format == ExportFormat.PNG) Bitmap.CompressFormat.PNG else Bitmap.CompressFormat.JPEG
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                val values = ContentValues().apply {
                    put(MediaStore.Images.Media.DISPLAY_NAME, fileName)
                    put(MediaStore.Images.Media.MIME_TYPE, format.mimeType)
                    put(MediaStore.Images.Media.RELATIVE_PATH, "${Environment.DIRECTORY_PICTURES}/ARTIX AI")
                    put(MediaStore.Images.Media.IS_PENDING, 1)
                }
                val resolver = context.contentResolver
                val uri = resolver.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, values)
                    ?: error("MediaStore insert failed")
                resolver.openOutputStream(uri)?.use { os ->
                    check(bitmap.compress(compressFmt, 96, os)) { "Compress failed" }
                } ?: error("Output stream unavailable")
                values.clear()
                values.put(MediaStore.Images.Media.IS_PENDING, 0)
                resolver.update(uri, values, null, null)
                "Saved to Pictures/ARTIX AI/$fileName"
            } else {
                val outFile = File(context.filesDir, "exports/$fileName").apply { parentFile?.mkdirs() }
                FileOutputStream(outFile).use { fos ->
                    check(bitmap.compress(compressFmt, 96, fos)) { "Compress failed" }
                }
                "Saved: ${outFile.absolutePath}"
            }
        } finally {
            bitmap.recycle()
        }
    }

    private fun drawLayer(canvas: Canvas, layer: DesignLayer) {
        val alpha = (layer.opacity.coerceIn(0f, 1f) * 255).toInt()
        canvas.save()
        val cx = layer.x + layer.width / 2f
        val cy = layer.y + layer.height / 2f
        if (layer.rotation != 0f) {
            canvas.rotate(layer.rotation, cx, cy)
        }

        val rect = RectF(layer.x, layer.y, layer.x + layer.width, layer.y + layer.height)
        when (layer.type) {
            LayerType.BACKGROUND, LayerType.SHAPE, LayerType.DECORATIVE_ELEMENT, LayerType.SHADOW -> {
                val bmp = layer.assetPath?.let { path ->
                    if (File(path).exists()) BitmapFactory.decodeFile(path) else null
                }
                if (bmp != null) {
                    val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG).apply { this.alpha = alpha }
                    canvas.drawBitmap(bmp, null, rect, paint)
                    bmp.recycle()
                } else {
                    val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                        color = safeParseColor(layer.fillColorHex, "#1E293B")
                        this.alpha = alpha
                    }
                    canvas.drawRoundRect(rect, layer.cornerRadius, layer.cornerRadius, paint)
                }
            }
            LayerType.GRADIENT -> {
                val startC = safeParseColor(layer.fillColorHex, "#00000000")
                val endC = safeParseColor(layer.gradientEndHex, "#0B0E14")
                val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                    this.alpha = alpha
                    shader = LinearGradient(
                        rect.left, rect.top, rect.left, rect.bottom,
                        startC, endC, Shader.TileMode.CLAMP
                    )
                }
                canvas.drawRect(rect, paint)
            }
            LayerType.IMAGE, LayerType.MASK -> {
                val bmp = layer.assetPath?.let { path ->
                    if (File(path).exists()) BitmapFactory.decodeFile(path) else null
                }
                val path = Path().apply {
                    addRoundRect(rect, layer.cornerRadius, layer.cornerRadius, Path.Direction.CW)
                }
                canvas.save()
                canvas.clipPath(path)
                if (bmp != null) {
                    val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG).apply { this.alpha = alpha }
                    canvas.drawBitmap(bmp, null, rect, paint)
                    bmp.recycle()
                } else {
                    val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                        color = safeParseColor(layer.fillColorHex, "#334155")
                        this.alpha = alpha
                    }
                    canvas.drawRect(rect, paint)
                }
                canvas.restore()
            }
            LayerType.LOGO -> {
                val bmp = layer.assetPath?.let { path ->
                    if (File(path).exists()) BitmapFactory.decodeFile(path) else null
                }
                if (bmp != null) {
                    val paint = Paint(Paint.ANTI_ALIAS_FLAG or Paint.FILTER_BITMAP_FLAG).apply { this.alpha = alpha }
                    canvas.drawBitmap(bmp, null, rect, paint)
                    bmp.recycle()
                } else {
                    val bgPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
                        color = safeParseColor(layer.fillColorHex, "#E2B96F")
                        this.alpha = alpha
                    }
                    canvas.drawRoundRect(rect, layer.cornerRadius, layer.cornerRadius, bgPaint)
                    val label = layer.textContent ?: "ARTIX"
                    val txtPaint = TextPaint(Paint.ANTI_ALIAS_FLAG).apply {
                        color = safeParseColor(layer.textColorHex, "#0B0E14")
                        this.alpha = alpha
                        textSize = (layer.height * 0.28f).coerceIn(14f, 64f)
                        typeface = Typeface.DEFAULT_BOLD
                        textAlign = Paint.Align.CENTER
                    }
                    canvas.drawText(label, cx, cy - (txtPaint.descent() + txtPaint.ascent()) / 2f, txtPaint)
                }
            }
            LayerType.TEXT -> {
                drawRtlShapedText(canvas, layer, alpha)
            }
        }
        canvas.restore()
    }

    private fun drawRtlShapedText(canvas: Canvas, layer: DesignLayer, alpha: Int) {
        val rawText = layer.textContent.orEmpty()
        if (rawText.isEmpty()) return

        val bidiText = if (layer.isRtl) {
            BidiFormatter.getInstance(true).unicodeWrap(rawText)
        } else {
            rawText
        }

        val textPaint = TextPaint(Paint.ANTI_ALIAS_FLAG or Paint.SUBPIXEL_TEXT_FLAG).apply {
            color = safeParseColor(layer.textColorHex, "#F8FAFC")
            this.alpha = alpha
            textSize = (layer.fontSizeSp ?: 48f) * 1.4f
            typeface = Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD)
        }

        val layoutWidth = layer.width.toInt().coerceAtLeast(32)
        val staticLayout = StaticLayout.Builder
            .obtain(bidiText, 0, bidiText.length, textPaint, layoutWidth)
            .setAlignment(Layout.Alignment.ALIGN_NORMAL)
            .setTextDirection(
                if (layer.isRtl) TextDirectionHeuristics.FIRSTSTRONG_RTL
                else TextDirectionHeuristics.FIRSTSTRONG_LTR
            )
            .setIncludePad(true)
            .setLineSpacing(4f, 1.12f)
            .build()

        canvas.save()
        canvas.translate(layer.x, layer.y)
        staticLayout.draw(canvas)
        canvas.restore()
    }

    private fun safeParseColor(hex: String?, fallback: String): Int {
        return try {
            Color.parseColor(hex ?: fallback)
        } catch (_: Throwable) {
            Color.parseColor(fallback)
        }
    }
}
