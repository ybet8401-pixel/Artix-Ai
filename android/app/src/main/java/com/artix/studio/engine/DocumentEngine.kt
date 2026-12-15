package com.artix.studio.engine

import com.artix.studio.data.schema.ActionCommand
import com.artix.studio.data.schema.ActionType
import com.artix.studio.data.schema.DesignDocument
import com.artix.studio.data.schema.DesignLayer
import com.artix.studio.data.schema.DesignPreset
import com.artix.studio.data.schema.LayerType
import com.artix.studio.data.schema.ReferenceDesignAnalysis
import com.artix.studio.data.schema.StyleProfile

/**
 * Pure, immutable Document Engine managing multi-layer ARTIX AI designs.
 * Guarantees isolated single-layer edits without rebuilding untouched layers.
 */
object DocumentEngine {

    fun createNewDesign(
        title: String,
        prompt: String,
        headlineText: String,
        preset: DesignPreset,
        customWidth: Int = preset.width,
        customHeight: Int = preset.height,
        languageCode: String = "ar",
        referenceAnalysis: ReferenceDesignAnalysis? = null,
        generatedBackgroundPath: String? = null,
        generatedSubjectPath: String? = null
    ): DesignDocument {
        val w = if (preset == DesignPreset.CUSTOM) customWidth.coerceIn(256, 4096) else preset.width
        val h = if (preset == DesignPreset.CUSTOM) customHeight.coerceIn(256, 4096) else preset.height

        val style: StyleProfile? = referenceAnalysis?.styleProfile
        val bgColor = style?.backgroundHex ?: "#0F172A"
        val accentHex = style?.paletteHex?.getOrNull(2) ?: "#E2B96F"
        val textHex = style?.recommendedTextHex ?: "#F8FAFC"

        val layers = mutableListOf<DesignLayer>()

        layers += DesignLayer(
            id = "layer_bg",
            type = LayerType.BACKGROUND,
            name = "Background",
            x = 0f,
            y = 0f,
            width = w.toFloat(),
            height = h.toFloat(),
            zIndex = 0,
            fillColorHex = bgColor,
            assetPath = generatedBackgroundPath
        )

        layers += DesignLayer(
            id = "layer_gradient",
            type = LayerType.GRADIENT,
            name = "Ambient Gradient",
            x = 0f,
            y = 0f,
            width = w.toFloat(),
            height = h.toFloat(),
            opacity = 0.55f,
            zIndex = 1,
            fillColorHex = "#00000000",
            gradientEndHex = bgColor
        )

        if (generatedSubjectPath != null) {
            val subjectRegion = referenceAnalysis?.detectedRegions?.firstOrNull { it.role == "focal_subject" }
            val sx = (subjectRegion?.xRatio ?: 0.14f) * w
            val sy = (subjectRegion?.yRatio ?: 0.34f) * h
            val sw = (subjectRegion?.widthRatio ?: 0.72f) * w
            val sh = (subjectRegion?.heightRatio ?: 0.44f) * h
            layers += DesignLayer(
                id = "layer_subject",
                type = LayerType.IMAGE,
                name = "Focal Subject",
                x = sx,
                y = sy,
                width = sw,
                height = sh,
                zIndex = 2,
                assetPath = generatedSubjectPath,
                cornerRadius = 24f
            )
        }

        layers += DesignLayer(
            id = "layer_decor_accent",
            type = LayerType.DECORATIVE_ELEMENT,
            name = "Accent Frame",
            x = w * 0.08f,
            y = h * 0.08f,
            width = w * 0.18f,
            height = 10f,
            zIndex = 3,
            fillColorHex = accentHex,
            cornerRadius = 5f
        )

        val headRegion = referenceAnalysis?.detectedRegions?.firstOrNull { it.role == "headline_zone" }
        layers += DesignLayer(
            id = "layer_headline",
            type = LayerType.TEXT,
            name = "Headline",
            x = (headRegion?.xRatio ?: 0.08f) * w,
            y = (headRegion?.yRatio ?: 0.12f) * h,
            width = (headRegion?.widthRatio ?: 0.84f) * w,
            height = (headRegion?.heightRatio ?: 0.18f) * h,
            zIndex = 4,
            textContent = headlineText,
            textColorHex = textHex,
            fontSizeSp = (w * 0.055f).coerceIn(28f, 92f),
            isRtl = languageCode == "ar" || containsArabic(headlineText)
        )

        layers += DesignLayer(
            id = "layer_logo",
            type = LayerType.LOGO,
            name = "Brand Logo",
            x = w * 0.08f,
            y = h * 0.78f,
            width = w * 0.14f,
            height = w * 0.14f,
            zIndex = 5,
            fillColorHex = accentHex,
            textContent = "ARTIX",
            textColorHex = "#0B0E14",
            cornerRadius = 20f
        )

        return DesignDocument(
            title = title,
            preset = preset,
            canvasWidth = w,
            canvasHeight = h,
            prompt = prompt,
            languageCode = languageCode,
            styleProfile = style,
            layers = layers
        )
    }

    fun updateLayer(
        document: DesignDocument,
        layerId: String,
        transform: (DesignLayer) -> DesignLayer
    ): DesignDocument {
        val nextLayers = document.layers.map { layer ->
            if (layer.id == layerId) transform(layer) else layer
        }
        return document.copy(layers = nextLayers, updatedAtEpochMs = System.currentTimeMillis())
    }

    fun deleteLayer(document: DesignDocument, layerId: String): DesignDocument {
        val nextLayers = document.layers.filterNot { it.id == layerId }
        return document.copy(layers = nextLayers, updatedAtEpochMs = System.currentTimeMillis())
    }

    fun addLayer(document: DesignDocument, layer: DesignLayer): DesignDocument {
        val maxZ = (document.layers.maxOfOrNull { it.zIndex } ?: 0) + 1
        return document.copy(
            layers = document.layers + layer.copy(zIndex = maxZ),
            updatedAtEpochMs = System.currentTimeMillis()
        )
    }

    fun applyActionCommand(document: DesignDocument, command: ActionCommand): DesignDocument {
        return when (command.action) {
            ActionType.DELETE_LAYER -> deleteLayer(document, command.layer_id)
            ActionType.REGENERATE_LAYER -> updateLayer(document, command.layer_id) { layer ->
                layer.copy(
                    assetPath = command.new_value.ifBlank { layer.assetPath },
                    properties = layer.properties + ("regenerated" to "true")
                )
            }
            ActionType.UPDATE_LAYER -> updateLayer(document, command.layer_id) { layer ->
                when (command.property.lowercase()) {
                    "x" -> layer.copy(x = command.new_value.toFloatOrNull() ?: layer.x)
                    "y" -> layer.copy(y = command.new_value.toFloatOrNull() ?: layer.y)
                    "width" -> layer.copy(width = (command.new_value.toFloatOrNull() ?: layer.width).coerceAtLeast(24f))
                    "height" -> layer.copy(height = (command.new_value.toFloatOrNull() ?: layer.height).coerceAtLeast(24f))
                    "size" -> {
                        val parts = command.new_value.lowercase().split("x")
                        val nw = (parts.getOrNull(0)?.toFloatOrNull() ?: (layer.width * 1.25f)).coerceAtLeast(24f)
                        val nh = (parts.getOrNull(1)?.toFloatOrNull() ?: (layer.height * 1.25f)).coerceAtLeast(24f)
                        layer.copy(
                            width = nw,
                            height = nh,
                            x = minOf(layer.x, (document.canvasWidth - nw - 24f).coerceAtLeast(0f)),
                            y = minOf(layer.y, (document.canvasHeight - nh - 24f).coerceAtLeast(0f))
                        )
                    }
                    "scale" -> {
                        val s = command.new_value.toFloatOrNull()?.coerceIn(0.2f, 4f) ?: 1.25f
                        val nw = layer.width * s
                        val nh = layer.height * s
                        layer.copy(
                            width = nw,
                            height = nh,
                            x = minOf(layer.x, (document.canvasWidth - nw - 24f).coerceAtLeast(0f)),
                            y = minOf(layer.y, (document.canvasHeight - nh - 24f).coerceAtLeast(0f))
                        )
                    }
                    "rotation" -> layer.copy(rotation = command.new_value.toFloatOrNull() ?: layer.rotation)
                    "opacity" -> layer.copy(opacity = (command.new_value.toFloatOrNull() ?: layer.opacity).coerceIn(0f, 1f))
                    "visible" -> layer.copy(visible = command.new_value.toBooleanStrictOrNull() ?: layer.visible)
                    "color" -> if (layer.type == LayerType.TEXT) {
                        layer.copy(textColorHex = command.new_value)
                    } else {
                        layer.copy(fillColorHex = command.new_value)
                    }
                    "text", "title" -> layer.copy(
                        textContent = command.new_value,
                        isRtl = containsArabic(command.new_value) || layer.isRtl
                    )
                    "professional_polish" -> layer.copy(
                        cornerRadius = maxOf(layer.cornerRadius, 18f),
                        properties = layer.properties + ("polish" to "enhanced")
                    )
                    else -> layer
                }
            }
        }
    }

    fun containsArabic(text: String): Boolean =
        text.any { ch -> ch in '\u0600'..'\u06FF' || ch in '\u0750'..'\u077F' || ch in '\u08A0'..'\u08FF' }
}
