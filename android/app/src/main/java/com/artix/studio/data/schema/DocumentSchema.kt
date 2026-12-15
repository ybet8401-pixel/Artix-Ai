package com.artix.studio.data.schema

import kotlinx.serialization.Serializable
import java.util.UUID

@Serializable
enum class LayerType {
    BACKGROUND,
    IMAGE,
    TEXT,
    LOGO,
    SHAPE,
    DECORATIVE_ELEMENT,
    GRADIENT,
    SHADOW,
    MASK
}

@Serializable
enum class DesignPreset(val label: String, val width: Int, val height: Int) {
    INSTAGRAM_POST("Instagram Post", 1080, 1080),
    INSTAGRAM_STORY("Instagram Story", 1080, 1920),
    FACEBOOK_POST("Facebook Post", 1200, 630),
    TIKTOK_COVER("TikTok Cover", 1080, 1920),
    YOUTUBE_THUMBNAIL("YouTube Thumbnail", 1280, 720),
    CUSTOM("Custom Dimensions", 1080, 1080)
}

@Serializable
data class DesignLayer(
    val id: String = UUID.randomUUID().toString(),
    val type: LayerType,
    val name: String,
    val x: Float,
    val y: Float,
    val width: Float,
    val height: Float,
    val rotation: Float = 0f,
    val opacity: Float = 1f,
    val visible: Boolean = true,
    val zIndex: Int = 0,
    val textContent: String? = null,
    val textColorHex: String? = null,
    val fontSizeSp: Float? = null,
    val isRtl: Boolean = true,
    val fillColorHex: String? = null,
    val gradientEndHex: String? = null,
    val assetPath: String? = null,
    val cornerRadius: Float = 0f,
    val properties: Map<String, String> = emptyMap()
)

@Serializable
data class ReferenceColorPalette(
    val dominantBackground: String,
    val secondarySurface: String,
    val accentPrimary: String,
    val accentSecondary: String
)

@Serializable
data class ReferenceComposition(
    val layoutStyle: String,
    val lightingMood: String,
    val contrastLevel: String,
    val shadowDepth: Float,
    val visionSignature: Float
)

@Serializable
data class ReferenceElementRegion(
    val role: String,
    val xRatio: Float,
    val yRatio: Float,
    val widthRatio: Float,
    val heightRatio: Float
)

@Serializable
data class StyleProfile(
    val paletteHex: List<String>,
    val typographyMood: String,
    val lightingPromptHint: String,
    val backgroundHex: String,
    val recommendedTextHex: String
)

@Serializable
data class ReferenceDesignAnalysis(
    val aspectRatio: String,
    val palette: ReferenceColorPalette,
    val composition: ReferenceComposition,
    val detectedRegions: List<ReferenceElementRegion>,
    val styleProfile: StyleProfile
)

@Serializable
enum class ActionType {
    UPDATE_LAYER,
    DELETE_LAYER,
    REGENERATE_LAYER
}

@Serializable
data class ActionCommand(
    val action: ActionType,
    val layer_id: String,
    val property: String,
    val old_value: String,
    val new_value: String
)

@Serializable
data class DesignDocument(
    val id: String = UUID.randomUUID().toString(),
    val title: String,
    val preset: DesignPreset,
    val canvasWidth: Int,
    val canvasHeight: Int,
    val prompt: String,
    val languageCode: String = "ar",
    val styleProfile: StyleProfile? = null,
    val layers: List<DesignLayer> = emptyList(),
    val updatedAtEpochMs: Long = System.currentTimeMillis()
)
