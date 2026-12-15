package com.artix.studio.ui.theme

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalLayoutDirection
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.LayoutDirection
import androidx.compose.ui.unit.dp

object ArtixColors {
    val Obsidian = Color(0xFF0B0E14)
    val GlassSurface = Color(0xCC151B26)
    val GlassBorder = Color(0x33FFFFFF)
    val GoldAccent = Color(0xFFE2B96F)
    val GoldText = Color(0xFF0B0E14)
    val TextPrimary = Color(0xFFF8FAFC)
    val TextMuted = Color(0xFF94A3B8)
    val EmeraldOk = Color(0xFF22C55E)
    val AmberWarn = Color(0xFFF59E0B)
    val CrimsonErr = Color(0xFFEF4444)
}

private val DarkColorPalette = darkColorScheme(
    primary = ArtixColors.GoldAccent,
    onPrimary = ArtixColors.GoldText,
    background = ArtixColors.Obsidian,
    onBackground = ArtixColors.TextPrimary,
    surface = ArtixColors.GlassSurface,
    onSurface = ArtixColors.TextPrimary,
    error = ArtixColors.CrimsonErr
)

@Composable
fun ArtixTheme(
    isRtl: Boolean,
    content: @Composable () -> Unit
) {
    val direction = if (isRtl) LayoutDirection.Rtl else LayoutDirection.Ltr
    CompositionLocalProvider(LocalLayoutDirection provides direction) {
        MaterialTheme(
            colorScheme = DarkColorPalette,
            content = content
        )
    }
}

@Composable
fun GlassCard(
    modifier: Modifier = Modifier,
    cornerRadius: Dp = 20.dp,
    content: @Composable () -> Unit
) {
    Surface(
        modifier = modifier,
        shape = RoundedCornerShape(cornerRadius),
        color = ArtixColors.GlassSurface,
        border = BorderStroke(1.dp, ArtixColors.GlassBorder),
        tonalElevation = 0.dp
    ) {
        content()
    }
}
