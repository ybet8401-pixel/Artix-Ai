package com.artix.studio.ui.screens

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.artix.studio.ai.DeviceCapabilities
import com.artix.studio.ai.ModelId
import com.artix.studio.ai.ModelInstallState
import com.artix.studio.ai.ModelRuntimeStatus
import com.artix.studio.ui.DownloadFlowState
import com.artix.studio.ui.theme.ArtixColors
import com.artix.studio.ui.theme.GlassCard
import kotlin.math.roundToInt

@Composable
fun ArtixLogoMark(modifier: Modifier = Modifier) {
    Canvas(modifier = modifier) {
        val w = size.width
        val h = size.height
        val outer = Path().apply {
            moveTo(w * 0.5f, h * 0.1f)
            lineTo(w * 0.88f, h * 0.86f)
            lineTo(w * 0.68f, h * 0.86f)
            lineTo(w * 0.5f, h * 0.48f)
            lineTo(w * 0.32f, h * 0.86f)
            lineTo(w * 0.12f, h * 0.86f)
            close()
        }
        drawPath(
            path = outer,
            color = ArtixColors.GoldAccent,
            style = Stroke(width = w * 0.085f, cap = StrokeCap.Round)
        )
        drawLine(
            color = ArtixColors.TextPrimary,
            start = Offset(w * 0.36f, h * 0.68f),
            end = Offset(w * 0.64f, h * 0.68f),
            strokeWidth = w * 0.075f,
            cap = StrokeCap.Round
        )
    }
}

@Composable
fun OnboardingModelScreen(
    capabilities: DeviceCapabilities,
    downloadFlow: DownloadFlowState,
    modelStatuses: Map<ModelId, ModelRuntimeStatus>,
    onStartDownload: () -> Unit
) {
    Box(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(28.dp),
        contentAlignment = Alignment.Center
    ) {
        Column(
            modifier = Modifier.fillMaxWidth(),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.spacedBy(22.dp)
        ) {
            ArtixLogoMark(modifier = Modifier.size(64.dp))

            Column(
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Text(
                    text = "ARTIX AI",
                    fontSize = 36.sp,
                    fontWeight = FontWeight.Bold,
                    letterSpacing = 2.sp,
                    color = ArtixColors.TextPrimary
                )
                Text(
                    text = "Offline on-device AI design studio. Runs privately on your phone without cloud servers.",
                    fontSize = 14.sp,
                    lineHeight = 21.sp,
                    color = ArtixColors.TextMuted,
                    textAlign = TextAlign.Center
                )
            }

            if (!capabilities.canRunLocalImageGeneration && capabilities.imageGenerationIncompatibilityReason != null) {
                GlassCard(modifier = Modifier.fillMaxWidth()) {
                    Text(
                        text = capabilities.imageGenerationIncompatibilityReason,
                        modifier = Modifier.padding(14.dp),
                        fontSize = 12.sp,
                        color = ArtixColors.AmberWarn,
                        textAlign = TextAlign.Center
                    )
                }
            }

            if (!downloadFlow.isRunning && downloadFlow.errorMessage == null) {
                Button(
                    onClick = onStartDownload,
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(58.dp),
                    shape = RoundedCornerShape(16.dp),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = ArtixColors.GoldAccent,
                        contentColor = ArtixColors.GoldText
                    )
                ) {
                    Text(
                        text = "DOWNLOAD AI MODELS",
                        fontSize = 15.sp,
                        fontWeight = FontWeight.Bold,
                        letterSpacing = 1.sp
                    )
                }
            } else {
                GlassCard(modifier = Modifier.fillMaxWidth()) {
                    Column(
                        modifier = Modifier.padding(18.dp),
                        verticalArrangement = Arrangement.spacedBy(12.dp)
                    ) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text(
                                text = downloadFlow.activeModelName.ifBlank { "Preparing download" },
                                fontSize = 14.sp,
                                fontWeight = FontWeight.SemiBold,
                                color = ArtixColors.TextPrimary,
                                modifier = Modifier.weight(1f)
                            )
                            Text(
                                text = "${(downloadFlow.progress * 100f).roundToInt()}%",
                                fontSize = 14.sp,
                                fontWeight = FontWeight.Bold,
                                color = ArtixColors.GoldAccent
                            )
                        }

                        LinearProgressIndicator(
                            progress = { downloadFlow.progress },
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(8.dp),
                            color = ArtixColors.GoldAccent,
                            trackColor = ArtixColors.Obsidian
                        )

                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween
                        ) {
                            Text(
                                text = downloadFlow.phaseLabel,
                                fontSize = 12.sp,
                                color = ArtixColors.TextMuted
                            )
                            Text(
                                text = "${formatMb(downloadFlow.downloadedBytes)} / ${formatMb(downloadFlow.totalBytes)}",
                                fontSize = 12.sp,
                                color = ArtixColors.TextMuted
                            )
                        }

                        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                            listOf(ModelId.SMOL_VLM_256M, ModelId.QWEN3_0_6B_INT4, ModelId.TINY_SD_FP16).forEach { id ->
                                if (id == ModelId.TINY_SD_FP16 && !capabilities.canRunLocalImageGeneration) return@forEach
                                val st = modelStatuses[id] ?: return@forEach
                                ModelRowStatus(st)
                            }
                        }

                        downloadFlow.errorMessage?.let { err ->
                            Spacer(modifier = Modifier.height(4.dp))
                            Text(
                                text = err,
                                fontSize = 12.sp,
                                color = ArtixColors.CrimsonErr
                            )
                            Button(
                                onClick = onStartDownload,
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .height(48.dp),
                                shape = RoundedCornerShape(12.dp),
                                colors = ButtonDefaults.buttonColors(
                                    containerColor = ArtixColors.GoldAccent,
                                    contentColor = ArtixColors.GoldText
                                )
                            ) {
                                Text("RETRY", fontWeight = FontWeight.Bold)
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun ModelRowStatus(status: ModelRuntimeStatus) {
    val stateColor = when (status.state) {
        ModelInstallState.READY -> ArtixColors.EmeraldOk
        ModelInstallState.FAILED -> ArtixColors.CrimsonErr
        ModelInstallState.NOT_DOWNLOADED -> ArtixColors.TextMuted
        else -> ArtixColors.GoldAccent
    }
    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Text(
                text = status.spec.displayName,
                fontSize = 12.sp,
                color = ArtixColors.TextPrimary,
                modifier = Modifier.weight(1f)
            )
            Text(
                text = "${status.state.name} · ${formatMb(status.downloadedBytes)}/${formatMb(status.spec.totalBytes)}",
                fontSize = 11.sp,
                fontWeight = FontWeight.SemiBold,
                color = stateColor
            )
        }
        LinearProgressIndicator(
            progress = { status.progress },
            modifier = Modifier
                .fillMaxWidth()
                .height(4.dp),
            color = stateColor,
            trackColor = ArtixColors.Obsidian
        )
    }
}

private fun formatMb(bytes: Long): String = "${(bytes / (1024.0 * 1024.0)).roundToInt()} MB"
