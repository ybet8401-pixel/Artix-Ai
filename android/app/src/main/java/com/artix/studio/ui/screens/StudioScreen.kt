package com.artix.studio.ui.screens

import android.graphics.BitmapFactory
import android.net.Uri
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.filled.Send
import androidx.compose.material.icons.outlined.AddPhotoAlternate
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Slider
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.artix.studio.ai.DeviceCapabilities
import com.artix.studio.data.schema.ActionCommand
import com.artix.studio.data.schema.DesignDocument
import com.artix.studio.data.schema.DesignLayer
import com.artix.studio.render.DesignExporter
import com.artix.studio.render.ExportFormat
import com.artix.studio.ui.GenerationProgressState
import com.artix.studio.ui.theme.ArtixColors
import com.artix.studio.ui.theme.GlassCard

@Composable
fun StudioScreen(
    capabilities: DeviceCapabilities,
    referencePaths: List<String>,
    currentDocument: DesignDocument?,
    selectedLayerId: String?,
    generationState: GenerationProgressState,
    lastActionJson: ActionCommand?,
    saveBanner: String?,
    onAddReferences: (List<Uri>) -> Unit,
    onRemoveReference: (String) -> Unit,
    onCreateDesign: (String) -> Unit,
    onCancelGeneration: () -> Unit,
    onNewDesign: () -> Unit,
    onSelectLayer: (String) -> Unit,
    onUpdateLayer: ((DesignLayer) -> DesignLayer) -> Unit,
    onDeleteSelectedLayer: () -> Unit,
    onSendEditCommand: (String) -> Unit,
    onSaveResult: (ExportFormat, Boolean) -> Unit
) {
    if (currentDocument == null) {
        CreateDesignView(
            capabilities = capabilities,
            referencePaths = referencePaths,
            generationState = generationState,
            onAddReferences = onAddReferences,
            onRemoveReference = onRemoveReference,
            onCreateDesign = onCreateDesign,
            onCancelGeneration = onCancelGeneration
        )
    } else {
        ResultAndEditView(
            document = currentDocument,
            selectedLayerId = selectedLayerId,
            generationState = generationState,
            lastActionJson = lastActionJson,
            saveBanner = saveBanner,
            onNewDesign = onNewDesign,
            onSelectLayer = onSelectLayer,
            onUpdateLayer = onUpdateLayer,
            onDeleteSelectedLayer = onDeleteSelectedLayer,
            onSendEditCommand = onSendEditCommand,
            onSaveResult = onSaveResult
        )
    }
}

@Composable
private fun CreateDesignView(
    capabilities: DeviceCapabilities,
    referencePaths: List<String>,
    generationState: GenerationProgressState,
    onAddReferences: (List<Uri>) -> Unit,
    onRemoveReference: (String) -> Unit,
    onCreateDesign: (String) -> Unit,
    onCancelGeneration: () -> Unit
) {
    var description by remember { mutableStateOf("") }
    val multiImagePicker = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.GetMultipleContents()
    ) { uris ->
        if (uris.isNotEmpty()) onAddReferences(uris)
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 24.dp, vertical = 20.dp),
        verticalArrangement = Arrangement.spacedBy(20.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        // Element 1: ARTIX AI + small professional logo
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.Center
        ) {
            ArtixLogoMark(modifier = Modifier.size(28.dp))
            Spacer(modifier = Modifier.size(10.dp))
            Text(
                text = "ARTIX AI",
                fontSize = 20.sp,
                fontWeight = FontWeight.Bold,
                letterSpacing = 1.5.sp,
                color = ArtixColors.TextPrimary
            )
        }

        // Element 2: Large central area to add reference design(s)
        GlassCard(
            modifier = Modifier
                .fillMaxWidth()
                .height(210.dp)
                .clickable(enabled = !generationState.isRunning) {
                    multiImagePicker.launch("image/*")
                }
        ) {
            if (referencePaths.isEmpty()) {
                Column(
                    modifier = Modifier.fillMaxSize(),
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.Center
                ) {
                    Icon(
                        imageVector = Icons.Outlined.AddPhotoAlternate,
                        contentDescription = "Add Reference Design",
                        tint = ArtixColors.GoldAccent,
                        modifier = Modifier.size(44.dp)
                    )
                    Spacer(modifier = Modifier.height(10.dp))
                    Text(
                        text = "Add Reference Design",
                        fontSize = 16.sp,
                        fontWeight = FontWeight.SemiBold,
                        color = ArtixColors.TextPrimary
                    )
                    Spacer(modifier = Modifier.height(4.dp))
                    Text(
                        text = "Optional · Tap to choose from gallery",
                        fontSize = 12.sp,
                        color = ArtixColors.TextMuted
                    )
                }
            } else {
                Column(
                    modifier = Modifier
                        .fillMaxSize()
                        .padding(14.dp),
                    verticalArrangement = Arrangement.SpaceBetween
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(
                            text = "Add Reference Design (${referencePaths.size})",
                            fontSize = 13.sp,
                            fontWeight = FontWeight.SemiBold,
                            color = ArtixColors.GoldAccent
                        )
                        Text(
                            text = "+ Add more",
                            fontSize = 12.sp,
                            color = ArtixColors.TextPrimary
                        )
                    }
                    LazyRow(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                        items(referencePaths) { path ->
                            val thumb = remember(path) {
                                val opts = BitmapFactory.Options().apply { inSampleSize = 2 }
                                BitmapFactory.decodeFile(path, opts)?.asImageBitmap()
                            }
                            Box(
                                modifier = Modifier
                                    .size(130.dp)
                                    .clip(RoundedCornerShape(12.dp))
                                    .border(1.dp, ArtixColors.GlassBorder, RoundedCornerShape(12.dp))
                            ) {
                                if (thumb != null) {
                                    Image(
                                        bitmap = thumb,
                                        contentDescription = "Reference Image",
                                        contentScale = ContentScale.Crop,
                                        modifier = Modifier.fillMaxSize()
                                    )
                                }
                                IconButton(
                                    onClick = { onRemoveReference(path) },
                                    modifier = Modifier.align(Alignment.TopEnd)
                                ) {
                                    Icon(
                                        imageVector = Icons.Outlined.Close,
                                        contentDescription = "Remove Reference",
                                        tint = ArtixColors.TextPrimary
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }

        // Element 3: Sleek description input box supporting Arabic, French, English
        OutlinedTextField(
            value = description,
            onValueChange = { description = it },
            placeholder = {
                Text(
                    text = "Describe the design you want to create...",
                    color = ArtixColors.TextMuted
                )
            },
            minLines = 4,
            maxLines = 6,
            shape = RoundedCornerShape(18.dp),
            colors = OutlinedTextFieldDefaults.colors(
                focusedContainerColor = ArtixColors.GlassSurface,
                unfocusedContainerColor = ArtixColors.GlassSurface,
                focusedBorderColor = ArtixColors.GoldAccent,
                unfocusedBorderColor = ArtixColors.GlassBorder,
                focusedTextColor = ArtixColors.TextPrimary,
                unfocusedTextColor = ArtixColors.TextPrimary
            ),
            modifier = Modifier.fillMaxWidth()
        )

        if (!capabilities.canRunLocalImageGeneration && capabilities.imageGenerationIncompatibilityReason != null) {
            Text(
                text = capabilities.imageGenerationIncompatibilityReason,
                fontSize = 12.sp,
                color = ArtixColors.AmberWarn
            )
        }

        // Element 4: Single CREATE DESIGN button
        if (generationState.isRunning) {
            GlassCard(modifier = Modifier.fillMaxWidth()) {
                Column(
                    modifier = Modifier.padding(16.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Text(
                        text = generationState.stageLabel,
                        fontSize = 13.sp,
                        color = ArtixColors.GoldAccent
                    )
                    LinearProgressIndicator(
                        progress = { generationState.progress },
                        modifier = Modifier.fillMaxWidth(),
                        color = ArtixColors.GoldAccent
                    )
                    TextButton(onClick = onCancelGeneration) {
                        Text("Cancel")
                    }
                }
            }
        } else {
            Button(
                onClick = { onCreateDesign(description) },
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
                    text = "CREATE DESIGN",
                    fontSize = 15.sp,
                    fontWeight = FontWeight.Bold,
                    letterSpacing = 1.sp
                )
            }
        }

        generationState.error?.let { err ->
            Text(
                text = err,
                fontSize = 12.sp,
                color = ArtixColors.CrimsonErr
            )
        }
    }
}

@Composable
private fun ResultAndEditView(
    document: DesignDocument,
    selectedLayerId: String?,
    generationState: GenerationProgressState,
    lastActionJson: ActionCommand?,
    saveBanner: String?,
    onNewDesign: () -> Unit,
    onSelectLayer: (String) -> Unit,
    onUpdateLayer: ((DesignLayer) -> DesignLayer) -> Unit,
    onDeleteSelectedLayer: () -> Unit,
    onSendEditCommand: (String) -> Unit,
    onSaveResult: (ExportFormat, Boolean) -> Unit
) {
    BackHandler(onBack = onNewDesign)
    var showEditor by remember { mutableStateOf(false) }
    var editPrompt by remember { mutableStateOf("") }

    val previewBitmap = remember(document) {
        DesignExporter.renderDocumentToBitmap(
            document = document,
            targetWidth = 720,
            targetHeight = ((720f * document.canvasHeight) / document.canvasWidth).toInt().coerceAtLeast(240),
            excludeBackground = false
        ).asImageBitmap()
    }

    val selectedLayer = document.layers.firstOrNull { it.id == selectedLayerId }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .verticalScroll(rememberScrollState())
            .padding(20.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp),
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                ArtixLogoMark(modifier = Modifier.size(24.dp))
                Spacer(modifier = Modifier.size(8.dp))
                Text("ARTIX AI", fontWeight = FontWeight.Bold, color = ArtixColors.TextPrimary)
            }
            TextButton(onClick = onNewDesign) {
                Text("New Design", color = ArtixColors.GoldAccent)
            }
        }

        // Large Design Preview
        val aspect = document.canvasWidth.toFloat() / document.canvasHeight.toFloat()
        Canvas(
            modifier = Modifier
                .fillMaxWidth()
                .aspectRatio(aspect.coerceIn(0.55f, 1.8f))
                .clip(RoundedCornerShape(16.dp))
                .border(1.dp, ArtixColors.GlassBorder, RoundedCornerShape(16.dp))
                .pointerInput(showEditor, selectedLayerId, document.canvasWidth) {
                    if (showEditor) {
                        detectDragGestures { change, dragAmount ->
                            change.consume()
                            val scale = document.canvasWidth.toFloat() / size.width.toFloat().coerceAtLeast(1f)
                            onUpdateLayer { layer ->
                                layer.copy(x = layer.x + dragAmount.x * scale, y = layer.y + dragAmount.y * scale)
                            }
                        }
                    }
                }
        ) {
            drawImage(
                image = previewBitmap,
                dstOffset = IntOffset.Zero,
                dstSize = IntSize(size.width.toInt(), size.height.toInt())
            )
        }

        // Result Actions: Edit, Save PNG, Save JPG
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            OutlinedButton(
                onClick = { showEditor = !showEditor },
                modifier = Modifier.weight(1f)
            ) {
                Text(if (showEditor) "Done" else "Edit", color = ArtixColors.TextPrimary)
            }
            Button(
                onClick = { onSaveResult(ExportFormat.PNG, false) },
                modifier = Modifier.weight(1f),
                colors = ButtonDefaults.buttonColors(containerColor = ArtixColors.GoldAccent, contentColor = ArtixColors.GoldText)
            ) {
                Text("Save PNG", fontWeight = FontWeight.Bold)
            }
            OutlinedButton(
                onClick = { onSaveResult(ExportFormat.JPG, false) },
                modifier = Modifier.weight(1f)
            ) {
                Text("Save JPG", color = ArtixColors.TextPrimary)
            }
        }

        saveBanner?.let { msg ->
            Text(msg, fontSize = 12.sp, color = ArtixColors.EmeraldOk)
        }

        if (showEditor) {
            GlassCard(modifier = Modifier.fillMaxWidth()) {
                Column(
                    modifier = Modifier.padding(14.dp),
                    verticalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        items(document.layers) { layer ->
                            FilterChip(
                                selected = layer.id == selectedLayerId,
                                onClick = { onSelectLayer(layer.id) },
                                label = { Text(layer.name) }
                            )
                        }
                    }

                    selectedLayer?.let { layer ->
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween,
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Text("${layer.name} · ${layer.type.name}", fontSize = 12.sp, color = ArtixColors.GoldAccent)
                            TextButton(onClick = onDeleteSelectedLayer) {
                                Text("Delete Layer", color = ArtixColors.CrimsonErr)
                            }
                        }
                        if (layer.textContent != null) {
                            OutlinedTextField(
                                value = layer.textContent,
                                onValueChange = { next -> onUpdateLayer { it.copy(textContent = next) } },
                                label = { Text("Text") },
                                modifier = Modifier.fillMaxWidth()
                            )
                        }
                        Slider(
                            value = layer.opacity,
                            onValueChange = { op -> onUpdateLayer { it.copy(opacity = op) } }
                        )
                    }

                    lastActionJson?.let { cmd ->
                        Text(
                            text = "${cmd.action.name}: ${cmd.layer_id}.${cmd.property} -> ${cmd.new_value}",
                            fontSize = 11.sp,
                            color = ArtixColors.EmeraldOk
                        )
                    }

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        OutlinedTextField(
                            value = editPrompt,
                            onValueChange = { editPrompt = it },
                            placeholder = { Text("Ask AI to adjust a layer...") },
                            singleLine = true,
                            modifier = Modifier.weight(1f)
                        )
                        IconButton(
                            onClick = {
                                if (editPrompt.isNotBlank() && !generationState.isRunning) {
                                    onSendEditCommand(editPrompt)
                                    editPrompt = ""
                                }
                            }
                        ) {
                            Icon(
                                imageVector = Icons.AutoMirrored.Filled.Send,
                                contentDescription = "Apply Edit",
                                tint = ArtixColors.GoldAccent
                            )
                        }
                    }
                }
            }
        }
    }
}
