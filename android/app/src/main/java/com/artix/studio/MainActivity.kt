package com.artix.studio

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.navigation.compose.NavHost
import androidx.navigation.compose.composable
import androidx.navigation.compose.rememberNavController
import com.artix.studio.render.Artix3DBackdrop
import com.artix.studio.ui.ArtixViewModel
import com.artix.studio.ui.screens.OnboardingModelScreen
import com.artix.studio.ui.screens.StudioScreen
import com.artix.studio.ui.theme.ArtixTheme

private object Routes {
    const val DOWNLOAD = "download"
    const val STUDIO = "studio"
}

class MainActivity : ComponentActivity() {
    private val viewModel: ArtixViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        setContent {
            val settings by viewModel.userSettings.collectAsState()
            val statuses by viewModel.modelStatuses.collectAsState()
            val downloadFlow by viewModel.downloadFlow.collectAsState()
            val referencePaths by viewModel.referencePaths.collectAsState()
            val currentDocument by viewModel.currentDocument.collectAsState()
            val selectedLayerId by viewModel.selectedLayerId.collectAsState()
            val generationState by viewModel.generationState.collectAsState()
            val lastActionJson by viewModel.lastActionJson.collectAsState()
            val saveBanner by viewModel.saveBanner.collectAsState()

            val allReady = viewModel.allRequiredModelsReady(statuses)
            val startDestination = if (allReady) Routes.STUDIO else Routes.DOWNLOAD

            ArtixTheme(isRtl = settings.language.isRtl) {
                Box(modifier = Modifier.fillMaxSize()) {
                    Artix3DBackdrop(
                        modifier = Modifier.fillMaxSize(),
                        renderScale = viewModel.capabilities.maxBackdropScale,
                        isHeavyComputeActive = generationState.isRunning || downloadFlow.isRunning
                    )

                    val navController = rememberNavController()
                    Box(
                        modifier = Modifier
                            .fillMaxSize()
                            .systemBarsPadding()
                    ) {
                        NavHost(
                            navController = navController,
                            startDestination = startDestination
                        ) {
                            composable(Routes.DOWNLOAD) {
                                LaunchedEffect(allReady) {
                                    if (allReady) {
                                        navController.navigate(Routes.STUDIO) {
                                            popUpTo(Routes.DOWNLOAD) { inclusive = true }
                                        }
                                    }
                                }
                                OnboardingModelScreen(
                                    capabilities = viewModel.capabilities,
                                    downloadFlow = downloadFlow,
                                    modelStatuses = statuses,
                                    onStartDownload = viewModel::startSingleButtonDownloadFlow
                                )
                            }

                            composable(Routes.STUDIO) {
                                StudioScreen(
                                    capabilities = viewModel.capabilities,
                                    referencePaths = referencePaths,
                                    currentDocument = currentDocument,
                                    selectedLayerId = selectedLayerId,
                                    generationState = generationState,
                                    lastActionJson = lastActionJson,
                                    saveBanner = saveBanner,
                                    onAddReferences = viewModel::addReferenceUris,
                                    onRemoveReference = viewModel::removeReferencePath,
                                    onCreateDesign = viewModel::createDesign,
                                    onCancelGeneration = viewModel::cancelGeneration,
                                    onNewDesign = viewModel::clearActiveResultForNewDesign,
                                    onSelectLayer = viewModel::selectLayer,
                                    onUpdateLayer = viewModel::updateSelectedLayer,
                                    onDeleteSelectedLayer = viewModel::deleteSelectedLayer,
                                    onSendEditCommand = viewModel::sendSmartEditCommand,
                                    onSaveResult = viewModel::saveResult
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}
