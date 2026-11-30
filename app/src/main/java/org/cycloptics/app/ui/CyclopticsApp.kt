package org.cycloptics.app.ui

import android.net.Uri
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.padding
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Surface
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.core.content.FileProvider
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import kotlinx.coroutines.launch
import org.cycloptics.app.MainViewModel
import org.cycloptics.app.Screen
import org.cycloptics.app.data.ModelSlot
import org.cycloptics.app.ui.screens.AboutScreen
import org.cycloptics.app.ui.screens.HomeScreen
import org.cycloptics.app.ui.screens.ModelsScreen
import org.cycloptics.app.ui.screens.ResultScreen
import org.cycloptics.app.ui.screens.SettingsScreen
import org.cycloptics.app.ui.theme.CyclopticsTheme
import java.io.File

@Composable
fun CyclopticsApp(vm: MainViewModel) {
    val state by vm.ui.collectAsStateWithLifecycle()
    val settings by vm.settings.collectAsStateWithLifecycle()
    val models by vm.models.collectAsStateWithLifecycle()

    val context = LocalContext.current
    val snackbar = remember { SnackbarHostState() }
    val scope = rememberCoroutineScope()
    var pendingSlot by remember { mutableStateOf<ModelSlot?>(null) }

    val photos = rememberLauncherForActivityResult(
        ActivityResultContracts.PickMultipleVisualMedia(30),
    ) { uris -> if (uris.isNotEmpty()) vm.startImages(uris) }

    val camera = rememberLauncherForActivityResult(
        ActivityResultContracts.TakePicture(),
    ) { ok -> vm.onCameraResult(ok) }

    val document = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenDocument(),
    ) { uri -> uri?.let(vm::startDocument) }

    val modelFile = rememberLauncherForActivityResult(
        ActivityResultContracts.OpenDocument(),
    ) { uri ->
        val slot = pendingSlot
        pendingSlot = null
        if (uri != null && slot != null) {
            val warning = vm.modelStore.accept(slot, uri)
            vm.releaseEngine()
            if (warning != null) scope.launch { snackbar.showSnackbar(warning) }
        }
    }

    val saveFile = rememberLauncherForActivityResult(
        ActivityResultContracts.CreateDocument("text/markdown"),
    ) { uri -> uri?.let(vm::saveTo) }

    LaunchedEffect(state.notice) {
        state.notice?.let {
            snackbar.showSnackbar(it)
            vm.consumeNotice()
        }
    }
    LaunchedEffect(state.error) {
        state.error?.let {
            snackbar.showSnackbar(it)
            vm.consumeError()
        }
    }

    BackHandler(enabled = state.screen != Screen.HOME) {
        if (state.running) vm.cancelRun()
        vm.navigate(if (state.screen == Screen.RESULT) Screen.HOME else Screen.HOME)
    }

    CyclopticsTheme(dynamicColor = settings.dynamicColor) {
        Surface(Modifier.fillMaxSize(), color = MaterialTheme.colorScheme.background) {
            Scaffold(snackbarHost = { SnackbarHost(snackbar) }) { padding ->
                Box(Modifier.fillMaxSize().padding(padding)) {
                    when (state.screen) {
                        Screen.HOME -> HomeScreen(
                            models = models,
                            onPhotos = {
                                photos.launch(
                                    PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly),
                                )
                            },
                            onCamera = {
                                val uri = newCaptureUri(context)
                                vm.pickCameraUri(uri)
                                camera.launch(uri)
                            },
                            onDocument = { document.launch(arrayOf("*/*")) },
                            onModels = { vm.navigate(Screen.MODELS) },
                            onSettings = { vm.navigate(Screen.SETTINGS) },
                            onAbout = { vm.navigate(Screen.ABOUT) },
                        )

                        Screen.MODELS -> ModelsScreen(
                            models = models,
                            onPick = { slot ->
                                pendingSlot = slot
                                modelFile.launch(arrayOf("*/*"))
                            },
                            onClear = { slot ->
                                vm.modelStore.clear(slot)
                                vm.releaseEngine()
                            },
                            onBack = { vm.navigate(Screen.HOME) },
                        )

                        Screen.RESULT -> ResultScreen(
                            state = state,
                            onBack = {
                                if (state.running) vm.cancelRun()
                                vm.navigate(Screen.HOME)
                            },
                            onSave = { saveFile.launch(vm.suggestedFileName()) },
                            onCancel = vm::cancelRun,
                            onEditMode = vm::setEditMode,
                            onTextChanged = vm::updateMarkdown,
                        )

                        Screen.SETTINGS -> SettingsScreen(
                            settings = settings,
                            engineLoaded = state.engineLoaded,
                            onChange = vm::updateSettings,
                            onUnload = vm::releaseEngine,
                            onBack = { vm.navigate(Screen.HOME) },
                        )

                        Screen.ABOUT -> AboutScreen(onBack = { vm.navigate(Screen.HOME) })
                    }
                }
            }
        }
    }
}

private fun newCaptureUri(context: android.content.Context): Uri {
    val dir = File(context.cacheDir, "captures").apply { mkdirs() }
    val file = File(dir, "capture-${System.currentTimeMillis()}.jpg")
    return FileProvider.getUriForFile(context, "${context.packageName}.fileprovider", file)
}
