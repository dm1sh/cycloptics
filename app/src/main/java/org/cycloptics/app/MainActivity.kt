package org.cycloptics.app

import android.content.Intent
import android.net.Uri
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
import androidx.core.content.IntentCompat
import org.cycloptics.app.engine.DiagLog
import org.cycloptics.app.ui.CyclopticsApp

class MainActivity : ComponentActivity() {
    private val vm: MainViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        // Before anything else, so a failure during startup is still recorded.
        DiagLog.start(this)
        DiagLog.i("MainActivity", "Cycloptics ${BuildConfig.VERSION_NAME} (${BuildConfig.VERSION_CODE}) starting")
        enableEdgeToEdge()
        super.onCreate(savedInstanceState)
        setContent { CyclopticsApp(vm) }
        // Only on a fresh launch. After a rotation or process death the system
        // redelivers the same intent, and acting on it again would restart a run
        // the user has already seen (or already cancelled).
        if (savedInstanceState == null) handleIntent(intent)
    }

    /**
     * singleTop means a second share arrives here instead of creating another
     * activity, so the current document is not silently replaced by a new task.
     */
    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleIntent(intent)
    }

    private fun handleIntent(intent: Intent?) {
        if (intent == null) return
        val uris: List<Uri> = when (intent.action) {
            Intent.ACTION_SEND ->
                IntentCompat.getParcelableExtra(intent, Intent.EXTRA_STREAM, Uri::class.java)
                    ?.let { listOf(it) } ?: emptyList()

            Intent.ACTION_SEND_MULTIPLE ->
                IntentCompat.getParcelableArrayListExtra(intent, Intent.EXTRA_STREAM, Uri::class.java)
                    ?: emptyList()

            Intent.ACTION_VIEW -> intent.data?.let { listOf(it) } ?: emptyList()

            else -> emptyList()
        }
        if (uris.isEmpty()) return
        DiagLog.i("MainActivity", "incoming ${intent.action} with ${uris.size} item(s)")
        vm.startShared(uris)
    }
}
