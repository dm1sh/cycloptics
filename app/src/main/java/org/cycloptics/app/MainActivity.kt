package org.cycloptics.app

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.viewModels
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
    }
}
