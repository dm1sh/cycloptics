# Cycloptics R8 rules.

# --- JNI entry points -------------------------------------------------------
# Native code resolves these by name; renaming them breaks the bridge.
-keepclasseswithmembernames class * {
    native <methods>;
}
-keep class org.cycloptics.app.engine.VlmBridge { *; }
-keep class org.cycloptics.app.engine.VlmBridge$* { *; }
-keep class org.cycloptics.app.input.DjvuBridge { *; }
-keep class org.cycloptics.app.input.DjvuBridge$* { *; }

# --- ONNX Runtime -----------------------------------------------------------
# The Java API is a thin JNI shim; its fields and callbacks are touched natively.
-keep class ai.onnxruntime.** { *; }
-dontwarn ai.onnxruntime.**
# Telemetry is disabled at runtime (OrtEnvironment.setTelemetry(false)) and the app
# declares no INTERNET permission, so these classes are inert. Keep them so the
# native library's optional lookups do not fail.
-keep class ai.onnxruntime.telemetry.** { *; }

# --- Markwon ----------------------------------------------------------------
-keep class io.noties.markwon.** { *; }
-dontwarn io.noties.markwon.**
-keep class org.commonmark.** { *; }
-dontwarn org.commonmark.**

# --- JLaTeXMath -------------------------------------------------------------
# Font and glyph tables are loaded reflectively from assets.
-keep class ru.noties.jlatexmath.** { *; }
-keep class org.scilab.forge.jlatexmath.** { *; }
-dontwarn org.scilab.forge.jlatexmath.**
-dontwarn java.awt.**
-dontwarn javax.swing.**
-dontwarn javax.imageio.**

# --- Compose / coroutines ---------------------------------------------------
-dontwarn kotlinx.coroutines.**
-keepclassmembers class kotlinx.coroutines.** { volatile <fields>; }

# Keep line numbers for usable crash reports without leaking source file names.
-keepattributes SourceFile,LineNumberTable
-renamesourcefileattribute SourceFile
