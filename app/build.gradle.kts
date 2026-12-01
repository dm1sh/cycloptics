import java.util.Properties
import java.util.Base64

plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.kotlin.compose)
}

/* ------------------------------------------------------------------------- *
 * Signing
 *
 * The release/debug keystore is never committed. CI materialises it from the
 * CYCLOPTICS_KEYSTORE_BASE64 repository secret; a local developer can instead
 * drop a `keystore.properties` next to the root build file. When neither is
 * present, release builds stay unsigned so that F-Droid can sign with its own
 * key and `./gradlew assembleRelease` still works on a fresh clone.
 * ------------------------------------------------------------------------- */
val keystorePropsFile = rootProject.file("keystore.properties")
val keystoreProps = Properties().apply {
    if (keystorePropsFile.exists()) keystorePropsFile.inputStream().use { load(it) }
}

fun secret(envName: String, propName: String): String? =
    System.getenv(envName)?.takeIf { it.isNotBlank() }
        ?: keystoreProps.getProperty(propName)?.takeIf { it.isNotBlank() }

val signingStorePassword = secret("CYCLOPTICS_KEYSTORE_PASSWORD", "storePassword")
val signingKeyAlias = secret("CYCLOPTICS_KEY_ALIAS", "keyAlias")
val signingKeyPassword = secret("CYCLOPTICS_KEY_PASSWORD", "keyPassword")
val signingStoreFile: File? = run {
    val inline = secret("CYCLOPTICS_KEYSTORE_BASE64", "storeBase64")
    val explicit = secret("CYCLOPTICS_KEYSTORE_FILE", "storeFile")
    when {
        inline != null -> {
            val target = layout.buildDirectory.file("signing/cycloptics.jks").get().asFile
            target.parentFile.mkdirs()
            target.writeBytes(Base64.getDecoder().decode(inline.trim()))
            target
        }
        explicit != null -> rootProject.file(explicit).takeIf { it.exists() }
        else -> null
    }
}
val hasSigningKey = signingStoreFile != null && signingStorePassword != null &&
    signingKeyAlias != null && signingKeyPassword != null

val abiList = (project.findProperty("cycloptics.abis") as String? ?: "arm64-v8a")
    .split(",", ";").map { it.trim() }.filter { it.isNotEmpty() }
val useVulkan = (project.findProperty("cycloptics.vulkan") as String? ?: "OFF").uppercase()
// ggml adds NO -march flag when GGML_NATIVE=OFF and this is unset, so the NDK
// default (baseline armv8-a) is used and every dotprod / fp16 / i8mm kernel is
// compiled out. That is a several-fold slowdown on modern phones. See
// docs/RESEARCH.md and CpuFeatures for the runtime guard this requires.
val armArch = (project.findProperty("cycloptics.armArch") as String? ?: "armv8.2-a+dotprod+fp16")

android {
    namespace = "org.cycloptics.app"
    compileSdk = 36
    ndkVersion = "28.2.13676358"

    defaultConfig {
        applicationId = "org.cycloptics.app"
        minSdk = 26
        targetSdk = 36
        versionCode = 18
        versionName = "1.0.0"

        ndk { abiFilters += abiList }

        buildConfigField("String", "LLAMA_CPP_PIN", "\"b12621\"")
        buildConfigField("String", "DJVULIBRE_PIN", "\"3.5.30\"")
        buildConfigField("String", "ONNX_VERSION", "\"${libs.versions.onnxruntime.get()}\"")
        buildConfigField("String", "LITERTLM_VERSION", "\"${libs.versions.litertlm.get()}\"")
        buildConfigField("String", "MARKWON_VERSION", "\"${libs.versions.markwon.get()}\"")
        buildConfigField("String", "KOTLIN_VERSION", "\"${libs.versions.kotlin.get()}\"")
        buildConfigField("String", "COMPOSE_BOM", "\"${libs.versions.composeBom.get()}\"")

        externalNativeBuild {
            cmake {
                arguments += listOf(
                    "-DANDROID_STL=c++_shared",
                    "-DCYCLOPTICS_VULKAN=$useVulkan",
                    "-DCYCLOPTICS_ARM_ARCH=$armArch",
                    "-DCYCLOPTICS_LLAMA_DIR=${rootProject.file("third_party/llama.cpp").absolutePath}",
                    "-DCYCLOPTICS_DJVU_DIR=${rootProject.file("third_party/djvulibre").absolutePath}",
                )
                cppFlags += listOf("-std=c++17", "-fexceptions", "-frtti")
            }
        }
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    signingConfigs {
        if (hasSigningKey) {
            create("cycloptics") {
                storeFile = signingStoreFile
                storePassword = signingStorePassword
                keyAlias = signingKeyAlias
                keyPassword = signingKeyPassword
                enableV1Signing = true
                enableV2Signing = true
                enableV3Signing = true
            }
        }
    }

    buildTypes {
        debug {
            isMinifyEnabled = false
            applicationIdSuffix = ".debug"
            versionNameSuffix = "-debug"
            if (hasSigningKey) signingConfig = signingConfigs.getByName("cycloptics")
        }
        release {
            isMinifyEnabled = true
            isShrinkResources = false
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            if (hasSigningKey) signingConfig = signingConfigs.getByName("cycloptics")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    packaging {
        jniLibs.useLegacyPackaging = false
        resources.excludes += setOf(
            "META-INF/DEPENDENCIES", "META-INF/LICENSE*", "META-INF/NOTICE*",
            "META-INF/*.kotlin_module", "DebugProbesKt.bin", "kotlin-tooling-metadata.json",
        )
    }

    lint {
        abortOnError = true
        checkReleaseBuilds = false
        disable += setOf("MissingTranslation", "ObsoleteLintCustomCheck")
    }

    dependenciesInfo {
        // Dependency metadata blocks are signed by Google's key; F-Droid strips them.
        includeInApk = false
        includeInBundle = false
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17)
    }
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.activity.compose)
    implementation(libs.androidx.lifecycle.viewmodel.compose)
    implementation(libs.androidx.lifecycle.runtime.compose)
    implementation(libs.androidx.documentfile)
    implementation(libs.androidx.exifinterface)
    implementation(libs.kotlinx.coroutines.android)

    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.compose.ui)
    implementation(libs.androidx.compose.ui.graphics)
    implementation(libs.androidx.compose.ui.tooling.preview)
    implementation(libs.androidx.compose.material3)
    implementation(libs.androidx.compose.material.icons.extended)
    debugImplementation(libs.androidx.compose.ui.tooling)

    // Layout stage. Maven Central is an F-Droid trusted source; telemetry is disabled
    // at runtime and the app holds no INTERNET permission. See docs/FDROID.md.
    implementation(libs.onnxruntime.android)
    implementation(libs.litertlm.android)

    // Markdown rendering: tables, strike-through, task lists, LaTeX.
    implementation(libs.markwon.core)
    implementation(libs.markwon.ext.tables)
    implementation(libs.markwon.ext.strikethrough)
    implementation(libs.markwon.ext.tasklist)
    implementation(libs.markwon.ext.latex)
    implementation(libs.markwon.inline.parser)

    testImplementation(libs.junit)
}
