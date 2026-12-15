package com.artix.studio.data

import android.content.Context
import androidx.datastore.preferences.core.booleanPreferencesKey
import androidx.datastore.preferences.core.edit
import androidx.datastore.preferences.core.stringPreferencesKey
import androidx.datastore.preferences.preferencesDataStore
import com.artix.studio.ai.OperatingMode
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.map

private val Context.artixDataStore by preferencesDataStore(name = "artix_settings")

enum class AppLanguage(val code: String, val label: String, val isRtl: Boolean) {
    ARABIC("ar", "العربية", true),
    ENGLISH("en", "English", false),
    FRENCH("fr", "Français", false)
}

data class UserSettings(
    val language: AppLanguage = AppLanguage.ARABIC,
    val operatingModeOverride: OperatingMode? = null,
    val modelsOnboardingCompleted: Boolean = false
)

class SettingsDataStore(private val context: Context) {
    private object Keys {
        val LANGUAGE = stringPreferencesKey("language")
        val OPERATING_MODE = stringPreferencesKey("operating_mode")
        val ONBOARDING_DONE = booleanPreferencesKey("models_onboarding_completed")
    }

    val settingsFlow: Flow<UserSettings> = context.artixDataStore.data.map { prefs ->
        val lang = AppLanguage.entries.firstOrNull { it.code == prefs[Keys.LANGUAGE] } ?: AppLanguage.ARABIC
        val mode = prefs[Keys.OPERATING_MODE]?.let { name ->
            OperatingMode.entries.firstOrNull { it.name == name }
        }
        UserSettings(
            language = lang,
            operatingModeOverride = mode,
            modelsOnboardingCompleted = prefs[Keys.ONBOARDING_DONE] ?: false
        )
    }

    suspend fun setLanguage(language: AppLanguage) {
        context.artixDataStore.edit { it[Keys.LANGUAGE] = language.code }
    }

    suspend fun setOperatingModeOverride(mode: OperatingMode?) {
        context.artixDataStore.edit { prefs ->
            if (mode == null) prefs.remove(Keys.OPERATING_MODE) else prefs[Keys.OPERATING_MODE] = mode.name
        }
    }

    suspend fun setOnboardingCompleted(completed: Boolean) {
        context.artixDataStore.edit { it[Keys.ONBOARDING_DONE] = completed }
    }
}
