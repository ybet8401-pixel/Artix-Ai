package com.artix.studio.ai

import android.util.Log
import com.artix.studio.data.schema.ActionCommand
import com.artix.studio.data.schema.ActionType
import com.artix.studio.data.schema.DesignDocument
import com.artix.studio.data.schema.DesignPreset
import com.artix.studio.data.schema.LayerType
import com.artix.studio.data.schema.StyleProfile
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.Message
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import kotlinx.serialization.json.Json
import java.io.File

/**
 * Runs Qwen3-0.6B INT4 (.litertlm) via Google LiteRT-LM 0.20.1 for:
 * 1) Conversational design editing -> deterministic Action JSON (UPDATE_LAYER, DELETE_LAYER, etc.)
 * 2) Design prompt synthesis -> structured image generation prompt + typography plan.
 */
class QwenPlannerEngine(
    private val modelFile: File,
    private val cacheDir: File? = null
) : ManagedAiEngine {

    override val modelId: ModelId = ModelId.QWEN3_0_6B_INT4
    override var isLoaded: Boolean = false
        private set

    private var engine: Engine? = null
    private val json = Json { ignoreUnknownKeys = true; isLenient = true }

    override suspend fun load(): Result<Unit> = withContext(Dispatchers.IO) {
        runCatching {
            require(modelFile.exists() && modelFile.length() > 0L) {
                "Qwen3 LiteRT-LM file missing: ${modelFile.absolutePath}"
            }
            val config = EngineConfig(
                modelPath = modelFile.absolutePath,
                backend = Backend.CPU(),
                maxNumTokens = 1024,
                cacheDir = cacheDir?.absolutePath
            )
            val created = Engine(config)
            created.initialize()
            engine = created
            isLoaded = true
            Log.i(TAG, "LiteRT-LM initialized cleanly: ${modelFile.name} (${modelFile.length()} bytes)")
        }
    }

    override suspend fun unload() = withContext(Dispatchers.IO) {
        runCatching { engine?.close() }
        engine = null
        isLoaded = false
    }

    private fun extractMessageText(message: Message): String {
        val textParts = message.contents.contents
            .filterIsInstance<Content.Text>()
            .joinToString("") { it.text }
            .trim()
        return textParts.ifEmpty { message.toString().trim() }
    }

    suspend fun runSelfTest(): Result<String> = withContext(Dispatchers.IO) {
        runCatching {
            if (!isLoaded) load().getOrThrow()
            val activeEngine = engine ?: error("LiteRT-LM Engine not initialized")
            val reply = activeEngine.createConversation(ConversationConfig()).use { conversation ->
                conversation.sendMessage(Message.user("Reply with exactly: ARTIX_OK"))
            }
            val output = extractMessageText(reply)
            require(output.isNotEmpty()) { "Empty LiteRT-LM inference response" }
            Log.i(TAG, "Qwen3 self-test output length=${output.length}")
            "Qwen3 LiteRT-LM verified (response chars=${output.length})"
        }
    }

    suspend fun synthesizeVisualPrompt(
        userDescription: String,
        preset: DesignPreset,
        styleProfile: StyleProfile?
    ): Result<String> = withContext(Dispatchers.IO) {
        runCatching {
            if (!isLoaded) load().getOrThrow()
            val activeEngine = engine ?: error("LiteRT-LM Engine not initialized")
            val styleHint = styleProfile?.lightingPromptHint ?: "clean studio lighting, balanced editorial composition"
            val prompt = """
                You are ARTIX AI visual art director.
                Convert the user request into a concise English visual background prompt (NO text inside the image, <= 45 words) for ${preset.label}.
                User description: "$userDescription"
                Style cue: "$styleHint"
                Output ONLY the prompt line.
            """.trimIndent()

            val reply = activeEngine.createConversation(ConversationConfig()).use { conversation ->
                conversation.sendMessage(Message.user(prompt))
            }
            extractMessageText(reply).ifBlank { "$userDescription, $styleHint, no text, clean graphic background" }
        }
    }

    suspend fun planEditAction(
        userCommand: String,
        document: DesignDocument,
        selectedLayerId: String?
    ): Result<ActionCommand> = withContext(Dispatchers.IO) {
        runCatching {
            if (!isLoaded) load().getOrThrow()
            val activeEngine = engine ?: error("LiteRT-LM Engine not initialized")
            val layerSummary = document.layers.joinToString("\n") { l ->
                "- id=${l.id}, type=${l.type.name}, name=${l.name}, x=${l.x}, y=${l.y}, w=${l.width}, h=${l.height}, text=${l.textContent ?: ""}"
            }

            val instruction = """
                Convert this design edit instruction into ONE JSON object matching:
                {"action":"UPDATE_LAYER|DELETE_LAYER|REGENERATE_LAYER","layer_id":"...","property":"scale|width|height|x|y|color|text|opacity|professional_polish","old_value":"...","new_value":"..."}
                Selected layer id: ${selectedLayerId ?: "none"}
                Layers:
                $layerSummary
                User command: "$userCommand"
                Return ONLY valid JSON.
            """.trimIndent()

            val reply = activeEngine.createConversation(ConversationConfig()).use { conversation ->
                conversation.sendMessage(Message.user(instruction))
            }

            val raw = extractMessageText(reply)
            val start = raw.indexOf('{')
            val end = raw.lastIndexOf('}')
            if (start >= 0 && end > start) {
                runCatching {
                    json.decodeFromString(ActionCommand.serializer(), raw.substring(start, end + 1))
                }.getOrNull()
            } else {
                null
            } ?: fallbackDeterministicAction(userCommand, document, selectedLayerId)
        }
    }

    private fun fallbackDeterministicAction(
        cmd: String,
        document: DesignDocument,
        selectedLayerId: String?
    ): ActionCommand {
        val lower = cmd.lowercase()
        val logoLayer = document.layers.firstOrNull { it.type == LayerType.LOGO }
        val bgLayer = document.layers.firstOrNull { it.type == LayerType.BACKGROUND }
        val textLayer = document.layers.firstOrNull { it.type == LayerType.TEXT }
        val targetId = selectedLayerId ?: logoLayer?.id ?: textLayer?.id ?: bgLayer?.id ?: ""

        return when {
            lower.contains("احذف") || lower.contains("delete") || lower.contains("remove") ->
                ActionCommand(ActionType.DELETE_LAYER, targetId, "visible", "true", "false")
            lower.contains("كبّر الشعار") || lower.contains("enlarge logo") || lower.contains("bigger logo") -> {
                val target = logoLayer ?: document.layers.first { it.id == targetId }
                ActionCommand(
                    ActionType.UPDATE_LAYER,
                    target.id,
                    "size",
                    "${target.width}x${target.height}",
                    "${(target.width * 1.25f).toInt()}x${(target.height * 1.25f).toInt()}"
                )
            }
            lower.contains("زرقاء") || lower.contains("blue") -> {
                val target = bgLayer ?: document.layers.first { it.id == targetId }
                ActionCommand(ActionType.UPDATE_LAYER, target.id, "color", target.fillColorHex ?: "#0F172A", "#1D4ED8")
            }
            lower.contains("يمين") || lower.contains("right") -> {
                val target = document.layers.firstOrNull { it.type == LayerType.IMAGE } ?: document.layers.first { it.id == targetId }
                ActionCommand(ActionType.UPDATE_LAYER, target.id, "x", target.x.toString(), (target.x + 80f).toString())
            }
            else -> ActionCommand(ActionType.UPDATE_LAYER, targetId, "professional_polish", "standard", "enhanced")
        }
    }

    companion object {
        private const val TAG = "ArtixQwen3"
    }
}
