package app

import java.io.IOException

object OllamaServerManager {
    @Volatile
    private var process: Process? = null

    fun isRunning(): Boolean = process?.isAlive == true

    @Synchronized
    fun start(): Boolean {
        if (isRunning()) return false
        try {
            val builder = ProcessBuilder("ollama", "serve")
            builder.redirectErrorStream(true)
            process = builder.start()
            return true
        } catch (ex: IOException) {
            throw IllegalStateException("Не удалось запустить 'ollama serve': ${ex.message}", ex)
        }
    }

}
