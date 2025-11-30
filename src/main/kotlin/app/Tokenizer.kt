package app

import com.knuddels.jtokkit.Encodings
import com.knuddels.jtokkit.api.Encoding
import com.knuddels.jtokkit.api.EncodingType

object Tokenizer {
    private val encoding: Encoding = Encodings.newDefaultEncodingRegistry()
        .getEncoding(EncodingType.CL100K_BASE)

    fun countTokens(text: String): Int {
        if (text.isBlank()) return 0
        return encoding.countTokens(text)
    }
}
