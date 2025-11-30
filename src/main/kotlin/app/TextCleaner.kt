package app

object TextCleaner {
    private val multipleSpaces = Regex("[ \t]+")
    private val trailingHyphen = Regex("(\\p{L})-\\s*\\n\\s*(\\p{L})")
    private val controlChars = Regex("[\\u0000-\\u001F&&[^\\n\\r\\t]]")
    private val repeatedBlankLines = Regex("\\n{3,}")

    fun clean(input: String): String {
        var text = input
            .replace("\r\n", "\n")
            .replace("\r", "\n")

        text = text.replace(controlChars, " ")

        while (true) {
            val newText = text.replace(trailingHyphen, "$1$2")
            if (newText == text) break
            text = newText
        }

        text = text.replace(multipleSpaces, " ")
        text = text.replace(repeatedBlankLines, "\n\n")

        return text.trim()
    }
}
