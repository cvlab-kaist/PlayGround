# Modified from CyberAgentAILab/OpenCOLE (Apache-2.0), as vendored by microsoft/elem2design.
# See THIRD_PARTY_NOTICES.md for the changes.
import skia
import huggingface_hub
from opencole.renderer.fonts import FontManager


font_manager = FontManager(
    huggingface_hub.hf_hub_download(
        repo_id="cyberagent/opencole",
        filename="resources/fonts.pickle",
        repo_type="dataset",
    )
)


def text_width(text, font, size, letter_spacing, capitalize):
    text = text.upper() if capitalize else text
    text = text.strip("\n")

    ttf_data = font_manager.lookup(font)
    typeface = skia.Typeface.MakeFromData(ttf_data)
    font = skia.Font(typeface, int(size))
    glyphs = font.textToGlyphs(text)

    total_width = sum(font.getWidths(glyphs))
    total_width += letter_spacing * max(0, len(glyphs) - 1)
    return total_width


def wrap_text_to_fit_box(w, text, font, size, letter_spacing, capitalize = False):    
    words = text.split()  # Split text into words
    lines = []
    current_line = []
    current_width = 0

    for word in words:
        word_width = text_width(word, font, size, letter_spacing, capitalize)
        if current_width + word_width <= w:  # Word fits in the current line
            current_line.append(word)
            current_width += word_width + text_width(" ", font, size, letter_spacing, capitalize)  # Add word and a space
        else:  # Start a new line
            lines.append(" ".join(current_line))
            current_line = [word]
            current_width = word_width + text_width(" ", font, size, letter_spacing, capitalize)  # Start with the current word

    if current_line:  # Add the last line
        lines.append(" ".join(current_line))

    return "\n".join(lines)


# --------------------------------------------------------------------------- wrap to box (fixed)
_METRIC_CACHE: dict = {}


def _text_width(text, font, size, letter_spacing, capitalize):
    """Advance width of `text`, matching text_utils.make_text_blob exactly (cached)."""
    key = (text, font, int(size), letter_spacing, bool(capitalize))
    if key not in _METRIC_CACHE:
        t = text.upper() if capitalize else text
        ttf = font_manager.lookup(font)
        f = skia.Font(skia.Typeface.MakeFromData(ttf), int(size))
        glyphs = f.textToGlyphs(t)
        _METRIC_CACHE[key] = sum(f.getWidths(glyphs)) + letter_spacing * max(0, len(glyphs) - 1)
    return _METRIC_CACHE[key]


def wrap_to_box(text, width, font, size, letter_spacing=0.0, capitalize=False):
    """Greedy word-wrap `text` to `width` px, the way a layout tool would.

    Differs from `wrap_text_to_fit_box` above in two ways that matter:

      * every explicit "\\n" is preserved and each line is wrapped independently, so a designer's
        own line breaks survive (the older helper is used on text whose newlines were flattened
        to spaces first, which destroys "GO\\nGREEN");
      * a first word wider than the box does not emit a leading empty line -- it overflows on its
        own line, like CSS. The older helper starts with `lines.append("")`, pushing the text down.

    Widths come from the same skia metrics the renderer draws with (including font substitution),
    so the wrap points match what is actually rendered.
    """
    if not text:
        return text
    space = _text_width(" ", font, size, letter_spacing, capitalize)
    out = []
    for line in text.split("\n"):
        words = line.split()
        if not words:
            out.append("")
            continue
        cur, cur_w, wrapped = [], 0.0, []
        for word in words:
            w = _text_width(word, font, size, letter_spacing, capitalize)
            if cur and cur_w + w > width:
                wrapped.append(" ".join(cur))
                cur, cur_w = [word], w + space
            else:
                cur.append(word)
                cur_w += w + space
        if cur:
            wrapped.append(" ".join(cur))
        out.append("\n".join(wrapped))
    return "\n".join(out)
