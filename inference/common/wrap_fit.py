"""Catch the text elements whose predicted box is too narrow, and widen them.

THE TWO QUESTIONS

  1. Did wrapping change the line count?  Exactly computable -- the text is an INPUT to the
     predictor, so wrap it at the predicted width and compare with the newlines it already had.
     No ground truth, no heuristic.

  2. Were those extra lines wanted?  Question 1 cannot say, and it is the one that matters: a
     one-line string a designer means to flow across three lines wraps CORRECTLY. The predicted
     height decides it.

         ratio = (ink height after wrapping at the predicted width) / (predicted height)

     A model that meant the text to wrap gave it a box tall enough (ratio <= 1). One that meant a
     single line gave it a short box, which wrapping overflows.

THE THRESHOLD IS CALIBRATED, NOT GUESSED

The curated training data sets every text height to cover the wrapped ink, so its ratios say what a
coherent element looks like. Measured over 1501 GT text elements:

    min 0.533   p50 0.946   p90 0.987   p99 0.995   max 0.998

It never reaches 1.0 -- it cannot, since height is ceil(ink) + 2. So at inference **any ratio above
1.0 is outside the training distribution**. DEFAULT_THRESHOLD leaves headroom above that for
prediction noise: correct elements in a real run reach about 1.06, damaged ones 1.5-2.

(1.8% of GT elements do have wrap change their line count, and their heights already cover it --
that is the "intended wrap" case, and it is why question 2 exists.)

WIDENING RATHER THAN TURNING WRAP OFF

Flagged widths are typically only 5-8% short. Widening keeps wrap on (matching how the model was
trained), keeps the text inside its own box, and corrects the field that was actually wrong.
Rendering the element unwrapped instead would honour its line structure but overhang the box,
because opencole does not clip.
"""
from __future__ import annotations

import math

DEFAULT_THRESHOLD = 1.15
EXTRA_PX = 4                       # a little slack so the widened box is not flush with the ink

_TOOLS = None


def _tools():
    """Imported lazily: opencole loads its fonts on first use."""
    global _TOOLS
    if _TOOLS is None:
        import skia

        from opencole.renderer import text_utils
        from opencole.renderer.auto_line import _text_width, wrap_to_box
        from opencole.renderer.schema import TextElement

        from .crello_render import renderer as _R

        _TOOLS = (skia, text_utils, wrap_to_box, TextElement, _R.font_manager, {}, _text_width)
    return _TOOLS


def needed_width(el: dict, text: str) -> float:
    """How wide the box must be for wrap-to-fit to leave the text alone.

    Measured with `auto_line._text_width`, the SAME function `wrap_to_box` decides with. The ink
    bounds are narrower -- they exclude side bearings and the trailing advance -- so widening to
    the ink width leaves the wrap exactly where it was.
    """
    _skia, _tu, _wrap, _TE, _fm, _f, text_width = _tools()
    fam = str(el["font"])
    size = float(el["font_size"])
    ls = float(el.get("letter_spacing") or 0.0)
    cap = str(el.get("capitalize", "false")).lower() == "true"
    return max((text_width(line, fam, size, ls, cap)
                for line in text.split("\n") if line.strip()), default=0.0)


def _ink(el: dict, text: str, do_wrap: bool):
    """(ink width, ink height) relative to the element's top-left, or None if nothing is drawn."""
    skia, text_utils, wrap_to_box, TextElement, fm, faces, _tw = _tools()
    t = text
    if do_wrap and t.strip():
        t = wrap_to_box(t, float(el["width"]), str(el["font"]), float(el["font_size"]),
                        float(el.get("letter_spacing") or 0.0),
                        str(el.get("capitalize", "false")).lower() == "true")
    if not t.strip():
        return None

    lines, idx = [], 0
    for ch in t:
        if ch == "\n":
            idx += 1
        lines.append(idx)
    e = TextElement(
        uuid="", type="textElement", width=float(el["width"]), height=float(el["height"]),
        text=t, fontSize=float(el["font_size"]), font=str(el["font"]),
        lineHeight=float(el.get("line_height") or 1.0),
        textAlign=str(el.get("text_align") or "left"),
        capitalize=str(el.get("capitalize", "false")).lower() == "true",
        letterSpacing=float(el.get("letter_spacing") or 0.0), opacity=1.0,
        boldMap=text_utils.generate_map([False] * len(t)),
        italicMap=text_utils.generate_map([False] * len(t)),
        colorMap=text_utils.generate_map(["#000000"] * len(t)),
        lineMap=text_utils.generate_map(lines))

    x0, x1, y1 = 1e18, -1e18, -1e18
    for li, line in enumerate(text_utils.make_text_spans(e)):
        y = li * e.fontSize * (e.lineHeight or 1.0)
        blobs = [text_utils.make_text_blob(e, s, fm) for s in line]
        x = text_utils.get_textalign_offset(e.textAlign, e.width, blobs)
        for span, b in zip(line, blobs):
            s = (span.text.upper() if e.capitalize else span.text).strip("\n")
            if not s:
                x += b.width
                continue
            key = (e.font, span.style.bold, span.style.italic)
            if key not in faces:
                faces[key] = skia.Typeface.MakeFromData(fm.lookup(
                    e.font, "bold" if span.style.bold else "regular",
                    "bolditalic" if span.style.bold and span.style.italic
                    else "bold" if span.style.bold
                    else "italic" if span.style.italic else "regular"))
            font = skia.Font(faces[key], int(e.fontSize))
            glyphs = font.textToGlyphs(s)
            if not glyphs:
                x += b.width
                continue
            pos = [xp + e.letterSpacing * i for i, xp in enumerate(font.getXPos(glyphs))]
            by = y - b.metrics.fAscent
            for g, p in zip(font.getBounds(glyphs), pos):
                if not g.isEmpty():
                    x0 = min(x0, x + p + g.left())
                    x1 = max(x1, x + p + g.right())
                    y1 = max(y1, by + g.bottom())
            x += b.width
    if x1 < x0:
        return None
    return x1 - x0, y1


def analyse(el: dict, text: str, threshold: float = DEFAULT_THRESHOLD) -> dict | None:
    """What wrapping does to this element, and how wide it would have to be to stop. None if N/A."""
    _skia, _tu, wrap_to_box, _TE, _fm, _f, text_width = _tools()
    if not text.strip() or "font_size" not in el or "width" not in el or "height" not in el:
        return None
    try:
        rotated = float(el.get("angle") or 0) != 0
    except (TypeError, ValueError):     # a malformed draw, e.g. "angle": [359]
        return None
    if rotated:
        return None                     # rotation moves the ink; the ratio would not mean this
    try:
        wrapped = wrap_to_box(text, float(el["width"]), str(el["font"]), float(el["font_size"]),
                              float(el.get("letter_spacing") or 0.0),
                              str(el.get("capitalize", "false")).lower() == "true")
        w = _ink(el, text, do_wrap=True)
        need = needed_width(el, text)
    except Exception:
        return None
    if w is None:
        return None
    ratio = w[1] / max(float(el["height"]), 1.0)
    changed = wrapped.count("\n") > text.count("\n")
    return {
        "index": el.get("index"),
        "ratio": round(ratio, 3),
        "wrap_changed_lines": changed,
        "flagged": bool(changed and ratio > threshold),
        "width": el["width"],
        "suggested_width": int(math.ceil(need)) + EXTRA_PX,
    }


def widen(candidate, target_ids, record, *, threshold: float = DEFAULT_THRESHOLD,
          canvas_width: int | None = None) -> list[dict]:
    """Widen the flagged text elements of `candidate` in place. Returns what was changed.

    Only widens -- never narrows, never moves. A box that would run off the canvas is widened as
    far as it can go and left flagged, since clipping it at the edge is the lesser evil and the
    log says it happened.
    """
    changes = []
    for el in candidate.elements:
        i = el.get("index")
        if i is None or i >= len(record.render_text):
            continue
        text = record.render_text[i]
        if not text.strip():
            continue
        info = analyse(el, text, threshold)
        if not info or not info["flagged"]:
            continue
        want = info["suggested_width"]
        if want <= el["width"]:
            continue
        capped = False
        if canvas_width is not None and el["left"] + want > canvas_width:
            want = max(el["width"], canvas_width - el["left"])
            capped = True
        if want <= el["width"]:
            continue
        el["width"] = want
        # Verify rather than assume: widening is only correct if the wrap it was meant to stop is
        # actually gone. `needed_width` and `wrap_to_box` measure the same way, so this should
        # always hold -- it did not when the width came from ink bounds instead, and nothing in
        # the pipeline would have noticed.
        after = analyse(el, text, threshold)
        changes.append({
            **info, "new_width": want, "capped_at_canvas": capped,
            "ratio_after": after["ratio"] if after else None,
            "wrap_changed_after": after["wrap_changed_lines"] if after else None,
            "resolved": bool(after and not after["flagged"]),
        })
    if changes:
        candidate.rebuild()
    return changes
