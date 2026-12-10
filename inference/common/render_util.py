"""Rendering a prediction string to a canvas image.

Two things `crello_render.render` requires that are easy to miss:

  * the prediction is a STRING it regexes `{...}` out of, and draw order is order of appearance --
    the `order` field is dropped by the element schema. So z-order has to be imposed by sorting the
    string before handing it over, and re-imposed on the whole accumulated string every turn rather
    than once at the end.
  * `render_image` / `render_text` are indexed by the element's `index` field.

The predictor writes `order` as a rank WITHIN its group, restarting at 0 every turn; z between
groups is the turn sequence. So each turn's chunk is sorted on its own and the chunks are stacked in
the order they were predicted. The training data emits each group already ascending, which makes
this a no-op on a well-behaved model -- it is applied anyway so a model slip cannot invert z.
"""
from __future__ import annotations

_render = None
_reorder = None


def _lazy():
    global _render, _reorder
    if _render is None:
        from .crello_render import render, reorder_elements_by_order

        _render, _reorder = render, reorder_elements_by_order
    return _render, _reorder


def chunk(turn_output: str) -> str:
    """Wrap one turn's raw output in the markers the reorder helper splits on."""
    return f" ##### {turn_output} $$$$$ "


def render_prediction(accumulated: str, record):
    """PIL image of the whole design so far. Never raises -- a blank canvas beats a dead run."""
    from PIL import Image

    render, reorder = _lazy()
    try:
        ordered = reorder(accumulated)
    except Exception:
        ordered = accumulated
    try:
        return render(ordered, _element_root(record), record.render_image, record.render_text,
                      record.canvas_width, record.canvas_height)
    except Exception as exc:
        print(f"[render] {record.design_id}: {exc}")
        return Image.new("RGB", (record.canvas_width, record.canvas_height), "white")


def _element_root(record) -> str:
    """Where to read this record's artwork -- the record's own root wins over the crello corpus.

    The failure this guards against is silent: a design that names `ele_1.png` finds a file of
    that name under the crello root too, and it is a different picture.
    """
    from . import paths

    return getattr(record, "element_root", None) or paths.ELEMENT_ROOT
