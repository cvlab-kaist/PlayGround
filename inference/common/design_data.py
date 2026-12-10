"""Everything the three agents need about one design, assembled from the data package.

The one thing to be careful about is the asset path. An element's index is NOT its `ele_*.png`
number -- `ele_N` is crello's raw draw order, the index is the position in the curated element list.
For design 592d203395a7a863ddcd9df1 element 0 is `ele_1.png` and element 5 is `ele_13.png`. The
mapping lives in `render_image`, and using `ele_{index}.png` instead would feed the predictor the
wrong pictures and render the wrong bitmaps.

An element is an image element iff `render_text[i] == ""` -- that is the rule the training data
was built with.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field

from . import paths

_CANVAS_W = re.compile(r"width:?\s*(\d+)\s*px", re.IGNORECASE)
_CANVAS_H = re.compile(r"height:?\s*(\d+)\s*px", re.IGNORECASE)

NOT_PROVIDED = "Not provided."


@dataclass
class DesignRecord:
    design_id: str
    canvas_width: int
    canvas_height: int
    render_image: list[str]
    render_text: list[str]
    title: str
    intention: str
    intention_source: str
    reference_ids: list[str]
    reference_paths: list[str] = field(default_factory=list)
    # Where this record's artwork lives. None means the crello corpus; a run that supplies its own
    # assets (--layout-root) sets it, and `asset_path` follows it rather than the default root.
    element_root: str | None = None

    @property
    def element_ids(self) -> list[int]:
        return list(range(len(self.render_text)))

    @property
    def image_element_ids(self) -> list[int]:
        return [i for i, t in enumerate(self.render_text) if t == ""]

    def is_image(self, i: int) -> bool:
        return self.render_text[i] == ""

    def asset_path(self, i: int) -> str:
        return os.path.join(self.element_root or paths.ELEMENT_ROOT, self.render_image[i])

    def meta(self) -> dict:
        return {
            "design_id": self.design_id,
            "canvas": [self.canvas_width, self.canvas_height],
            "n_elements": len(self.render_text),
            "image_element_ids": self.image_element_ids,
            "render_text": self.render_text,
            "asset_paths": [self.asset_path(i) for i in self.element_ids],
            "title": self.title,
            "intention": self.intention,
            "intention_source": self.intention_source,
            "reference_ids": self.reference_ids,
            "reference_paths": self.reference_paths,
        }


def _canvas_from_conversation(entry: dict) -> tuple[int, int]:
    v = entry["conversations"][0]["value"]
    w, h = _CANVAS_W.search(v), _CANVAS_H.search(v)
    if not (w and h):
        raise ValueError(f"canvas size not found for {entry.get('id')}")
    return int(w.group(1)), int(h.group(1))


_META_CACHE: dict | None = None


def _load_metadata() -> dict:
    """`title` and `intention` per design.

    These come from the OpenCOLE metadata, NOT from crello's own `title` field, which is a
    different string ("Citation about green planet" where the planner was trained on
    "Go Green | We can help you").
    """
    global _META_CACHE
    if _META_CACHE is None:
        with open(paths.METADATA_JSON, encoding="utf-8") as fh:
            _META_CACHE = json.load(fh)["records"]
    return _META_CACHE


def load_references(path: str) -> dict[str, list[str]]:
    """{design_id: [reference design ids]} from a retrieval file.

    Two shapes are accepted: a plain `[{"design_id", "references"}]` list, and the retriever's
    `{"results": [{"design_id", "references", "scores"}], ...}` output. Only the ids are taken;
    the pictures are always loaded from REFERENCE_ROOT.

    Raises on an unrecognised shape or an empty result: returning {} would run every design with no
    references while the run printed that a file was applied.
    """
    data = json.load(open(path, encoding="utf-8"))
    rows = data["results"] if isinstance(data, dict) and "results" in data else data
    if not isinstance(rows, list):
        raise ValueError(f"{path}: expected a list of results, got {type(rows).__name__}")
    out: dict[str, list[str]] = {}
    for row in rows:
        if not (isinstance(row, dict) and "design_id" in row and "references" in row):
            raise ValueError(f"{path}: entries need design_id and references")
        out[row["design_id"].split("__")[0]] = list(row["references"])
    if not out:
        raise ValueError(f"{path}: no references found")
    return out


def reference_paths(ids: list[str]) -> list[str]:
    return [os.path.join(paths.REFERENCE_ROOT, r, "layer_4.png") for r in ids]


def cohort_ids(path: str) -> list[str]:
    """The design ids named by a cohort file, in the file's own order, de-duplicated.

    Accepts a `{"samples": [...]}` wrapper or a bare list, with entries keyed `sample_id` /
    `design_id` / `id`, or plain strings. Raises rather than returning [] on an unrecognised shape:
    a silently empty cohort would run the whole split.
    """
    data = json.load(open(path, encoding="utf-8"))
    rows = data.get("samples", data) if isinstance(data, dict) else data
    if not isinstance(rows, list):
        raise ValueError(f"{path}: expected a list of samples, got {type(rows).__name__}")

    out, seen = [], set()
    for row in rows:
        if isinstance(row, str):
            did = row
        elif isinstance(row, dict):
            key = next((k for k in ("sample_id", "design_id", "id") if row.get(k)), None)
            if key is None:
                raise ValueError(f"{path}: no sample_id/design_id/id in {sorted(row)[:6]}")
            did = row[key]
        else:
            raise ValueError(f"{path}: unexpected entry type {type(row).__name__}")
        did = str(did).split("__")[0]
        if did not in seen:
            seen.add(did)
            out.append(did)
    if not out:
        raise ValueError(f"{path}: no design ids found")
    return out


def records_from_layout_json(layout_root: str, asset_root: str, ids=None, *,
                             reference_json: str) -> dict[str, DesignRecord]:
    """Records built from a `<layout_root>/<design>/layout.json` tree instead of the test json.

    The layout file carries canvas size, title, intention, and an ordered element list of
    `{"type": "image", "asset": ...}` or `{"type": "text", "text": ...}`. Element order in that list
    IS the element index, the same contract `render_image`/`render_text` have everywhere else.
    Artwork comes from `<asset_root>/<design>/<asset>`.

    Text elements get a `render_image` entry that does not exist on purpose: the renderer opens a
    file for every element but only uses it for image elements.

    A layout.json without a title takes it from the metadata file when the design is listed there,
    because the planner was trained with one.
    """
    layout_root, asset_root = layout_root.rstrip("/"), asset_root.rstrip("/")
    refs = load_references(reference_json)
    meta = None
    wanted = set(ids) if ids else None
    out: dict[str, DesignRecord] = {}
    no_title: list[str] = []
    for did in sorted(os.listdir(layout_root)):
        if wanted is not None and did not in wanted:
            continue
        p = os.path.join(layout_root, did, "layout.json")
        if not os.path.exists(p):
            continue
        j = json.load(open(p, encoding="utf-8"))
        render_image, render_text = [], []
        for i, e in enumerate(j.get("elements") or []):
            if e.get("type") == "text":
                render_image.append(f"{did}/__text_{i}.png")     # never opened; see docstring
                render_text.append(e.get("text") or "")
            else:
                render_image.append(f"{did}/{e.get('asset')}")
                render_text.append("")
        rids = refs.get(did, [])
        title = (j.get("title") or "").strip()
        if not title:
            if meta is None:
                meta = _load_metadata() if os.path.exists(paths.METADATA_JSON) else {}
            title = ((meta.get(did) or {}).get("title") or "").strip()
            if not title:
                no_title.append(did)
        out[did] = DesignRecord(
            design_id=did,
            canvas_width=int(j["canvas_width"]), canvas_height=int(j["canvas_height"]),
            render_image=render_image, render_text=render_text,
            title=title,
            intention=(j.get("intention") or "").strip() or NOT_PROVIDED,
            intention_source="layout.json" if (j.get("intention") or "").strip() else "missing",
            reference_ids=rids,
            reference_paths=reference_paths(rids),
            element_root=asset_root)
    if no_title:
        print(f"[layout] {len(no_title)} design(s) without a title: {no_title[:5]}")
    return out


def load_records(ids: list[str] | None = None, *, reference_json: str) -> dict[str, DesignRecord]:
    """Test designs in the order of the test json (iteration order is what --start/--first-n cut)."""
    curated = json.load(open(paths.TEST_JSON, encoding="utf-8"))
    refs = load_references(reference_json)
    meta = _load_metadata()

    wanted = set(ids) if ids else None
    out: dict[str, DesignRecord] = {}
    for entry in curated:
        did = entry["id"].split("__")[0]
        if wanted is not None and did not in wanted:
            continue
        w, h = _canvas_from_conversation(entry)
        m = meta.get(did) or {}
        if m.get("intention"):
            intention, source = m["intention"], "design_metadata"
        else:
            intention, source = NOT_PROVIDED, "default"
        rids = list(refs.get(did, []))
        out[did] = DesignRecord(
            design_id=did,
            canvas_width=w,
            canvas_height=h,
            render_image=list(entry["render_image"]),
            render_text=list(entry["render_text"]),
            title=m.get("title") or "",
            intention=intention,
            intention_source=source,
            reference_ids=rids,
            reference_paths=reference_paths(rids),
        )
    if wanted:
        for did in wanted - set(out):
            print(f"[design_data] {did} not in {paths.TEST_JSON}")
    return out
