"""Compare training data rebuilt by build_sft_data.py with a reference copy, row by row.

    python data_construction/build_sft_data.py --data-root /tmp/rebuilt      # with annotations/ etc.
    python data_construction/verify_sft_data.py --built /tmp/rebuilt --reference $PLAYGROUND_DATA

For each of planner / predictor / retrieval-agent it counts the rows whose image list, user turns
and assistant turns are identical, and prints the first difference it meets; for the retrieval pool
it counts identical records. The user turns are built by the inference prompt functions, so a
match here means inference asks the models exactly what they were trained on.
"""
from __future__ import annotations

import argparse
import collections
import difflib
import json
import os


def _first_diff(a: str, b: str) -> list[str]:
    return [l for l in difflib.unified_diff(a.splitlines(), b.splitlines(), lineterm="")
            if l[:1] in "+-" and l[:3] not in ("+++", "---")][:4]


def compare(name: str, built: str, ref: str) -> None:
    new = {r["id"]: r for r in json.load(open(built, encoding="utf-8"))}
    stats, shown = collections.Counter(), False
    rows = json.load(open(ref, encoding="utf-8"))
    for o in rows:
        n = new.get(o["id"])
        if n is None:
            stats["missing"] += 1
            continue
        oc, nc = o["conversations"], n["conversations"]
        same = {"images": o["image"] == n["image"], "user": len(oc) == len(nc) and all(
            a["value"] == b["value"] for a, b in zip(oc[0::2], nc[0::2])),
            "assistant": len(oc) == len(nc) and all(
            a["value"] == b["value"] for a, b in zip(oc[1::2], nc[1::2]))}
        for k, v in same.items():
            stats[f"{k} identical"] += v
        stats["rows identical"] += all(same.values())
        if not all(same.values()) and not shown:
            shown = True
            for a, b in zip(oc, nc):
                if a["value"] != b["value"]:
                    print(f"  {name} {o['id']} first difference: {_first_diff(a['value'], b['value'])}")
                    break
    print(f"{name}: {len(rows)} rows, " + ", ".join(f"{k} {v}" for k, v in sorted(stats.items())))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--built", required=True, help="data root written by build_sft_data.py")
    ap.add_argument("--reference", required=True, help="data root holding the reference copy")
    a = ap.parse_args()
    for name in ("planner", "predictor", "retrieval_agent"):
        compare(name, os.path.join(a.built, "sft", f"{name}_train.json"),
                os.path.join(a.reference, "sft", f"{name}_train.json"))
    new = {r["design_id"]: r for r in json.load(open(os.path.join(
        a.built, "retrieval", "retrieval_pool_train.json")))}
    ref = json.load(open(os.path.join(a.reference, "retrieval", "retrieval_pool_train.json")))
    same = sum(json.dumps(new.get(r["design_id"]), sort_keys=True) == json.dumps(r, sort_keys=True)
               for r in ref)
    print(f"retrieval pool: {same}/{len(ref)} records identical")


if __name__ == "__main__":
    main()
