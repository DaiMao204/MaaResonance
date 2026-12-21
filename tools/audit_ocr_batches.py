"""Inventory OCR batches without running OCR or connecting to a device.

    python -B tools/audit_ocr_batches.py
    python -B tools/audit_ocr_batches.py --native-nodes DIR --out report.json

DIR contains one Resource.get_node_data export per controller, e.g. ADB-nodes.json.
Model the collector in MaaFramework v5.12.1 Task/PipelineTask.cpp, including
And/Or sub-recognitions. A mixed list is an inspection target, not proof that
an OCR box intersects an edge. This counts lists, not runtime hits. It does not
simulate hit budgets, arbitrary runtime overrides or combinations of options.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import json
from pathlib import Path
import re


SCREEN = (0, 0, 1280, 720)
METHODS = {"run_recognition", "run_recognition_direct", "post_recognition",
           "run_task", "post_task", "override_next", "override_pipeline"}


def read(path):
    return json.loads(path.read_text("utf-8-sig"))


def recognition(node):
    entry = node.get("recognition", node)
    if isinstance(entry, str):
        return entry, node
    return entry.get("type", "DirectHit"), entry.get("param", entry)


def roi(params):
    box = params.get("roi", [0, 0, 0, 0])
    if not isinstance(box, list) or len(box) != 4 or any(params.get("roi_offset", [])):
        return None
    if not all(isinstance(v, int) and v >= 0 for v in box):
        return None
    x, y, w, h = box
    return (x, y, w or SCREEN[2] - x, h or SCREEN[3] - y)


def classify(boxes):
    if None in boxes:
        return "unresolved"
    if len(boxes) == 1:
        return "same"
    if SCREEN in boxes:
        return "screen_and_region"
    for a in boxes:
        for b in boxes:
            if a != b and all(max(a[i], b[i]) < min(a[i] + a[i+2], b[i] + b[i+2]) for i in (0, 1)):
                return "regions_overlap"
    return "regions_disjoint"


def leaves(graph, name, node, parents=()):
    if name in parents:
        raise ValueError(f"Recursive recognition: {parents}, {name}")
    kind, params = recognition(node)
    if kind == "OCR":
        yield name, params, parents
    elif kind in ("And", "Or"):
        for sub in params["all_of" if kind == "And" else "any_of"]:
            if isinstance(sub, str):
                yield from leaves(graph, sub, graph[sub], parents + (name,))
            else:
                child = sub.get("sub_name") or recognition(sub)[0]
                yield from leaves(graph, child, sub, parents + (name,))


def batch(graph, edge, include_disabled):
    # The collector sees the *entire* candidate list before matching anything.
    seen = {}
    model = None
    for ref in edge if isinstance(edge, list) else [edge]:
        name = re.sub(r"^(?:\[[^]]+\])+", "", ref) if isinstance(ref, str) else ref["name"]
        node = graph[name]
        if not include_disabled and not node.get("enabled", True):
            continue
        for label, params, parents in leaves(graph, name, node):
            target = params.get("roi")
            if isinstance(target, str) and target in seen:
                continue
            if params.get("only_rec") or params.get("color_filter"):
                continue
            if model is None:
                model = params.get("model", "")
            if params.get("model", "") == model:
                seen.setdefault(label, dict(name=label, parents=parents, roi=roi(params)))
    return list(seen.values())


def inspect_graph(graph, include_disabled=False):
    groups = []
    for parent in sorted(graph):
        for field in ("next", "on_error"):
            entries = batch(graph, graph[parent].get(field, []), include_disabled)
            if len(entries) > 1:
                groups.append(dict(parent=parent, field=field, ocr=entries,
                                   kind=classify({r["roi"] for r in entries})))
    return groups


def overrides(obj, path):
    if isinstance(obj, dict):
        if "pipeline_override" in obj:
            yield path, obj["pipeline_override"]
        for key, child in obj.items():
            yield from overrides(child, f"{path}/{key}")
    elif isinstance(obj, list):
        for index, child in enumerate(obj):
            yield from overrides(child, f"{path}/{index}")


def review(graph, patches):
    groups = inspect_graph(graph)
    enabled = inspect_graph(graph, include_disabled=True)
    unsupported, variants = [], []
    for path, patch in patches:
        for parent, change in patch.items():
            for field in ("next", "on_error"):
                if change.get(field):
                    entries = batch(graph, change[field], include_disabled=True)
                    if len(entries) > 1:
                        variants.append(dict(parent=parent, field=field, option=path, ocr=entries,
                                             kind=classify({r["roi"] for r in entries})))
            # Trade tasks repeat two TemplateMatch declarations with the same type.
            extra = set(change) - {"next", "on_error", "enabled", "attach", "action",
                                   "custom_action_param", "custom_recognition_param"}
            if parent in graph and recognition(change)[0] == recognition(graph[parent])[0] == "TemplateMatch":
                extra -= {"recognition", "template", "threshold"}
            if extra:
                unsupported.append(dict(option=path, parent=parent, fields=sorted(extra)))
    names = sorted({r["name"] for g in enabled + variants if g["kind"] != "same"
                    for r in g["ocr"] if r["roi"] != SCREEN})
    return dict(nodes=len(graph), groups=groups, counts=Counter(g["kind"] for g in groups),
                all_enabled=enabled if enabled != groups else [], option_groups=variants,
                region_nodes=names, unsupported_overrides=unsupported)


def python_calls(root):
    """Inventory single-node probes separately. They do not form sibling batches."""
    calls, specs = [], []
    for folder in ("agent", "maa_resonance"):
        for file in sorted((root/folder).rglob("*.py")):
            path = file.relative_to(root).as_posix()
            for node in ast.walk(ast.parse(file.read_text("utf-8-sig"))):
                if isinstance(node, ast.Call):
                    attr = getattr(node.func, "attr", None)
                    indirect = getattr(node.func, "id", "") == "getattr" and len(node.args) > 1
                    if indirect:
                        attr = getattr(node.args[1], "value", None)
                    if attr in METHODS:
                        calls.append(dict(file=path, line=node.lineno, method=attr, indirect=indirect))
                elif isinstance(node, ast.Dict):
                    pairs = {k.value: v for k, v in zip(node.keys, node.values) if isinstance(k, ast.Constant)}
                    if any(getattr(pairs.get(k), "value", None) == "OCR" for k in ("recognition", "type")):
                        specs.append(dict(file=path, line=node.lineno,
                                          roi=ast.unparse(pairs["roi"]) if "roi" in pairs else None))
    return dict(calls=calls, ocr_specs=specs)


def audit(root, native_nodes=None):
    assets = root/"assets"
    interface = read(assets/"interface.json")
    patches = list(overrides(interface, "interface"))
    for name in interface.get("import", []):
        patches.extend(overrides(read(assets/name), name))
    if len(interface["resource"]) != 1:
        raise ValueError("Review resource selection before auditing more than one resource set")
    controllers = {}
    for control in interface["controller"]:
        mode = control["name"]
        graph, sources = {}, {}
        for bundle in interface["resource"][0]["path"] + control.get("attach_resource_path", []):
            for path in sorted((assets/bundle/"pipeline").rglob("*.json")):
                for name, node in read(path).items():
                    if not isinstance(node, dict) or name.startswith("$"):
                        continue
                    graph.setdefault(name, {}).update(node)
                    sources.setdefault(name, []).append(path.relative_to(root).as_posix())
        data = review(graph, patches)
        if native_nodes:
            export = native_nodes/f"{mode}-nodes.json"
            if review(read(export), patches) != data:
                raise ValueError(f"{export} disagrees with source OCR batches")
        data["sources"] = sources
        controllers[mode] = data
    return dict(controllers=controllers, python=python_calls(root))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--native-nodes", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = audit(args.root, args.native_nodes)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), "utf8")
    unresolved = False
    scoped = set()
    for name, data in report["controllers"].items():
        scoped.update(data["region_nodes"])
        print(name, data["nodes"], dict(data["counts"]), "regional candidates", len(data["region_nodes"]))
        if data["unsupported_overrides"] or any(g["kind"] == "unresolved" for key in
                ("groups", "all_enabled", "option_groups") for g in data[key]):
            print(name, "review dynamic ROI or option overrides", data["unsupported_overrides"])
            unresolved = True
    print("Distinct regional candidates across controllers", len(scoped))
    print("Python call sites", dict(Counter(r["method"] for r in report["python"]["calls"])))
    if unresolved:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
