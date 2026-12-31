"""Small graph memory for Army, drawn in Foxglove on /army/memory_graph.

Stored in data/memory_graph.json as [source, relation, target] links.

    python XavierClaw/memory_graph.py add Ahmed likes "short replies"
    python XavierClaw/memory_graph.py recall "what does Ahmed like?"
    python XavierClaw/memory_graph.py demo
"""
import json
import math
import os
import re
import sys
import threading
import time
from pathlib import Path

PATH = Path(__file__).resolve().parent.parent / "data" / "memory_graph.json"
TOPIC = "/army/memory_graph"


def load(path=PATH):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []


def add(source, relation, target, path=PATH):
    links = load(path)
    # Reuse the spelling of an existing node, so "ahmed" and "Ahmed" are one ball.
    known = {n.lower(): n for s, _, t in links for n in (s, t)}

    def node(name):
        name = " ".join(name.split())
        if name.lower() in ("i", "me", "user"):
            name = "Ahmed"
        return known.get(name.lower(), name)

    link = [node(source), " ".join(relation.split()), node(target)]
    if link not in links:
        links.append(link)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(links, indent=1, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)  # the viewer never reads a half-written file
    return " ".join(link)


def recall(text, limit=8, path=PATH):
    """Newest links whose source or target is named in the text."""
    text = text.lower()
    if re.search(r"\b(i|me|my)\b", text):
        text += " ahmed"

    def named(name):
        return re.search(rf"(?<!\w){re.escape(name.lower())}(?!\w)", text)

    return [l for l in load(path) if named(l[0]) or named(l[2])][-limit:]


def layout(links, steps=200):
    """Spread the nodes in 2D: all nodes push apart, linked nodes pull together."""
    names = list(dict.fromkeys(n for s, _, t in links for n in (s, t)))
    count = len(names)
    pos = {n: [math.cos(6.283 * i / count), math.sin(6.283 * i / count)]
           for i, n in enumerate(names)}
    k = 0.45  # preferred link length in metres
    for step in range(steps):
        move = {n: [0.0, 0.0] for n in names}
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                dx, dy = pos[a][0] - pos[b][0], pos[a][1] - pos[b][1]
                d = math.hypot(dx, dy) or 0.01
                f = k * k / d / d
                move[a][0] += dx * f; move[a][1] += dy * f
                move[b][0] -= dx * f; move[b][1] -= dy * f
        for s, _, t in links:
            dx, dy = pos[s][0] - pos[t][0], pos[s][1] - pos[t][1]
            f = math.hypot(dx, dy) / k
            move[s][0] -= dx * f; move[s][1] -= dy * f
            move[t][0] += dx * f; move[t][1] += dy * f
        limit = 0.1 * (1 - step / steps)  # smaller steps over time so it settles
        for n in names:
            d = math.hypot(*move[n]) or 1.0
            pos[n][0] += move[n][0] / d * min(d, limit)
            pos[n][1] += move[n][1] / d * min(d, limit)
    return pos


def scene(links):
    from foxglove.messages import (
        Color, LinePrimitive, LinePrimitiveLineType, Point3, Pose, Quaternion,
        SceneEntity, SceneUpdate, SpherePrimitive, TextPrimitive, Vector3)

    pos = layout(links) if links else {}
    white = Color(r=1.0, g=1.0, b=1.0, a=1.0)
    grey = Color(r=0.6, g=0.6, b=0.6, a=1.0)

    def pose(x, y, z=0.0):
        return Pose(position=Vector3(x=x, y=y, z=z),
                    orientation=Quaternion(x=0.0, y=0.0, z=0.0, w=1.0))

    spheres = [SpherePrimitive(pose=pose(x, y), size=Vector3(x=0.09, y=0.09, z=0.09),
                               color=Color(r=0.2, g=0.7, b=1.0, a=1.0))
               for x, y in pos.values()]
    texts = [TextPrimitive(pose=pose(x, y, 0.09), billboard=True, font_size=14.0,
                           scale_invariant=True, color=white, text=name)
             for name, (x, y) in pos.items()]
    for s, relation, t in links:
        mx, my = (pos[s][0] + pos[t][0]) / 2, (pos[s][1] + pos[t][1]) / 2
        texts.append(TextPrimitive(pose=pose(mx, my, 0.02), billboard=True, font_size=11.0,
                                   scale_invariant=True, color=grey, text=relation))
    points = [Point3(x=pos[n][0], y=pos[n][1], z=0.0) for s, _, t in links for n in (s, t)]
    lines = [LinePrimitive(type=LinePrimitiveLineType.LineList, pose=pose(0, 0),
                           thickness=2.0, scale_invariant=True, points=points, color=grey)]
    return SceneUpdate(entities=[SceneEntity(
        id="memory_graph", frame_id="memory",
        spheres=spheres, texts=texts, lines=lines)])


def _publish_loop(publish):
    from foxglove.messages import FrameTransform, FrameTransforms, Quaternion, Vector3
    frame = FrameTransforms(transforms=[FrameTransform(
        parent_frame_id="robot", child_frame_id="memory",
        translation=Vector3(x=2.0, y=0.0, z=0.0),  # beside the arm, not on it
        rotation=Quaternion(x=0.0, y=0.0, z=0.0, w=1.0))])
    links, message = None, None
    while True:
        try:
            current = load()
            if current != links:
                links, message = current, scene(current)
            publish("/tf", frame)
            publish(TOPIC, message)  # repeated so late subscribers get it
        except Exception as exc:
            print(f"[memory_graph] {exc}")
        time.sleep(1.0)


def start(publish):
    threading.Thread(target=_publish_loop, args=(publish,), daemon=True).start()


DEMO = [
    ("Army", "built by", "Ahmed"),
    ("Ahmed", "likes", "short replies"),
    ("Army", "can pick", "red cube"),
    ("Army", "can pick", "blue sphere"),
    ("red cube", "sits near", "green cube"),
]

if __name__ == "__main__":
    command, args = (sys.argv[1] if len(sys.argv) > 1 else ""), sys.argv[2:]
    if command == "add" and len(args) == 3:
        add(*args)
    elif command == "recall" and args:
        for link in recall(" ".join(args)):
            print(*link, sep="  |  ")
    elif command == "demo":
        for link in DEMO:
            add(*link)
    else:
        print(__doc__)
