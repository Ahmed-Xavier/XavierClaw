"""Repair MCAP files that were not closed cleanly (Foxglove says "too large").

Usage (from the XavierClaw folder, with the .venv active or any Python with `pip install mcap`):
    python logs/repair_mcap.py logs            # repair every broken .mcap in logs/
    python logs/repair_mcap.py logs\army_20261211_025427.mcap

Good files are skipped. Broken files give a new file named *_repaired.mcap
next to the original. The original is never changed.
"""
import sys
from pathlib import Path

from mcap.reader import make_reader
from mcap.stream_reader import StreamReader
from mcap.writer import Writer


def is_ok(path):
    try:
        make_reader(open(path, "rb")).get_summary().statistics
        return True
    except Exception:
        return False


def repair(src, dst):
    schemas, channels, messages = {}, {}, []
    try:
        for rec in StreamReader(open(src, "rb")).records:
            kind = type(rec).__name__
            if kind == "Schema":
                schemas[rec.id] = rec
            elif kind == "Channel":
                channels[rec.id] = rec
            elif kind == "Message":
                messages.append(rec)
    except Exception:
        pass  # the broken end of the file: keep everything read before it
    with open(dst, "wb") as fh:
        w = Writer(fh)
        w.start(profile="", library="repair_mcap")
        sid = {k: w.register_schema(name=v.name, encoding=v.encoding, data=v.data) for k, v in schemas.items()}
        cid = {k: w.register_channel(topic=v.topic, message_encoding=v.message_encoding,
                                     schema_id=sid.get(v.schema_id, 0), metadata=v.metadata)
               for k, v in channels.items()}
        for m in messages:
            w.add_message(channel_id=cid[m.channel_id], log_time=m.log_time,
                          publish_time=m.publish_time, data=m.data, sequence=m.sequence)
        w.finish()
    return len(messages)


def main(args):
    targets = []
    for a in args or ["logs"]:
        p = Path(a)
        targets += sorted(p.glob("*.mcap")) if p.is_dir() else [p]
    for f in targets:
        if f.stem.endswith("_repaired"):
            continue
        if is_ok(f):
            print(f"OK       {f.name}")
            continue
        out = f.with_name(f.stem + "_repaired.mcap")
        n = repair(f, out)
        print(f"REPAIRED {f.name} -> {out.name} ({n} messages)")


if __name__ == "__main__":
    main(sys.argv[1:])
