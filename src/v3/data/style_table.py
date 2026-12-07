"""Style conditioning table: who mapped each chart (the osu! API's per-difficulty owner) and its voted tags.

    python -m src.v3.data.style_table DATA_ROOT [--min-mapper-charts 20] [--min-tag-charts 50]

writes DATA_ROOT/manifest/style.json:
    {"mappers": {"names", "user_ids", "train_charts", "aliases": {name key: id}, "min_charts"},
     "tags": {"names", "osu_ids", "train_charts", "min_charts", "max_per_chart"},
     "charts": {chart_sha256: [mapper_id, [tag_id, ...]]}}

Mapper ids start at 1 (most training charts first); 0 = unknown, collab (several owners) or a mapper with
fewer than min_charts training charts, and is also the "no style" input. Tag ids start at 1 (0 = padding);
a chart lists its tags with at least two player votes, most voted first. Tags about things the model never
sees (hitsounds, skins, storyboards, videos, mapping contests) are left out. Synthetic (teacher) charts take
their parent's entry. Needs the API crawl first: python -m src.v3.data.osu_api crawl / join.
"""
from __future__ import annotations

import argparse
import collections
from pathlib import Path

from src.v3.common import io
from src.v3.data import mappers as MAPPERS

FILE = "style.json"
MAX_TAGS = 8
SKIP_TAG_PREFIXES = ("additions/", "context/")
SKIP_TAGS = {"meta/collab", "meta/mega collab", "meta/multi-song", "gimmick/storyboard", "gimmick/video",
             "gimmick/tag", "expression/inspo"}


def _usernames(root: Path) -> dict[int, str]:
    """user id -> name, from the cached API responses (difficulty owners and set hosts)."""
    names: dict[int, str] = {}
    for p in sorted((root / "osu_api" / "sets").glob("*/*.json")):
        d = io.read_json(p)
        if d.get("user_id") and d.get("creator"):
            names.setdefault(int(d["user_id"]), d["creator"])
        for b in d.get("beatmaps", []):
            for o in b.get("owners") or []:
                if o.get("id") and o.get("username"):
                    names[int(o["id"])] = o["username"]          # owner names are current; set creator may be old
    return names


def build(rows: list[dict], api: dict, usernames: dict[int, str], min_mapper_charts: int = 20,
          min_tag_charts: int = 50) -> dict:
    tag_name = {int(k): v for k, v in api["tags"].items()}
    by_sha = {r["chart_sha256"]: r for r in rows}

    def source(r):
        return by_sha.get(r.get("parent_chart_sha256"), r) if r.get("synthetic") else r

    def owner(r):
        e = api["charts"].get(source(r)["chart_sha256"])
        owners = [o for o in (e or {}).get("owners") or [] if o]
        return int(owners[0]) if len(owners) == 1 else 0

    def voted(r):
        e = api["charts"].get(source(r)["chart_sha256"]) or {}
        return [(int(t), n) for t, n in e.get("tags", [])]

    train = [r for r in rows if r.get("split") == "train" and r.get("rhythm_ok") and not r.get("synthetic")]
    owner_n = collections.Counter(o for o in map(owner, train) if o)
    users = sorted((u for u, n in owner_n.items() if n >= min_mapper_charts), key=lambda u: (-owner_n[u], u))
    mapper_id = {u: i + 1 for i, u in enumerate(users)}

    def usable(name: str) -> bool:
        return not name.startswith(SKIP_TAG_PREFIXES) and name not in SKIP_TAGS
    tag_n = collections.Counter(t for r in train for t, _ in voted(r) if usable(tag_name.get(t, "")))
    tags = sorted((t for t, n in tag_n.items() if n >= min_tag_charts), key=lambda t: (-tag_n[t], t))
    tag_id = {t: i + 1 for i, t in enumerate(tags)}

    charts = {}
    for r in rows:
        ts = [tag_id[t] for t, _ in sorted(voted(r), key=lambda tv: -tv[1]) if t in tag_id][:MAX_TAGS]
        charts[r["chart_sha256"]] = [mapper_id.get(owner(r), 0), ts]

    # Names people type: current usernames, plus the names our charts credit (old usernames, "X's Insane").
    seen = collections.defaultdict(collections.Counter)
    for r in train:
        u = owner(r)
        if u in mapper_id:
            seen[MAPPERS.chart_mapper(r)[0]][u] += 1
    aliases = {k: mapper_id[c.most_common(1)[0][0]] for k, c in seen.items()
               if k and c.most_common(1)[0][1] >= 0.5 * sum(c.values())}
    aliases.update({MAPPERS.key(usernames.get(u, str(u))): mapper_id[u] for u in users})
    return {"mappers": {"names": [usernames.get(u, str(u)) for u in users], "user_ids": users,
                        "train_charts": [owner_n[u] for u in users], "aliases": aliases, "min_charts": min_mapper_charts},
            "tags": {"names": [tag_name[t] for t in tags], "osu_ids": tags, "train_charts": [tag_n[t] for t in tags],
                     "min_charts": min_tag_charts, "max_per_chart": MAX_TAGS},
            "charts": charts}


def load(root: Path, name: str = FILE) -> dict | None:
    """The style table, or an older mappers.json (no tags) in the same shape."""
    path = Path(root) / "manifest" / name
    if not path.exists():
        return None
    t = io.read_json(path)
    if "mappers" in t:
        return t
    return {"mappers": {"names": t["names"], "train_charts": t.get("train_charts", []),
                        "aliases": {k: i + 1 for i, k in enumerate(t.get("keys", []))}},
            "tags": {"names": []}, "charts": {s: [i, []] for s, i in t["charts"].items()}}


def table_name_for_run(run_dir: Path) -> str | None:
    """The style table a training run was conditioned on (None for a model without style inputs)."""
    stage = io.read_json(Path(run_dir) / "binding.json").get("stage", {})
    return stage.get("style") or ("mappers.json" if "mappers" in stage else None)


def mapper_id(table: dict, name: str) -> int:
    i = table["mappers"]["aliases"].get(MAPPERS.key(name))
    if i is None:
        raise KeyError(f"unknown mapper {name!r}")
    return int(i)


def tag_ids(table: dict, names) -> list[int]:
    index = {n.casefold(): i + 1 for i, n in enumerate(table["tags"]["names"])}
    short = {n.split("/", 1)[-1].casefold(): i + 1 for i, n in enumerate(table["tags"]["names"])}
    out = []
    for n in names:
        n = n.strip().casefold()
        if not n:
            continue
        i = index.get(n) or short.get(n)
        if i is None:
            raise KeyError(f"unknown tag {n!r}")
        out.append(i)
    return out[:MAX_TAGS]


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m src.v3.data.style_table")
    p.add_argument("root", type=Path)
    p.add_argument("--min-mapper-charts", type=int, default=20)
    p.add_argument("--min-tag-charts", type=int, default=50)
    a = p.parse_args(argv)
    rows = io.read_jsonl(a.root / "manifest" / "charts.jsonl")
    api = io.read_json(a.root / "manifest" / "style_tags.json")
    table = build(rows, api, _usernames(a.root), a.min_mapper_charts, a.min_tag_charts)
    io.write_json_atomic(a.root / "manifest" / FILE, table)
    known = sum(1 for m, _ in table["charts"].values() if m)
    tagged = sum(1 for _, t in table["charts"].values() if t)
    n = len(table["charts"])
    print(f"{len(table['mappers']['names'])} mappers (>= {a.min_mapper_charts} train charts), "
          f"{len(table['tags']['names'])} tags (>= {a.min_tag_charts}); charts with a mapper {known}/{n}, "
          f"with tags {tagged}/{n}")
    print("top mappers:", list(zip(table["mappers"]["names"][:15], table["mappers"]["train_charts"][:15])))
    print("tags:", list(zip(table["tags"]["names"], table["tags"]["train_charts"])))


if __name__ == "__main__":
    main()
