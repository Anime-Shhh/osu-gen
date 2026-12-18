"""Fetch per-difficulty style tags and owners for our training sets from the osu! API v2 (resumable, rate-limited).

For every beatmapset in the manifest, GET /api/v2/beatmapsets/{id} returns each difficulty's `top_tag_ids`
([{tag_id, count}], the user-voted beatmap tags) and `owners` (the real mapper of a guest difficulty). The raw
responses are cached one file per set, so the crawl can stop and resume at any time and is never repeated.

    python -m src.v3.data.osu_api crawl DATA_ROOT [--per-minute 50] [--limit N]
    python -m src.v3.data.osu_api join DATA_ROOT        # -> manifest/style_tags.json
    python -m src.v3.data.osu_api genres DATA_ROOT      # -> osu_api/genres.json (set genre and language)

Credentials: an osu! OAuth application (osu.ppy.sh/home/account/edit -> OAuth -> New OAuth Application) in
~/.config/osu-gen/osu-api.json as {"client_id": 123, "client_secret": "..."} (chmod 600), or the environment
variables OSU_CLIENT_ID / OSU_CLIENT_SECRET. The API terms ask for at most 60 requests per minute; the default
stays below that, and every response is kept so nothing is fetched twice.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from src.v3.common import io

API = "https://osu.ppy.sh/api/v2"
TOKEN_URL = "https://osu.ppy.sh/oauth/token"
CREDENTIALS = Path(os.environ.get("OSU_API_CREDENTIALS", Path.home() / ".config" / "osu-gen" / "osu-api.json"))
UA = "osu-gen-dataset/1.0 (+https://github.com/Anime-Shhh/osu-gen)"


def credentials() -> tuple[str, str]:
    if os.environ.get("OSU_CLIENT_ID") and os.environ.get("OSU_CLIENT_SECRET"):
        return os.environ["OSU_CLIENT_ID"], os.environ["OSU_CLIENT_SECRET"]
    if not CREDENTIALS.exists():
        raise SystemExit(f"No osu! API credentials: create {CREDENTIALS} with client_id and client_secret")
    c = json.loads(CREDENTIALS.read_text())
    return str(c["client_id"]), str(c["client_secret"])


class Client:
    """Client-credentials token (24 h, renewed early) and a steady request pace with backoff."""

    def __init__(self, per_minute: float = 50.0):
        self.gap = 60.0 / per_minute
        self.next_at = 0.0
        self.token, self.expires = "", 0.0

    def _token(self) -> str:
        if time.time() > self.expires - 600:
            cid, secret = credentials()
            body = urllib.parse.urlencode({"client_id": cid, "client_secret": secret,
                                           "grant_type": "client_credentials", "scope": "public"}).encode()
            req = urllib.request.Request(TOKEN_URL, data=body, headers={"Accept": "application/json", "User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as r:
                tok = json.load(r)
            self.token, self.expires = tok["access_token"], time.time() + float(tok.get("expires_in", 86400))
        return self.token

    def get(self, path: str):
        """JSON for an API path; None for 404. Retries 429/5xx/network errors with exponential backoff."""
        delay = 30.0
        for attempt in range(8):
            wait = self.next_at - time.time()
            if wait > 0:
                time.sleep(wait)
            self.next_at = time.time() + self.gap
            req = urllib.request.Request(f"{API}{path}", headers={
                "Authorization": f"Bearer {self._token()}", "Accept": "application/json", "User-Agent": UA,
                "x-api-version": "20250101"})
            try:
                with urllib.request.urlopen(req, timeout=60) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                if e.code == 404:
                    return None
                if e.code == 401:
                    self.expires = 0.0
                elif e.code not in (429, 500, 502, 503, 504):
                    raise
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                pass
            print(f"  retry {attempt + 1} for {path} in {delay:.0f} s", flush=True)
            time.sleep(delay)
            delay = min(delay * 2, 900)
        raise RuntimeError(f"giving up on {path}")


def set_order(root: Path) -> list[int]:
    """Our beatmapsets, the ones most likely to carry tags first (hardest difficulty, then newest)."""
    best = collections.defaultdict(float)
    for r in io.read_jsonl(root / "manifest" / "charts.jsonl"):
        if not r.get("synthetic") and str(r.get("beatmap_set_id") or "").isdigit():
            sid = int(r["beatmap_set_id"])
            best[sid] = max(best[sid], float(r.get("stars") or 0))
    return sorted(best, key=lambda s: (-min(best[s], 6.0), -s))


def _set_path(out: Path, sid: int) -> Path:
    return out / "sets" / f"{sid // 1000:04d}" / f"{sid}.json"


def crawl(root: Path, per_minute: float = 50.0, limit: int = 0) -> None:
    out = root / "osu_api"
    client = Client(per_minute)
    if not (out / "tags.json").exists():
        io.write_json_atomic(out / "tags.json", client.get("/tags"))
    sets = set_order(root)
    todo = [s for s in sets if not _set_path(out, s).exists()]
    if limit:
        todo = todo[:limit]
    print(f"{len(sets)} sets, {len(sets) - len(todo)} already fetched, {len(todo)} to go "
          f"(~{len(todo) * client.gap / 3600:.1f} h)", flush=True)
    t0 = time.time()
    for i, sid in enumerate(todo, 1):
        data = client.get(f"/beatmapsets/{sid}")
        keep = {"missing": True} if data is None else {
            "id": data.get("id"), "user_id": data.get("user_id"), "creator": data.get("creator"),
            "status": data.get("status"), "ranked_date": data.get("ranked_date"),
            "beatmaps": [{k: b.get(k) for k in ("id", "version", "checksum", "mode", "user_id", "owners",
                                               "top_tag_ids", "difficulty_rating")}
                         for b in data.get("beatmaps", [])]}
        io.write_json_atomic(_set_path(out, sid), keep)
        if i % 200 == 0 or i == len(todo):
            rate = i / max(time.time() - t0, 1e-6) * 60
            print(f"{i}/{len(todo)} sets, {rate:.1f}/min, ~{(len(todo) - i) / max(rate, 1e-6) / 60:.1f} h left", flush=True)


def join(root: Path, min_votes: int = 2) -> dict:
    """manifest/style_tags.json: per chart, its tags (votes >= min_votes) and the difficulty's owner ids."""
    out = root / "osu_api"
    tags = {t["id"]: t for t in (io.read_json(out / "tags.json") or {}).get("tags", [])}
    charts, stats = {}, collections.Counter()
    by_set = collections.defaultdict(list)
    for r in io.read_jsonl(root / "manifest" / "charts.jsonl"):
        if not r.get("synthetic") and str(r.get("beatmap_set_id") or "").isdigit():
            by_set[int(r["beatmap_set_id"])].append(r)
    for sid, rows in by_set.items():
        p = _set_path(out, sid)
        if not p.exists():
            stats["set_not_fetched"] += len(rows)
            continue
        data = io.read_json(p)
        diffs = {(b.get("version") or "").strip().casefold(): b for b in data.get("beatmaps", []) if b.get("mode") == "osu"}
        for r in rows:
            b = diffs.get((r.get("diff_name") or "").strip().casefold())
            if b is None:
                stats["diff_not_found"] += 1
                continue
            top = [[t["tag_id"], t["count"]] for t in (b.get("top_tag_ids") or []) if t["count"] >= min_votes
                   and tags.get(t["tag_id"], {}).get("ruleset_id") in (None, 0)]
            owners = [o.get("id") for o in (b.get("owners") or [])] or [b.get("user_id")]
            charts[r["chart_sha256"]] = {"beatmap_id": b.get("id"), "tags": top, "owners": owners}
            stats["tagged" if top else "untagged"] += 1
    result = {"min_votes": min_votes, "tags": {str(k): v["name"] for k, v in tags.items()},
              "charts": charts, "stats": dict(stats)}
    io.write_json_atomic(root / "manifest" / "style_tags.json", result)
    return result


GENRES = {1: "unspecified", 2: "video game", 3: "anime", 4: "rock", 5: "pop", 6: "other", 7: "novelty",
          9: "hip hop", 10: "electronic", 11: "metal", 12: "classical", 13: "folk", 14: "jazz"}
LANGUAGES = {1: "unspecified", 2: "english", 3: "japanese", 4: "chinese", 5: "instrumental", 6: "korean",
             7: "french", 8: "german", 9: "swedish", 10: "spanish", 11: "italian", 12: "russian", 13: "polish",
             14: "other"}


def genres(root: Path, per_minute: float = 50.0) -> dict:
    """Genre and language of every set with a leaderboard (ranked, approved, loved, qualified), by paging the
    search endpoint once per genre and per language (explicit maps included). Resumable per query."""
    out = root / "osu_api" / "search"
    client = Client(per_minute)
    result = {"genre": {}, "language": {}, "genre_names": GENRES, "language_names": LANGUAGES}
    for kind, key, ids in (("genre", "g", GENRES), ("language", "l", LANGUAGES)):
        for gid in ids:
            path = out / f"{kind}-{gid}.json"
            state = io.read_json(path) if path.exists() else {"sets": [], "cursor": None, "done": False}
            while not state["done"]:
                q = {"m": 0, key: gid, "nsfw": "true"}
                if state["cursor"]:
                    q["cursor_string"] = state["cursor"]
                data = client.get("/beatmapsets/search?" + urllib.parse.urlencode(q)) or {}
                page = [b["id"] for b in data.get("beatmapsets", [])]
                state["sets"] += page
                state["cursor"] = data.get("cursor_string")
                state["done"] = not page or not state["cursor"]
                state["total"] = data.get("total")
                io.write_json_atomic(path, state)
            print(f"{kind} {ids[gid]}: {len(state['sets'])} sets (total {state.get('total')})", flush=True)
            for sid in state["sets"]:
                result[kind][str(sid)] = gid
    ours = set(set_order(root))
    result["coverage"] = {k: f"{sum(1 for s in ours if str(s) in result[k])}/{len(ours)}" for k in ("genre", "language")}
    io.write_json_atomic(root / "osu_api" / "genres.json", result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["crawl", "join", "genres"])
    p.add_argument("root", type=Path)
    p.add_argument("--per-minute", type=float, default=50.0)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--min-votes", type=int, default=2)
    a = p.parse_args(argv)
    if a.cmd == "crawl":
        crawl(a.root, a.per_minute, a.limit)
    elif a.cmd == "genres":
        print(json.dumps(genres(a.root, a.per_minute)["coverage"]))
    else:
        print(json.dumps(join(a.root, a.min_votes)["stats"]))


if __name__ == "__main__":
    main()
