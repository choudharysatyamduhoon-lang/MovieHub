"""MovieHub — a cinematic recommendation app powered by offline ML.

Run locally::

    python app/app.py            # http://127.0.0.1:5000

The heavy lifting lives in :mod:`src.moviehub_ml`; this module is a thin JSON
API plus the single page shell.
"""

from __future__ import annotations

import os
import re
import sys
import uuid
from functools import lru_cache

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from flask import Flask, jsonify, render_template, request, send_from_directory  # noqa: E402

from src.moviehub_ml import (  # noqa: E402
    DEFAULT_WEIGHTS,
    MOOD_LABELS,
    MovieHubEngine,
    UserState,
    daytime_mood,
    get_engine,
    load_user,
    resolve_place,
    save_user,
)

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def engine() -> MovieHubEngine:
    return get_engine()


def current_user() -> tuple[str, UserState]:
    """Anonymous, cookie-scoped profile — no login, no accounts, no PII."""
    uid = request.cookies.get("mh_uid")
    if not uid or not re.fullmatch(r"[a-zA-Z0-9-]{8,40}", uid):
        uid = uuid.uuid4().hex
    return uid, load_user(uid)


def attach_user_cookie(response, uid: str):
    response.set_cookie(
        "mh_uid", uid, max_age=60 * 60 * 24 * 365, samesite="Lax", httponly=True
    )
    return response


def cluster_label(title) -> str:
    """Readable name for the k-means cluster a title landed in."""
    eng = engine()
    for cluster in eng.cluster_summary():
        if cluster["id"] == title.cluster:
            return cluster["label"]
    return "unclustered"


def mood_summary(title) -> str:
    """The dominant mood dimension, so the hero can justify its pick."""
    eng = engine()
    moods = getattr(title, "moods", None) or []
    if len(moods) < 4:
        return "balanced"
    best = max(zip(MOOD_LABELS, moods), key=lambda kv: kv[1])
    return f"{best[0]} {best[1]:.2f}"


def hero_slides() -> list[dict]:
    """The five billboard titles, ordered for a good rhythm of tone."""
    plan = [
        ("raya-and-the-last-dragon", "Fantasy · Adventure · Family", "Billboard #1"),
        ("dune-part-two", "Sci-Fi · Epic · Adventure", "Now trending"),
        ("rrr", "Action · Drama · Epic", "Telugu blockbuster"),
        ("the-batman", "Crime · Mystery · Thriller", "Dark knight rides again"),
        ("interstellar", "Sci-Fi · Drama · IMAX", "Back in cinemas"),
    ]
    eng = engine()
    slides = []
    for slug, meta, kicker in plan:
        title = eng.by_slug.get(slug)
        if not title:
            continue
        slides.append(
            {
                "slug": slug,
                "title": title.name.upper(),
                "year": title.year,
                "rating": title.rating,
                "kicker": kicker,
                "meta": meta,
                "genres": title.genres,
                "description": title.description,
                "backdrop": (
                    "/static/backdrops/raya-hero.jpg"
                    if slug == "raya-and-the-last-dragon"
                    else f"/static/backdrops/{slug}.webp"
                ),
                "poster": f"/static/posters/{slug}.webp",
                "match": round(min(99, 74 + title.rating * 3.1)),
                # Why the model put this first — shown under the hero copy.
                "why": [
                    f"cluster {title.cluster if title.cluster is not None else '-'} · "
                    f"{cluster_label(title)}",
                    f"Bayesian {round(eng.bayesian_rating(title.rating) * 10, 2)} from a "
                    f"{round(title.rating, 1)} audience score",
                    f"mood profile {mood_summary(title)}",
                    "cosine-similar to the centroid of your taste vector",
                ],
            }
        )
    return slides


def build_shelves(user: UserState, origin: str | None) -> list[dict]:
    """Compose the home page rows the way a recommender surfaces them."""
    eng = engine()
    seen = list(user.seen)

    def card(item: dict) -> dict:
        return {
            "slug": item["slug"],
            "title": item["title"],
            "year": item["year"],
            "genres": item["genres"],
            "rating": item["rating"],
            "poster": item.get("poster_url", f"/static/posters/{item['slug']}.webp"),
            "score": item.get("score"),
            "reason": (item.get("explain") or {}).get("reason"),
            "kind": item.get("kind", "movie"),
        }

    shelves: list[dict] = []

    recent = eng.recommend(
        mood=[0.45, 0.55, 0.5, 0.55],
        origin=origin,
        top_n=16,
        diversify=False,
        weights={"rating": 0.45, "recency": 0.2, "mood": 0.05, "content": 0.15, "locale": 0.15},
    )
    shelves.append(
        {
            "id": "recent",
            "title": "Recently added",
            "subtitle": "Fresh in the MovieHub library",
            "items": [card(i) for i in recent[:14]],
        }
    )

    if user.liked or user.history:
        picks = eng.recommend(user=user, origin=origin, top_n=12, exclude=seen)
        label = "Because you engaged with"
        if not picks:
            picks = eng.recommend(user=user, origin=origin, top_n=12, exclude=[])
    else:
        picks = eng.recommend(
            mood=[0.55, 0.6, 0.45, 0.5],
            origin=origin,
            top_n=12,
            weights={"rating": 0.4, "mood": 0.2, "content": 0.2, "locale": 0.1},
        )
        label = "ML picks for you"
    shelves.append(
        {
            "id": "for-you",
            "title": label,
            "subtitle": "Ranked by your taste vector",
            "items": [card(i) for i in picks[:12]],
        }
    )

    # One row per learned cluster — this makes the unsupervised learning visible.
    for cluster in eng.cluster_summary()[:4]:
        members = cluster["members"][:12]
        shelves.append(
            {
                "id": f"cluster-{cluster['id']}",
                "title": f"Taste cluster {cluster['id'] + 1}: {cluster['label']}",
                "subtitle": (
                    f"{cluster['size']} titles · avg {cluster['avg_rating']}★ · "
                    f"learned by k-means"
                ),
                "items": [
                    {
                        "slug": m["slug"],
                        "title": m["title"],
                        "year": m["year"],
                        "genres": m["genres"],
                        "rating": m["rating"],
                        "poster": f"/static/posters/{m['slug']}.webp",
                        "kind": m["kind"],
                        "reason": "same learned taste cluster",
                    }
                    for m in members
                ],
            }
        )

    if origin and resolve_place(origin):
        local = eng.recommend(
            origin=origin,
            top_n=12,
            weights={"locale": 0.75, "rating": 0.15, "content": 0.1},
        )
        local = [i for i in local if i["explain"]["parts"]["filmed_near_you"] > 0.004]
        if local:
            shelves.append(
                {
                    "id": "near-you",
                    "title": f"Filmed near {origin.split(',')[0].strip()}",
                    "subtitle": "Location-aware ML · haversine affinity",
                    "items": [card(i) for i in local],
                }
            )

    shelves.append(
        {
            "id": "top-rated",
            "title": "Top rated of all time",
            "subtitle": "Bayesian weighted audience scores",
            "items": [
                {
                    "slug": t.slug,
                    "title": t.name,
                    "year": t.year,
                    "genres": t.genres,
                    "rating": t.rating,
                    "poster": f"/static/posters/{t.slug}.webp",
                    "kind": t.kind,
                    "reason": "critic rating",
                }
                for t in sorted(eng.titles, key=lambda x: -eng.bayesian_rating(x.rating))[:14]
            ],
        }
    )

    shelves.append(
        {
            "id": "series",
            "title": "Series to queue",
            "subtitle": "Long-form storytelling",
            "items": [
                {
                    "slug": t.slug,
                    "title": t.name,
                    "year": t.year,
                    "genres": t.genres,
                    "rating": t.rating,
                    "poster": f"/static/posters/{t.slug}.webp",
                    "kind": "series",
                    "reason": "critic rating",
                }
                for t in sorted(
                    [t for t in eng.titles if t.kind == "series"],
                    key=lambda x: -x.rating,
                )
            ],
        }
    )
    return shelves


# --------------------------------------------------------------------------- #
# Routes — page
# --------------------------------------------------------------------------- #

def asset_version() -> str:
    """Cache-bust key assets from their mtime, so a deploy is never masked by a
    browser still holding an old app.js (which once hid a removed signal)."""
    parts = []
    for rel in ("static/js/app.js", "static/css/moviehub.css"):
        path = os.path.join(app.root_path, rel)
        try:
            parts.append(str(int(os.path.getmtime(path))))
        except OSError:
            parts.append("0")
    return "-".join(parts)


@app.route("/")
def index():
    uid, user = current_user()
    origin = ""
    resp = app.make_response(
        render_template(
            "index.html",
            stats=engine().stats(),
            moods=MOOD_LABELS,
            weights=DEFAULT_WEIGHTS,
            cookie_uid=uid,
            v=asset_version(),
        )
    )
    return attach_user_cookie(resp, uid)


@app.route("/static/<path:filename>")
def static_files(filename: str):
    return send_from_directory(os.path.join(app.root_path, "static"), filename)


# --------------------------------------------------------------------------- #
# Routes — API
# --------------------------------------------------------------------------- #

@app.get("/api/bootstrap")
def api_bootstrap():
    """Everything the SPA needs on first paint."""
    uid, user = current_user()
    eng = engine()
    origin = request.args.get("origin", "").strip()
    payload = {
        "stats": eng.stats(),
        "hero": hero_slides(),
        "shelves": build_shelves(user, origin or None),
        "profile": eng.taste_profile(user),
        "clusters": [
            {
                "id": c["id"],
                "label": c["label"],
                "size": c["size"],
                "avg_rating": c["avg_rating"],
                "avg_year": c["avg_year"],
                "mood": c["mood"],
            }
            for c in eng.cluster_summary()
        ],
        "moods": MOOD_LABELS,
        "weights": DEFAULT_WEIGHTS,
        "daytime": daytime_mood(user.mood_weights),
        "origin": origin,
        "kind": "movie",
        "catalog": [
            {
                "slug": t.slug,
                "title": t.name,
                "year": t.year,
                "genres": t.genres,
                "rating": t.rating,
                "kind": t.kind,
                "poster": f"/static/posters/{t.poster}.webp",
                "description": t.description,
                "moods": t.moods,
            }
            for t in eng.titles
        ],
    }
    resp = jsonify(payload)
    return attach_user_cookie(resp, uid)


@app.get("/api/feed")
def api_feed():
    """Lazy shelf loader (used when the page is scrolled hard)."""
    _, user = current_user()
    origin = request.args.get("origin", "").strip() or None
    shelves = build_shelves(user, origin)
    wanted = request.args.get("id")
    if wanted:
        shelves = [s for s in shelves if s["id"] == wanted]
    return jsonify({"shelves": shelves})


@app.get("/api/catalog")
def api_catalog():
    """Full library metadata — used to build filters, selects and search locally."""
    eng = engine()
    kind = (request.args.get("kind") or "").strip().lower()
    rows = []
    for t in eng.titles:
        if kind in ("movie", "series") and t.kind != kind:
            continue
        rows.append(
            {
                "slug": t.slug,
                "title": t.name,
                "year": t.year,
                "genres": t.genres,
                "rating": t.rating,
                "kind": t.kind,
                "poster": f"/static/posters/{t.poster}.webp",
                "description": t.description,
                "moods": t.moods,
            }
        )
    rows.sort(key=lambda r: r["title"].lower())
    return jsonify({"catalog": rows, "count": len(rows)})


@app.get("/api/search")
def api_search():
    q = request.args.get("q", "").strip()
    eng = engine()
    if not q:
        return jsonify({"results": []})

    needle = q.lower()
    scored: list[tuple[float, dict]] = []
    for t in eng.titles:
        hay = f"{t.name} {' '.join(t.genres)} {t.year}".lower()
        if needle in hay:
            pos = hay.find(needle)
            bonus = 2.0 if hay.startswith(needle) else 1.0
            scored.append(
                (
                    bonus - pos * 0.01,
                    {
                        "slug": t.slug,
                        "title": t.name,
                        "year": t.year,
                        "genres": t.genres,
                        "rating": t.rating,
                        "poster": f"/static/posters/{t.slug}.webp",
                        "kind": t.kind,
                        "reason": "title & genre match",
                    },
                )
            )
    scored.sort(key=lambda x: -x[0])
    return jsonify({"results": [s[1] for s in scored[:14]]})


@app.get("/api/recommend")
def api_recommend():
    """The recommender console: seed + weights + mood + filters → ranked list."""
    uid, user = current_user()
    eng = engine()
    args = request.args

    seed = (args.get("seed") or "").strip() or None
    genre = (args.get("genre") or "").strip() or None
    era = (args.get("era") or "").strip() or None
    origin = (args.get("origin") or "").strip() or None
    kind = (args.get("kind") or "").strip() or None
    if kind not in ("movie", "series"):
        kind = None

    mood = None
    raw_mood = args.get("mood")
    if raw_mood:
        try:
            vals = [float(v) for v in raw_mood.split(",")]
            if len(vals) == 4:
                mood = vals
        except ValueError:
            mood = None

    weights = {}
    for key in DEFAULT_WEIGHTS:
        raw = args.get(f"w_{key}")
        if raw is not None:
            try:
                weights[key] = float(raw)
            except ValueError:
                continue
    if not weights:
        weights = dict(DEFAULT_WEIGHTS)

    try:
        top_n = max(1, min(48, int(args.get("n", 18))))
    except ValueError:
        top_n = 18

    items = eng.recommend(
        seed=seed,
        mood=mood,
        genre=genre,
        era=era,
        origin=origin,
        weights=weights,
        top_n=top_n,
        exclude=user.seen if args.get("personalised") == "1" else (),
        user=user if args.get("personalised") == "1" else None,
        kind=kind,
        diversify=args.get("diversify", "1") != "0",
    )
    seed_info = None
    if seed and seed in eng.by_slug:
        seed_info = eng.by_slug[seed].to_dict()

    resp = jsonify(
        {
            "seed": seed_info,
            "items": items,
            "weights": weights,
            "mood": mood,
            "origin": origin,
            "origin_coords": resolve_place(origin) if origin else None,
            "genre": genre,
            "era": era,
            "kind": kind,
            "personalised": args.get("personalised") == "1",
            "profile": eng.taste_profile(user),
            "stats": {
                "candidates": len(eng.titles),
                "returned": len(items),
                "clusters": eng.k,
            },
        }
    )
    return attach_user_cookie(resp, uid)


@app.get("/api/movie/<slug>")
def api_movie(slug: str):
    eng = engine()
    title = eng.by_slug.get(slug)
    if not title:
        return jsonify({"error": "not found"}), 404
    similar = eng.recommend(seed=slug, top_n=9, diversify=True)
    cluster = next(
        (c for c in eng.cluster_summary() if c["id"] == title.cluster), None
    )
    series = eng.series.get(slug)
    backdrop_path = os.path.join(app.root_path, "static", "backdrops", f"{slug}.webp")
    backdrop = (
        f"/static/backdrops/{slug}.webp"
        if os.path.exists(backdrop_path)
        else None
    )
    return jsonify(
        {
            "movie": title.to_dict(),
            "poster": f"/static/posters/{title.poster}.webp",
            "backdrop": backdrop,
            "has_backdrop": backdrop is not None,
            "similar": similar,
            "cluster": cluster,
            "series": series,
            "bayesian_rating": round(eng.bayesian_rating(title.rating) * 10, 2),
        }
    )


@app.get("/api/clusters")
def api_clusters():
    eng = engine()
    return jsonify(
        {
            "k": eng.k,
            "scores": eng.k_scores,
            "silhouette": eng.silhouette,
            "variance_ratio": eng.variance_ratio,
            "clusters": eng.cluster_summary(),
        }
    )


ALLOWED_ACTIONS = {"view", "hover", "like", "unlike", "add", "skip"}


@app.post("/api/interact")
def api_interact():
    """Record a taste signal and update the online user model.

    This is the *only* way a profile changes: the UI has no playback, so every
    write here is either explicit feedback (like / skip / add) or a passive
    impression (view / hover) used for recency and engagement counts.
    """
    uid, user = current_user()
    data = request.get_json(silent=True) or {}
    slug = (data.get("slug") or "").strip()
    action = (data.get("action") or "view").strip()
    if action not in ALLOWED_ACTIONS:
        return jsonify({"error": f"unknown action '{action}'"}), 400
    if slug not in engine().by_slug:
        return jsonify({"error": "unknown title"}), 400

    user = engine().record_interaction(
        user, slug, action, metadata={"surface": data.get("surface")}
    )
    save_user(uid, user)
    resp = jsonify(
        {
            "ok": True,
            "profile": engine().taste_profile(user),
            "history": user.history[-12:],
            "liked": user.liked,
            "disliked": user.disliked[-12:],
        }
    )
    return attach_user_cookie(resp, uid)


@app.get("/api/profile")
def api_profile():
    _, user = current_user()
    return jsonify(
        {
            "profile": engine().taste_profile(user),
            "history": user.history[-20:],
            "liked": user.liked,
            "mood_weights": user.mood_weights,
        }
    )


@app.get("/api/stats")
def api_stats():
    return jsonify(engine().stats())


@app.get("/healthz")
def healthz():
    return jsonify({"ok": True})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=os.environ.get("FLASK_DEBUG") == "1")
