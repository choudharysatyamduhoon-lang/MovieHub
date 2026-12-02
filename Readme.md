# 🎬 MovieHub

A movie **recommender** wearing a streaming service's clothes.

MovieHub is not a player — it never pretends to stream anything. It is a working recommendation
engine with a Netflix-style catalogue UI, where every row, every badge and every hover action is
produced by the model and every primary button is a *taste signal*: **More like this**, **Less like
this**, **Save**, and **Why this pick**. Built with **Flask + scikit-learn** on the backend and
**vanilla JS + hand-written CSS** on the frontend (no bundler, no framework, no build step).

![MovieHub](docs/screenshot-home.jpg)

---

## Quick start

```bash
./run.sh            # or: .venv-linux/bin/python app/app.py
```

Then open <http://localhost:5000>.

`run.sh` picks the first interpreter it finds: `.venv-linux/bin/python`, `.venv/bin/python`,
`venv/bin/python`, then `python3`. Dependencies live in `requirements.txt`
(`flask`, `numpy`, `pandas`, `scikit-learn`, `pillow`).

---

## What's inside

### The interface

| Surface | What it does |
| --- | --- |
| **Dashboard** | Auto-rotating cinematic hero, a raised **My List** rail ranked by your taste vector, then dynamically generated shelves |
| **Movies / Series / Kids** | Filterable full-library grids (genre, era, sort) with counts |
| **ML Lab** | Drive the recommender by hand — seed title, genre, era, filming location, the four mood sliders, and the eight signal weights. Every input re-ranks 138 candidates live and shows the explanation bars per result |
| **Search** | Debounced `/api/search` overlay, `⌘K` / `/` to open, `↑ ↓ Enter Esc` to navigate |
| **Detail modal** | Backdrop key art, synopsis, genre chips, a per-signal "why the model surfaced this" breakdown, taste-feedback buttons, and *More like this* |
| **Taste profile** | Genre-affinity and mood bars learned from every like / skip / view |
| **Cluster report** | The four k-means clusters with size, average rating, average year and mood signature |

**There is no player.** The app never fakes playback — the primary actions are taste signals:

| Action in the UI | Signal sent | Effect |
| --- | --- | --- |
| **+ / Recommend from this** (hero, every card, modal) | `like` | +1.0 to genre/mood weights, then seeds the ML Lab with that title and shows the ranked output |
| **Recommend like this** (hero CTA) | `like` | same, straight from the featured title |
| **Less like this** (thumb-down) | `skip` | −0.55, adds to `disliked` |
| **Like** (heart) | `like` / `unlike` | explicit preference toggle |
| **Why this pick** (hero info + card info) | `view` | scrolls to the explanation, no weight change |

The **+** button is a *recommender* control, not a bookmark: pressing it tells the engine
"use this as a seed", then takes you to the ML Lab so you can see the consequence. There is no
Save button and no My List side-effect.

Passive signals (`view`, `hover`) only adjust recency and engagement counts. Everything posts to
`/api/interact` and re-ranks *My List* and *For You* immediately.

The profile panel reports **how well the model knows you** — a confidence meter that saturates at
~20 meaningful signals — and the detail modal greys out any ranking input it has no data for
("no data yet") instead of implying a zero score.

### The ML Lab

![The ML Lab](docs/screenshot-lab.jpg)

### The machine learning

Everything lives in `src/moviehub_ml.py`.

1. **Content vectors** — each title becomes a blended TF-IDF document
   (`word 1–2 grams` over genres + synopsis + era + origin). The blend is
   `0.62 · genre + 0.28 · synopsis + 0.10 · metadata`, so genre dominates but plot words
   break ties.
2. **Dimensionality reduction** — `TruncatedSVD` to 60 components (~60% variance retained).
3. **Clustering** — `MiniBatchKMeans` swept over `k = 4…10`; the best silhouette wins
   (currently **k = 4**: Drama/Action, Thriller/Crime, Sci-Fi/Adventure, Comedy/Romance).
   Low silhouette (~0.03) is expected for sparse genre text — the sweep is reported honestly
   rather than tuned away.
4. **Neighbours** — cosine similarity over the reduced space powers *More like this* and the
   content signal.
5. **Ranking blend** — a weighted sum of content, cluster, mood, Bayesian rating, novelty,
   recency, locale affinity and a diversity term, normalised so the weights always sum to 1:

   ```python
   content 0.38 · cluster 0.10 · mood 0.16 · rating 0.14
   novelty 0.05 · recency 0.04 · locale 0.08 · diversity 0.05
   ```

6. **Mood vector** — four sliders (fun, adrenaline, tension, emotion) scored per title; cosine
   against your mood target.
7. **Location affinity** — a fully offline gazetteer plus country hints resolve free-text places
   ("Samalkha, Haryana") to coordinates; haversine distance to filming locations becomes the
   locale signal. No network, no geocoding API.
8. **Bayesian rating** — `(v·R + m·C) / (v + m)` with prior mean 7.2 and weight 60, so a 9.3 with
   one vote can't outrank an 8.7 with thousands.
9. **MMR re-ranking** — maximal marginal relevance keeps a row from filling up with near-duplicates.
10. **Cold start** — with no seed, mood or filter, the engine weights rating (0.62) and recency
    (0.18) so the honest hits surface instead of an arbitrary slice of the catalogue.

The engine is a singleton (`get_engine()`), fits on first request, and caches to
`models/` (`tfidf_vectorizer.pkl`, `svd_model.pkl`, `cluster_model.pkl`, `cosine_similarity.npy`,
`model_meta.json`). Per-user state is a small JSON file under `models/users/`.

Retrain from scratch and print a report:

```bash
.venv-linux/bin/python -m src.train --report
```

---

## HTTP API

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/` | The dashboard |
| `GET` | `/api/bootstrap` | Hero slides, shelves, full catalogue, stats, profile, clusters, moods |
| `GET` | `/api/catalog?kind=movie\|series` | Flat catalogue for filters and selects |
| `GET` | `/api/feed?id=<shelf>&origin=<place>` | One shelf, generated on demand |
| `GET` | `/api/search?q=` | Title search |
| `GET` | `/api/recommend` | Ranked recommendations (see parameters below) |
| `GET` | `/api/movie/<slug>` | Detail: metadata, backdrop, explanation parts, similar titles |
| `GET` | `/api/clusters` | Cluster summary |
| `POST` | `/api/interact` | Record `view\|hover\|like\|unlike\|add\|play\|skip` |
| `GET` | `/api/profile` · `/api/stats` · `/healthz` | Taste profile, model stats, liveness |

`/api/recommend` accepts:

```
seed, mood (4 CSV floats), genre, era (1990s|classic|new),
origin, kind, n (1–48), diversify (0|1), personalised (0|1),
w_content, w_cluster, w_mood, w_rating, w_novelty, w_recency, w_locale
```

Every response includes the ranked items (with per-item `explain.parts`) plus the weights,
mood vector, resolved origin coordinates and the current profile.

Anonymous users are scoped by an httponly `mh_uid` cookie — no accounts, no server-side
personal data.

---

## Layout

```
MovieHub/
├── app/
│   ├── app.py                 # Flask app + all routes
│   ├── data/catalog.json      # 138 titles (128 movies, 10 series)
│   ├── templates/index.html   # page shell
│   └── static/
│       ├── css/moviehub.css   # design system
│       ├── js/app.js           # SPA controller
│       ├── fonts/             # Anton, Bebas Neue, Inter (self-hosted)
│       ├── posters/           # 138 × 420×630 WebP
│       ├── backdrops/         # 12 × 1600×900 WebP
│       └── img/               # avatar
├── src/
│   ├── moviehub_ml.py         # engine: TF-IDF, SVD, k-means, ranking, locale
│   └── train.py               # CLI training + report
├── scripts/build_assets.py    # poster/backdrop thumbnail pipeline
├── models/                    # fitted artefacts + per-user JSON
├── data/                      # source CSV (the original CLI dataset)
└── run.sh
```

Artwork lives in `app/static/posters` (420×630 WebP, quality 84) and
`app/static/backdrops` (1600×900). `scripts/build_assets.py` regenerates the whole set from
the source images in `image-search/`.

---

## Notes

* **MovieHub recommends; it does not play.** There is no video, no stream, no trailer stub — the
  whole surface exists to gather signals and explain rankings. That is why the hero button reads
  *Why this pick* and not *Play*.
* `data/raw/movies.csv` is the original 100-row Indian-cinema dataset used by the first CLI
  version of this project. The web app serves the larger `app/data/catalog.json` instead.
* The UI ships self-hosted fonts and no external requests; it renders identically offline.
* `prefers-reduced-motion` disables the hero autoplay, shelf smooth-scrolling and reveal
  animations.
* Legacy notebooks and reports from the CLI era are kept in `notebooks/`, `reports/` and
  `results/`.
