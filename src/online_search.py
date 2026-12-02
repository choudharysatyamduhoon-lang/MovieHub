import os
import re
import urllib.parse
from functools import lru_cache
import requests

HEADERS = {
    "User-Agent": "MovieRecommenderApp/1.0 (https://github.com/example/movie-recommender)"
}
REQUEST_TIMEOUT = 8

# Maps normalized genre keywords found in Wikipedia categories/extracts to canonical genre labels.
GENRE_KEYWORDS = [
    ("science fiction", "Sci-Fi"),
    ("sci-fi", "Sci-Fi"),
    ("action", "Action"),
    ("adventure", "Adventure"),
    ("comedy", "Comedy"),
    ("romantic comedy", "Comedy"),
    ("crime", "Crime"),
    ("heist", "Crime"),
    ("drama", "Drama"),
    ("fantasy", "Fantasy"),
    ("horror", "Horror"),
    ("supernatural", "Horror"),
    ("musical", "Music"),
    ("music", "Music"),
    ("mystery", "Mystery"),
    ("detective", "Mystery"),
    ("romance", "Romance"),
    ("romantic", "Romance"),
    ("sport", "Sport"),
    ("sports", "Sport"),
    ("thriller", "Thriller"),
    ("suspense", "Thriller"),
    ("war", "War"),
    ("animation", "Animation"),
    ("animated", "Animation"),
    ("biography", "Biography"),
    ("biographical", "Biography"),
    ("documentary", "Documentary"),
    ("family", "Family"),
    ("superhero", "Action"),
]


def _imdb_suggest(query, limit=8):
    """Query IMDb's keyless public suggestion endpoint for feature films."""
    cleaned = (query or "").strip()
    if not cleaned:
        return []

    first_alnum = next((ch.lower() for ch in cleaned if ch.isalnum()), None)
    if not first_alnum:
        return []

    slug = urllib.parse.quote(re.sub(r"\s+", "_", cleaned.lower()))
    url = f"https://v3.sg.media-imdb.com/suggestion/{first_alnum}/{slug}.json"

    try:
        resp = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT)
        resp.raise_for_status()
        items = resp.json().get("d", [])
    except Exception:
        return []

    movies = []
    for item in items:
        item_id = item.get("id", "")
        qid = item.get("qid")
        q_type = item.get("q")
        if not item_id.startswith("tt"):
            continue
        if qid != "movie" and q_type not in ("feature", "TV movie"):
            continue

        raw_title = (item.get("l") or "").strip()
        if not raw_title:
            continue
        year = item.get("y")
        display_title = f"{raw_title} ({year})" if year else raw_title
        poster = (item.get("i") or {}).get("imageUrl", "")
        movies.append(
            {
                "title": display_title,
                "raw_title": raw_title,
                "year": year,
                "imdb_id": item_id,
                "cast": item.get("s", ""),
                "poster": poster,
                "genres": f"{year} Movie" if year else "Online Movie",
                "source": "online",
            }
        )
        if len(movies) >= limit:
            break

    return movies


def _tmdb_search(query, api_key, limit=8):
    """Search movies via TMDB v3 API when TMDB_API_KEY is configured."""
    try:
        resp = requests.get(
            "https://api.themoviedb.org/3/search/movie",
            params={"api_key": api_key, "query": query, "include_adult": "false"},
            headers=HEADERS,
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        results = resp.json().get("results", [])
    except Exception:
        return []

    movies = []
    for item in results[:limit]:
        raw_title = (item.get("title") or "").strip()
        if not raw_title:
            continue
        release_date = item.get("release_date") or ""
        year = release_date[:4] if len(release_date) >= 4 else None
        display_title = f"{raw_title} ({year})" if year else raw_title
        poster_path = item.get("poster_path")
        movies.append(
            {
                "title": display_title,
                "raw_title": raw_title,
                "year": year,
                "tmdb_id": item.get("id"),
                "poster": f"https://image.tmdb.org/t/p/w342{poster_path}" if poster_path else "",
                "genres": f"{year} Movie" if year else "Online Movie",
                "source": "online",
            }
        )
    return movies


def search_online_movies(query, limit=8):
    """Search online movies without requiring an API key (uses TMDB if TMDB_API_KEY is set)."""
    cleaned = (query or "").strip()
    if len(cleaned) < 2:
        return []

    tmdb_key = os.environ.get("TMDB_API_KEY", "").strip()
    if tmdb_key:
        results = _tmdb_search(cleaned, tmdb_key, limit=limit)
        if results:
            return results

    return _imdb_suggest(cleaned, limit=limit)


def _clean_wiki_film_title(title):
    """Convert Wikipedia titles like 'Ad Astra (film)' or 'Denizen (2010 film)' into clean labels."""
    title = re.sub(r"\s*\((\d{4})\s+film\)$", r" (\1)", title)
    title = re.sub(r"\s*\(film\)$", "", title)
    return title.strip()


def _shorten_extract(text, max_chars=340):
    """Return the first 2-3 sentences of a Wikipedia intro extract."""
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if not cleaned:
        return ""
    if len(cleaned) <= max_chars:
        return cleaned
    clipped = cleaned[:max_chars]
    last_dot = clipped.rfind(". ")
    if last_dot > 80:
        return clipped[: last_dot + 1]
    return clipped.rstrip() + "..."


def _extract_genres(categories, intro_text):
    """Extract canonical genres and genre-specific Wikipedia categories."""
    found = []
    genre_categories = []

    for cat in categories:
        low = cat.lower()
        if "films" in low:
            for kw, label in GENRE_KEYWORDS:
                if kw in low:
                    if label not in found:
                        found.append(label)
                    if cat not in genre_categories and "american films" not in low and "indian films" not in low:
                        genre_categories.append(cat)

    # Supplement from the opening sentence if categories were sparse
    first_sentence = (intro_text or "").split(".")[0].lower()
    for kw, label in GENRE_KEYWORDS:
        if kw in first_sentence and label not in found:
            found.append(label)

    return found[:5], genre_categories


@lru_cache(maxsize=64)
def _fetch_wikipedia_details(raw_title, year=None):
    """Fetch plot summary, genres, poster fallback, and same-genre online films from Wikipedia."""
    search_term = f"{raw_title} {year} film" if year else f"{raw_title} film"
    try:
        info = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrsearch": search_term,
                "gsrlimit": 1,
                "prop": "extracts|categories|pageimages",
                "exintro": True,
                "explaintext": True,
                "cllimit": 50,
                "pithumbsize": 400,
                "format": "json",
            },
            headers=HEADERS,
            timeout=REQUEST_TIMEOUT,
        )
        info.raise_for_status()
        pages = info.json().get("query", {}).get("pages", {})
        if not pages:
            return None
        page = next(iter(pages.values()), {})
    except Exception:
        return None

    page_title = page.get("title", "")
    extract = page.get("extract", "")
    categories = [c.get("title", "") for c in page.get("categories", [])]
    genres, genre_cats = _extract_genres(categories, extract)
    wiki_poster = (page.get("thumbnail") or {}).get("source", "")

    online_recs = []
    seen_lower = {raw_title.lower(), page_title.lower()}
    if genre_cats:
        try:
            cm = requests.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "categorymembers",
                    "cmtitle": genre_cats[0],
                    "cmtype": "page",
                    "cmlimit": 12,
                    "format": "json",
                },
                headers=HEADERS,
                timeout=REQUEST_TIMEOUT,
            )
            cm.raise_for_status()
            for member in cm.json().get("query", {}).get("categorymembers", []):
                m_title = member.get("title", "")
                if m_title.startswith(("List of", "Category:", "Portal:")):
                    continue
                cleaned = _clean_wiki_film_title(m_title)
                if cleaned.lower() in seen_lower or raw_title.lower() in cleaned.lower():
                    continue
                seen_lower.add(cleaned.lower())
                online_recs.append(cleaned)
                if len(online_recs) >= 6:
                    break
        except Exception:
            pass

    return {
        "wiki_title": _clean_wiki_film_title(page_title),
        "overview": _shorten_extract(extract),
        "genres": genres,
        "wiki_poster": wiki_poster,
        "online_recommendations": online_recs,
    }


def _get_tmdb_details(query, api_key, tmdb_id=None):
    """Fetch full movie details and recommendations from TMDB when TMDB_API_KEY is set."""
    try:
        if not tmdb_id:
            hits = _tmdb_search(query, api_key, limit=1)
            if not hits:
                return None
            tmdb_id = hits[0].get("tmdb_id")

        resp = requests.get(
            f"https://api.themoviedb.org/3/movie/{tmdb_id}",
            params={"api_key": api_key, "append_to_response": "recommendations,credits"},
            headers=HEADERS,
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
    except Exception:
        return None

    raw_title = (data.get("title") or "").strip()
    if not raw_title:
        return None
    release_date = data.get("release_date") or ""
    year = release_date[:4] if len(release_date) >= 4 else None
    genres = [g["name"] for g in data.get("genres", []) if g.get("name")]
    cast_list = [
        c["name"] for c in (data.get("credits") or {}).get("cast", [])[:3] if c.get("name")
    ]
    recs = []
    for rec in (data.get("recommendations") or {}).get("results", [])[:6]:
        r_title = (rec.get("title") or "").strip()
        if not r_title:
            continue
        r_year = (rec.get("release_date") or "")[:4]
        recs.append(f"{r_title} ({r_year})" if r_year else r_title)

    poster_path = data.get("poster_path")
    return {
        "title": f"{raw_title} ({year})" if year else raw_title,
        "raw_title": raw_title,
        "year": year,
        "genres": genres,
        "genres_text": " ".join(genres),
        "overview": _shorten_extract(data.get("overview", "")),
        "cast": ", ".join(cast_list),
        "poster": f"https://image.tmdb.org/t/p/w342{poster_path}" if poster_path else "",
        "source_label": "Online (TMDB)",
        "online_recommendations": recs,
    }


def get_online_movie_details(query, imdb_id=None, tmdb_id=None):
    """Fetch online movie metadata, genres, summary, and online recommendations."""
    cleaned_query = re.sub(r"\s*\(\d{4}\)$", "", (query or "").strip()).strip()
    year_match = re.search(r"\((\d{4})\)$", (query or "").strip())
    query_year = year_match.group(1) if year_match else None

    if not cleaned_query:
        return None

    tmdb_key = os.environ.get("TMDB_API_KEY", "").strip()
    if tmdb_key:
        tmdb_details = _get_tmdb_details(cleaned_query, tmdb_key, tmdb_id=tmdb_id)
        if tmdb_details:
            return tmdb_details

    candidates = _imdb_suggest(cleaned_query, limit=6)
    chosen = None
    if imdb_id:
        chosen = next((c for c in candidates if c.get("imdb_id") == imdb_id), None)
    if not chosen and query_year:
        chosen = next(
            (c for c in candidates if str(c.get("year") or "") == query_year), None
        )
    if not chosen and candidates:
        chosen = candidates[0]

    raw_title = chosen["raw_title"] if chosen else cleaned_query
    year = chosen["year"] if chosen else query_year
    wiki = _fetch_wikipedia_details(raw_title, year=year)

    if not chosen and not wiki:
        return None

    genres = (wiki or {}).get("genres") or []
    poster = (chosen or {}).get("poster") or (wiki or {}).get("wiki_poster") or ""
    display_title = (chosen or {}).get("title") or (
        f"{raw_title} ({year})" if year else (wiki or {}).get("wiki_title", raw_title)
    )

    return {
        "title": display_title,
        "raw_title": raw_title,
        "year": year,
        "genres": genres,
        "genres_text": " ".join(genres),
        "overview": (wiki or {}).get("overview", ""),
        "cast": (chosen or {}).get("cast", ""),
        "poster": poster,
        "source_label": "Online (IMDb + Wikipedia)",
        "online_recommendations": (wiki or {}).get("online_recommendations", []),
    }
