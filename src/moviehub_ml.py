"""MovieHub recommender engine.

A small but honest machine-learning stack that runs entirely offline:

1.  **Content model** – TF-IDF over a blended "taste document" per title
    (genres + title + decade + catalogue description), L2-normalised so that
    cosine similarity is a single dot product.
2.  **Cluster model** – MiniBatchKMeans over the TF-IDF space, k chosen by
    silhouette score. Gives every title a "taste neighbourhood".
3.  **Audience model** – a 4-D mood vector (fun, adrenaline, tension, emotion)
    per title, plus online-updated user profiles.
4.  **Ranking** – weighted blend of content cosine, cluster affinity, mood
    cosine, Bayesian (IMDb-style) rating prior, recency, novelty and a small
    location affinity term.
5.  **Discovery** – maximum-marginal-relevance reranking so a row is diverse,
    not 12 clones of the same genre.
6.  **Explanations** – per-recommendation breakdown of which signals fired.

Every model is persisted to ``models/`` with pickle/json so the Flask app boots
without retraining.
"""

from __future__ import annotations

import json
import math
import os
import pickle
import re
import time
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_DIR = os.path.join(BASE_DIR, "models")
CATALOG_PATH = os.path.join(BASE_DIR, "app", "data", "catalog.json")

# Bayesian rating prior: a title needs votes before we trust its score.
RATING_PRIOR_MEAN = 7.2
RATING_PRIOR_WEIGHT = 60.0
RATING_VOTES = 4  # pseudo-votes derived from the 0-10 rating

DEFAULT_WEIGHTS: dict[str, float] = {
    "content": 0.38,
    "cluster": 0.10,
    "mood": 0.16,
    "rating": 0.14,
    "novelty": 0.05,
    "recency": 0.04,
    "locale": 0.08,
    "diversity": 0.05,
}

MOOD_LABELS = ["fun", "adrenaline", "tension", "emotion"]

# --------------------------------------------------------------------------- #
# Location handling
# --------------------------------------------------------------------------- #

# Offline gazetteer. Enough coverage for the catalogue plus common cities so the
# distance term works with no network access.
GAZETTEER: dict[str, tuple[float, float]] = {
    "mumbai": (19.076, 72.8777),
    "delhi": (28.6139, 77.209),
    "new delhi": (28.6139, 77.209),
    "kolkata": (22.5726, 88.3639),
    "chennai": (13.0827, 80.2707),
    "bengaluru": (12.9716, 77.5946),
    "bangalore": (12.9716, 77.5946),
    "hyderabad": (17.385, 78.4867),
    "pune": (18.5204, 73.8567),
    "goa": (15.2993, 74.124),
    "jaipur": (26.9124, 75.7873),
    "amritsar": (31.634, 74.8723),
    "lucknow": (26.8467, 80.9462),
    "ahmedabad": (23.0225, 72.5714),
    "chandigarh": (30.7333, 76.7794),
    "dehradun": (30.3165, 78.0322),
    "varanasi": (25.3176, 82.9739),
    "coimbatore": (11.0168, 76.9558),
    "kochi": (9.9312, 76.2673),
    "kanyakumari": (8.0883, 77.5385),
    "ladakh": (34.1526, 77.577),
    "leh": (34.1526, 77.577),
    "kashmir": (33.7782, 76.5762),
    "srinagar": (34.0837, 74.7973),
    "haryana": (29.0588, 76.0856),
    "panipat": (29.3909, 76.9635),
    "samalkha": (29.2333, 77.0),
    "karnal": (29.6857, 76.9905),
    "gurugram": (28.4595, 77.0266),
    "tamil nadu": (11.1271, 78.6569),
    "karnataka": (15.3173, 75.7139),
    "punjab": (31.1471, 75.3412),
    "maharashtra": (19.7515, 75.7139),
    "gujarat": (22.2587, 71.1924),
    "rajasthan": (27.0238, 74.2179),
    "uttar pradesh": (26.8467, 80.9462),
    "west bengal": (22.9868, 87.855),
    "kerala": (10.8505, 76.2711),
    "london": (51.5072, -0.1276),
    "edinburgh": (55.9533, -3.1883),
    "glasgow": (55.8642, -4.2518),
    "manchester": (53.4808, -2.2426),
    "paris": (48.8566, 2.3522),
    "berlin": (52.52, 13.405),
    "prague": (50.0755, 14.4378),
    "venice": (45.4408, 12.3155),
    "rome": (41.9028, 12.4964),
    "dubai": (25.2048, 55.2708),
    "istanbul": (41.0082, 28.9784),
    "sydney": (-33.8688, 151.2093),
    "melbourne": (-37.8136, 144.9631),
    "auckland": (-36.8485, 174.7633),
    "wellington": (-41.2865, 174.7762),
    "new york": (40.7128, -74.006),
    "new york city": (40.7128, -74.006),
    "newark": (40.7357, -74.1724),
    "boston": (42.3601, -71.0589),
    "los angeles": (34.0522, -118.2437),
    "san francisco": (37.7749, -122.4194),
    "new mexico": (34.5199, -105.8701),
    "los alamos": (35.8801, -106.3031),
    "ohio": (40.4173, -82.9071),
    "mansfield": (40.7584, -82.5157),
    "illinois": (40.6331, -89.3985),
    "chicago": (41.8781, -87.6298),
    "atlanta": (33.749, -84.388),
    "montreal": (45.5019, -73.5674),
    "vancouver": (49.2827, -123.1207),
    "toronto": (43.6532, -79.3832),
    "mexico city": (19.4326, -99.1332),
    "las vegas": (36.1699, -115.1398),
    "kathmandu": (27.7172, 85.324),
    "lahore": (31.5204, 74.3587),
    "islamabad": (33.6844, 73.0479),
    "dhaka": (23.8103, 90.4125),
    "colombo": (6.9271, 79.8612),
    "singapore": (1.3521, 103.8198),
    "kuala lumpur": (3.139, 101.6869),
    "hong kong": (22.3193, 114.1694),
    "seoul": (37.5665, 126.978),
    "tokyo": (35.6762, 139.6503),
    "cairo": (30.0444, 31.2357),
    "nairobi": (-1.2921, 36.8219),
    "cape town": (-33.9249, 18.4241),
    "johannesburg": (-26.2041, 28.0473),
    "rio de janeiro": (-22.9068, -43.1729),
    "sao paulo": (-23.5505, -46.6333),
    "reykjavik": (64.1466, -21.9426),
    "vienna": (48.2082, 16.3738),
    "amsterdam": (52.3676, 4.9041),
    "brussels": (50.8503, 4.3517),
    "warsaw": (52.2297, 21.0122),
    "moscow": (55.7558, 37.6173),
    "beijing": (39.9042, 116.4074),
    "shanghai": (31.2304, 121.4737),
    "sydney olympic park": (-33.847, 151.063),
}

# Extra keyword → region hints so "Bhuj, Gujarat" works even without a gazetteer
# entry, and so an unknown city can still match by state/country.
COUNTRY_HINTS: dict[str, tuple[float, float]] = {
    "india": (20.5937, 78.9629),
    "usa": (37.0902, -95.7129),
    "united states": (37.0902, -95.7129),
    "uk": (55.3781, -3.436),
    "england": (52.3555, -1.1743),
    "scotland": (56.4907, -4.2026),
    "hungary": (47.1625, 19.5033),
    "iceland": (64.9631, -19.0208),
    "jordan": (30.5852, 36.2384),
    "morocco": (31.7917, -7.0926),
    "malta": (35.9375, 14.3754),
    "namibia": (-22.9576, 18.4904),
    "south korea": (35.9078, 127.7669),
    "new zealand": (-40.9006, 174.886),
    "canada": (56.1304, -106.3468),
    "australia": (-25.2744, 133.7751),
    "germany": (51.1657, 10.4515),
    "france": (46.2276, 2.2137),
    "italy": (41.8719, 12.5674),
    "spain": (40.4637, -3.7492),
    "mexico": (23.6345, -102.5528),
    "china": (35.8617, 104.1954),
    "japan": (36.2048, 138.2529),
    "pakistan": (30.3753, 69.3451),
    "malaysia": (4.2105, 101.9758),
    "czech republic": (49.8175, 15.473),
    "italy": (41.8719, 12.5674),
}


def haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Great-circle distance in km."""
    lat1, lon1 = a
    lat2, lon2 = b
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(h)))


def resolve_place(query: str) -> tuple[float, float] | None:
    """Turn free text like ``Samalkha, Haryana`` into coordinates, offline."""
    if not query:
        return None
    cleaned = re.sub(r"[^a-z0-9, ]", " ", query.lower())
    parts = [p.strip() for p in cleaned.split(",") if p.strip()]
    for part in [cleaned.strip()] + parts:
        if part in GAZETTEER:
            return GAZETTEER[part]
        for key, coords in GAZETTEER.items():
            if part == key or part.startswith(key + " ") or key in part.split():
                return coords
    for part in [cleaned.strip()] + parts:
        for key, coords in COUNTRY_HINTS.items():
            if key in part:
                return coords
    return None


def place_of(loc: Any) -> tuple[float, float] | None:
    """Normalise a catalogue ``locs`` entry to coordinates."""
    if isinstance(loc, (list, tuple)) and len(loc) >= 2 and all(
        isinstance(v, (int, float)) for v in loc[:2]
    ):
        # [lat, lon] pair, but list-of-strings locations are also lists...
        lat, lon = float(loc[0]), float(loc[1])
        if -90 <= lat <= 90 and -180 <= lon <= 180:
            return (lat, lon)
        return None
    if isinstance(loc, str):
        return resolve_place(loc)
    return None


# --------------------------------------------------------------------------- #
# Data objects
# --------------------------------------------------------------------------- #


@dataclass
class Title:
    slug: str
    name: str
    year: int
    genres: list[str]
    rating: float
    moods: list[float]
    locations: list[Any] = field(default_factory=list)
    cluster: int = -1
    poster: str = ""
    description: str = ""
    kind: str = "movie"

    @property
    def decade(self) -> str:
        return f"{(self.year // 10) * 10}s"

    @property
    def mood_vector(self) -> np.ndarray:
        return np.asarray(self.moods, dtype=float)

    def to_dict(self) -> dict[str, Any]:
        return {
            "slug": self.slug,
            "title": self.name,
            "year": self.year,
            "genres": self.genres,
            "rating": self.rating,
            "cluster": self.cluster,
            "poster": self.poster,
            "description": self.description,
            "kind": self.kind,
            "moods": self.moods,
        }


def _slug_from_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


# Hand-written catalogue copy so the TF-IDF space has natural language to chew
# on instead of bare genre tokens.
DESCRIPTIONS: dict[str, str] = {
    "sholay": "Two small-time crooks are hired by a retired police officer to capture a ruthless bandit in a dusty village.",
    "mother-india": "A peasant woman raises her sons against famine and exploitation, sacrificing everything for the land.",
    "mughal-e-azam": "A prince defies the Mughal empire and wages war for the woman he loves.",
    "deewaar": "Two brothers take opposite sides of the law on the streets of Bombay.",
    "guide": "A tour guide falls for a married dancer and reinvents himself as a holy man.",
    "andaz-apna-apna": "Two penniless conmen chase an heiress and end up in a comedy of mistaken identity.",
    "ddlj": "A London-raised Indian boy falls for a traditional girl whose father will only let her marry a farmer.",
    "k3g": "An adopted son is banished by his father and years later returns to reunite the family.",
    "lagaan": "Villagers under colonial rule wager their future on a cricket match against English officers.",
    "taare-zameen-par": "A dyslexic child is misunderstood at school until an art teacher sees his mind.",
    "3-idiots": "Three engineering students rebel against a system that prizes marks over curiosity.",
    "swades": "A NASA engineer returns to his village and finds a purpose bigger than his career.",
    "rang-de-basanti": "Students stage a play about revolution and awaken their own political conscience.",
    "dil-chahta-hai": "Three friends grow up and fall in and out of love in an honest look at modern friendship.",
    "pk": "An alien lands on Earth and questions religious dogma while searching for his remote.",
    "bajrangi-bhaijaan": "A gentle man escorts a mute Pakistani girl home across a hostile border.",
    "sultan": "A small-town wrestler rebuilds himself after loss to win back the woman he loves.",
    "chak-de-india": "A disgraced coach assembles a divided women's hockey team and takes them to the world cup.",
    "dangal": "A former wrestler trains his daughters to become India's first women's wrestling champions.",
    "queen": "A jilted bride takes the honeymoon trip alone and discovers who she is.",
    "barfi": "A deaf-mute boy in Darjeeling and a runaway bride drift together in a wordless romance.",
    "kahaani": "A pregnant woman searches Kolkata for her missing husband and unearths a conspiracy.",
    "drishyam": "A cinema-loving father choreographs an elaborate alibi to protect his family.",
    "andhadhun": "A blind pianist witnesses a murder and must stay convincing to survive.",
    "gully-boy": "A boy from Dharavi finds his voice as a street rapper and battles for a way out.",
    "uri": "An Indian special forces team plans a covert retaliation across the border.",
    "drishyam-2": "A family's carefully built alibi starts to fracture under a fresh investigation.",
    "haider": "A man returns to Kashmir to avenge his father and loses himself in the conflict.",
    "udta-punjab": "Four lives collide as a singer, a cop, a migrant labourer and a doctor fight a drug epidemic.",
    "pink": "Three young women face a courtroom battle over consent and reputation.",
    "badla": "A lawyer interrogates a woman about a murder as the alibi shifts every time she speaks.",
    "raazi": "A young woman marries into a Pakistani military family as an undercover agent.",
    "talaash": "A detective investigating an accident is pulled into the city's ghostly nightlife.",
    "special-26": "A gang of conmen pose as tax officials and rob the powerful in broad daylight.",
    "a-wednesday": "An anonymous man calls the police commissioner with a warning and a deadline.",
    "bhool-bhulaiyaa": "A psychiatrist is called back from America to cure a haunted palace's curse.",
    "hera-pheri": "Three broke men get tangled in a kidnapping plan that goes sideways.",
    "welcome": "A man falls for a gangster's sister and has to win over her unhinged uncles.",
    "golmaal": "Four mismatched friends move into a mansion and turn it into a disaster zone.",
    "chupke-chupke": "A professor disguises himself as a servant to win over his wife's family.",
    "padosan": "A shy man enlists a music teacher to help him woo the neighbour he loves.",
    "amar-akbar-anthony": "Three brothers separated at birth are raised in different faiths and reunited.",
    "don-1978": "An undercover officer infiltrates a crime syndicate and impersonates its boss.",
    "don-2": "A criminal mastermind targets Berlin's underworld while the police close in.",
    "krrish": "A boy with extraordinary powers becomes a masked superhero to save his father.",
    "ra-one": "A video-game villain escapes into the real world to hunt its creator.",
    "munna-bhai-mbbs": "A Mumbai don enrols in medical school and befriends a patient with a terminal illness.",
    "lage-raho-munna-bhai": "A don learns Gandhi's philosophy and starts an honest call-in radio show.",
    "my-name-is-khan": "A Muslim man with Asperger's crosses America to tell his wife's story.",
    "karan-arjun": "Two brothers are murdered and reborn to avenge their mother.",
    "gadar": "A truck driver smuggles his Pakistani wife back across the partition border.",
    "jab-we-met": "A feisty runaway drags a bored businessman across India and back into her life.",
    "kal-ho-naa-ho": "A dying man plays matchmaker for the woman he loves in New York.",
    "veer-zaara": "A Pakistani lawyer fights to reunite an Indian soldier with his lost love.",
    "rockstar": "A boy chases a girl, loses her, and turns heartbreak into rock music.",
    "aashiqui-2": "A rising singer and his self-destructive mentor destroy themselves in love.",
    "sanju": "A film star's rise, addictions and redemption told across decades.",
    "kesari": "Twenty-one Sikh soldiers hold a fort against thousands of tribal warriors.",
    "tanhaji": "A Maratha warrior leads a secret mission to reclaim a fortress.",
    "bhuj": "A squadron races to rebuild an airfield under fire during a war.",
    "paan-singh-tomar": "A champion steeplechase runner becomes a deadly dacoit in the Chambal ravines.",
    "ms-dhoni": "A small-town ticket collector becomes India's most decorated cricket captain.",
    "bhaag-milkha-bhaag": "A partition survivor becomes India's fastest runner on a road of tragedy.",
    "october": "A hotel intern tends to a colleague in a coma and falls into quiet love.",
    "udaan": "A boy leaves a boarding school to chase a dream his father has forbidden.",
    "masaan": "A young man's grief and a girl's guilt cross on the ghats of Varanasi.",
    "lunchbox": "A misdelivered lunchbox begins a letter-writing romance between strangers.",
    "newton": "An honest polling officer holds an election guarded by armed rebels.",
    "article-15": "A big-city cop investigates the death of three girls in a caste-stratified village.",
    "baahubali-the-beginning": "A boy raised under a waterfall discovers the kingdom stolen from his father.",
    "baahubali-2": "A prince storms an empire to restore his mother to the throne.",
    "rrr": "Two revolutionaries from different worlds collide in colonial India.",
    "kgf-chapter-2": "A gold baron's enforcer becomes the most feared man in the mines.",
    "pushpa": "A labourer rises through a red-sanders smuggling empire to become its king.",
    "vikram": "A black-ops agent comes out of retirement after a witness before a chain of murders.",
    "jai-bhim": "A lawyer fights an entire police system to win justice for a tribal woman.",
    "soorarai-pottru": "A village boy fights the airline monopoly to make flying affordable.",
    "super-deluxe": "Four lives spiral through one chaotic day in Chennai.",
    "asuran": "A farmer's family is pushed into a blood feud over land.",
    "ratsasan": "A cop hunts a serial killer targeting schoolgirls.",
    "96": "Two school sweethearts meet at a high school reunion and relive a love left unfinished.",
    "premam": "A young man falls in love three times across a decade of growing up.",
    "bangalore-days": "Three cousins chase their dreams and relationships in Bangalore.",
    "kantara": "A tribal hero defies a divine forest spirit and an encroaching landlord.",
    "lucia": "An insomniac takes a dream-inducing pill and begins to lose the difference between worlds.",
    "eega": "A murdered man is reborn as a fly and takes revenge on his killer.",
    "arjun-reddy": "A brilliant medical student self-destructs after losing the woman he loves.",
    "jersey": "A retired cricketer returns to the game for his son.",
    "vada-chennai": "A gangster's rise and a police raid fold into one man's betrayal.",
    "rocketry": "An ISRO scientist is framed in an espionage scandal and fights for a decade to clear his name.",
    "kaithi": "An ex-convict out of prison for one day must get a police unit through a trap.",
    "thani-oruvan": "A brilliant civilian fights a genius criminal who has policed the police.",
    "master": "A professor and a prisoner clash over juvenile justice and revenge.",
    "vikram-vedha": "A cop hears a criminal's life story and starts doubting his own side.",
    "enthiran": "A scientist builds a robot that falls in love, with catastrophic results.",
    "raya-and-the-last-dragon": "A warrior girl searches the divided lands for the last dragon to stop an ancient plague.",
    "dune-part-two": "A prince unites with the desert people to avenge his family and claim the throne.",
    "oppenheimer": "The physicist leading the Manhattan Project reckons with the world he has built.",
    "interstellar": "A pilot flies through a wormhole to find a new home for humanity.",
    "inception": "Thieves enter dreams to steal secrets and are asked to plant an idea instead.",
    "blade-runner-2049": "A cop who hunts rogue replicants uncovers a secret that changes what he is.",
    "the-batman": "A masked detective follows a serial killer into the rot at Gotham's heart.",
    "the-dark-knight": "A vigilante, a prosecutor and an anarchist fight for the soul of a city.",
    "spider-verse": "A teenage hero discovers a multiverse of other Spider-people.",
    "no-way-home": "A superhero's broken spell tears open the multiverse.",
    "john-wick": "A retired hitman returns to the underworld to avenge his dog.",
    "mad-max-fury-road": "A drifter and a renegade commander flee a warlord across a desert wasteland.",
    "gladiator": "A betrayed Roman general becomes a gladiator and climbs back toward his enemy.",
    "everything-everywhere": "A laundromat owner must connect with parallel-universe versions of herself to save existence.",
    "parasite": "A struggling family infiltrates a wealthy household and finds something in the basement.",
    "top-gun-maverick": "A maverick pilot returns to train the next generation for an impossible mission.",
    "avatar-way-of-water": "A family of Na'vi take refuge with the reef people as invaders return.",
    "deadpool": "A mercenary with a mouth and a healing factor takes revenge in the most obnoxious way possible.",
    "arrival": "A linguist learns an alien language and starts seeing time differently.",
    "shawshank": "An innocent banker survives decades in prison and plots an impossible escape.",
    "pulp-fiction": "Hitmen, a boxer and a gangster's wife cross paths in a braided crime story.",
    "the-matrix": "A hacker discovers the world is a simulation and becomes its most wanted man.",
    "la-la-land": "A jazz pianist and an aspiring actress fall in love and out of each other's futures.",
    "spirited-away": "A girl works in a bathhouse for spirits to rescue her parents.",
    "titanic": "A poor artist and a rich girl fall in love on a doomed ocean liner.",
    "casino-royale": "A new 007 accepts a high-stakes poker game against a banker to terror.",
    "whiplash": "A young drummer and a sadistic teacher push each other past the edge.",
    "get-out": "A young Black man visits his girlfriend's family and discovers a horrifying secret.",
    "grand-budapest": "A legendary concierge and his lobby boy chase a stolen painting and a family fortune.",
    "joker": "A failed comedian in a decaying city turns into an anarchic symbol.",
    "knives-out": "A detective sorts a family of suspects after a novelist dies.",
    "the-godfather": "The youngest son of a crime family takes up his father's empire.",
    "barbie": "A doll leaves Barbieland and discovers the real world.",
    "baahubali-the-beginning": "A boy raised under a waterfall discovers the kingdom stolen from his father.",
}


# --------------------------------------------------------------------------- #
# Time-of-day signal used by the mood slider default
# --------------------------------------------------------------------------- #


def daytime_mood(weights: dict[str, float] | None = None) -> dict[str, float]:
    """Return a light/dark split that shifts with the clock."""
    now = time.localtime()
    hour = now.tm_hour
    if 5 <= hour < 12:
        opening = 0.7
        closing = 0.3
    elif 12 <= hour < 17:
        opening = 0.55
        closing = 0.45
    elif 17 <= hour < 22:
        opening = 0.35
        closing = 0.65
    else:
        opening = 0.15
        closing = 0.85
    dark_share = sum(
        max(0.0, min(1.0, float(v))) for v in (weights or {}).values()
    ) / max(1, len(weights or {}))
    return {
        "dark": round(closing * 0.7 + dark_share * 0.3, 4),
        "light": round(opening * 0.7 + (1 - dark_share) * 0.3, 4),
    }


# --------------------------------------------------------------------------- #
# User state (online learning, persisted to json)
# --------------------------------------------------------------------------- #


@dataclass
class UserState:
    """A tiny online-learning profile that updates as the user clicks."""

    interactions: list[dict[str, Any]] = field(default_factory=list)
    liked: list[str] = field(default_factory=list)
    disliked: list[str] = field(default_factory=list)
    history: list[str] = field(default_factory=list)
    mood_weights: dict[str, float] = field(default_factory=dict)
    genres: dict[str, float] = field(default_factory=dict)
    created: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "interactions": self.interactions[-200:],
            "liked": self.liked[-200:],
            "disliked": self.disliked[-200:],
            "history": self.history[-200:],
            "mood_weights": self.mood_weights,
            "genres": self.genres,
            "created": self.created,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "UserState":
        return cls(
            interactions=list(data.get("interactions") or []),
            liked=list(data.get("liked") or []),
            disliked=list(data.get("disliked") or []),
            history=list(data.get("history") or []),
            mood_weights=dict(data.get("mood_weights") or {}),
            genres=dict(data.get("genres") or {}),
            created=float(data.get("created") or time.time()),
        )

    @property
    def seen(self) -> set[str]:
        return set(self.history)


def user_store_path(user_id: str) -> str:
    safe = re.sub(r"[^a-zA-Z0-9_-]", "", user_id or "guest") or "guest"
    return os.path.join(MODEL_DIR, "users", f"{safe}.json")


def load_user(user_id: str) -> UserState:
    path = user_store_path(user_id)
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return UserState.from_dict(json.load(fh))
        except Exception:
            pass
    return UserState()


def save_user(user_id: str, state: UserState) -> None:
    path = user_store_path(user_id)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(state.to_dict(), fh, indent=1)


# --------------------------------------------------------------------------- #
# The engine
# --------------------------------------------------------------------------- #


class MovieHubEngine:
    """Loads the catalogue, fits the offline models and serves recommendations."""

    def __init__(self, catalog_path: str = CATALOG_PATH, model_dir: str = MODEL_DIR):
        self.catalog_path = catalog_path
        self.model_dir = model_dir
        self.titles: list[Title] = []
        self.by_slug: dict[str, Title] = {}
        self.vectorizer: TfidfVectorizer | None = None
        self.tfidf_matrix = None
        self.cluster_model: MiniBatchKMeans | None = None
        self.svd: TruncatedSVD | None = None
        self.embedding = None
        self.centroids = None
        self.k = 0
        self.k_scores: dict[int, float] = {}
        self.silhouette = 0.0
        self.variance_ratio = 0.0
        self.series: dict[str, dict[str, Any]] = {}
        self.weights = dict(DEFAULT_WEIGHTS)
        self._load_catalog()
        self.embedding_moods = np.array([t.mood_vector for t in self.titles], dtype=float)
        self._fit()

    # ---------------------------------------------------------------- loading
    def _load_catalog(self) -> None:
        with open(self.catalog_path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        self.raw = data
        series_map = data.get("series") or {}
        self.series = series_map

        for slug, name in data["titles"].items():
            title = Title(
                slug=slug,
                name=name,
                year=int(data["years"][slug]),
                genres=list(data["genres"][slug]),
                rating=float(data["ratings"][slug]),
                moods=list(data["moods"][slug]),
                locations=list(data["locs"].get(slug, [])),
                poster=slug,
                description=DESCRIPTIONS.get(slug, " ".join(data["genres"][slug])),
                kind="series" if slug in series_map else "movie",
            )
            self.titles.append(title)
            self.by_slug[slug] = title

        # Series get their own title rows so they show up in recommendations.
        for slug, meta in series_map.items():
            title = Title(
                slug=slug,
                name=meta.get("title", slug),
                year=int(meta.get("year") or 0),
                genres=list(meta.get("genres") or []),
                rating=float(meta.get("rating") or 7.5),
                moods=meta.get("moods") or [0.4, 0.5, 0.6, 0.55],
                locations=[],
                poster=meta.get("poster", slug),
                description=meta.get("blurb", ""),
                kind="series",
            )
            self.titles.append(title)
            self.by_slug[slug] = title

        self.embedding_moods = np.array([t.mood_vector for t in self.titles], dtype=float)

    # -------------------------------------------------------------- training
    def _documents(self) -> list[str]:
        docs = []
        for t in self.titles:
            genre_text = (" ".join(t.genres) + " ") * 2
            docs.append(
                " ".join(
                    [
                        t.name.lower(),
                        t.name.lower(),
                        genre_text,
                        genre_text,
                        t.decade,
                        str(t.year),
                        t.description.lower(),
                    ]
                )
            )
        return docs

    def _fit(self) -> None:
        docs = self._documents()
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(docs)

        # Dimensionality reduction: TF-IDF here is sparse and high-dimensional.
        n_components = min(60, max(4, self.tfidf_matrix.shape[1] // 6))
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        self.embedding = self.svd.fit_transform(self.tfidf_matrix)
        self.variance_ratio = float(self.svd.explained_variance_ratio_.sum())

        self._fit_clusters()

    def _cluster_candidates(self) -> list[int]:
        n = len(self.titles)
        players = [k for k in (4, 5, 6, 7, 8, 9, 10) if k < n]
        return players or [2]

    def _fit_clusters(self) -> None:
        best_k, best_score, best_model, all_scores = 0, -1.0, None, {}
        for k in self._cluster_candidates():
            model = MiniBatchKMeans(
                n_clusters=k,
                random_state=42,
                n_init=10,
                batch_size=32,
                max_iter=300,
            )
            labels = model.fit_predict(self.tfidf_matrix)
            try:
                score = float(silhouette_score(self.tfidf_matrix, labels, metric="cosine"))
            except Exception:
                score = -1.0
            all_scores[k] = round(score, 4)
            if score > best_score:
                best_k, best_score, best_model = k, score, model

        self.k = best_k or 5
        self.cluster_model = best_model
        self.silhouette = round(best_score, 4) if best_score > -1 else 0.0
        self.k_scores = all_scores

        labels = self.cluster_model.labels_
        self.centroids = self.cluster_model.cluster_centers_
        for title, label in zip(self.titles, labels):
            title.cluster = int(label)

    # --------------------------------------------------------------- cluster
    def cluster_summary(self) -> list[dict[str, Any]]:
        """Human-readable profile of each learned cluster."""
        out = []
        for cid in range(self.k):
            members = [t for t in self.titles if t.cluster == cid]
            if not members:
                continue
            genre_counts: dict[str, int] = {}
            for t in members:
                for g in t.genres:
                    genre_counts[g] = genre_counts.get(g, 0) + 1
            top_genres = sorted(genre_counts.items(), key=lambda x: -x[1])[:3]
            moods = np.mean([t.mood_vector for t in members], axis=0)
            avg_rating = round(float(np.mean([t.rating for t in members])), 2)
            avg_year = int(np.mean([t.year for t in members]))
            out.append(
                {
                    "id": cid,
                    "size": len(members),
                    "top_genres": [g for g, _ in top_genres],
                    "mood": {label: round(float(v), 2) for label, v in zip(MOOD_LABELS, moods)},
                    "avg_rating": avg_rating,
                    "avg_year": avg_year,
                    "label": " / ".join(g for g, _ in top_genres[:2]),
                    "members": [t.to_dict() for t in sorted(members, key=lambda m: -m.rating)[:12]],
                }
            )
        return sorted(out, key=lambda c: -c["size"])

    def neighbours(self, slug: str, top_n: int = 6) -> list[dict[str, Any]]:
        """Nearest titles in TF-IDF space — used for the "Similar" shelf."""
        if slug not in self.by_slug:
            return []
        idx = [t.slug for t in self.titles].index(slug)
        sims = cosine_similarity(self.tfidf_matrix[idx], self.tfidf_matrix).ravel()
        order = np.argsort(-sims)
        out = []
        for i in order:
            if i == idx:
                continue
            t = self.titles[i]
            out.append({"slug": t.slug, "similarity": round(float(sims[i]), 4)})
            if len(out) >= top_n:
                break
        return out

    # -------------------------------------------------------------- scoring
    def bayesian_rating(self, rating: float) -> float:
        base = (RATING_VOTES * rating) / (RATING_VOTES + RATING_PRIOR_WEIGHT)
        prior = (RATING_PRIOR_WEIGHT * RATING_PRIOR_MEAN) / (RATING_VOTES + RATING_PRIOR_WEIGHT)
        return (base + prior) / 10.0

    def _index(self, slug: str) -> int | None:
        for i, t in enumerate(self.titles):
            if t.slug == slug:
                return i
        return None

    def location_affinity(self, title: Title, origin: tuple[float, float] | None) -> float:
        """1.0 when a title was filmed within 300 km of the viewer, decaying outwards."""
        if not origin or not title.locations:
            return 0.0
        best = 0.0
        for entry in title.locations:
            coords = place_of(entry)
            if not coords:
                continue
            km = haversine_km(origin, coords)
            best = max(best, math.exp(-km / 1400.0))
        return best

    def mood_similarity(
        self, title: Title, target: np.ndarray | None
    ) -> float:
        if target is None:
            return 0.0
        a = title.mood_vector
        b = np.asarray(target, dtype=float)
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if not denom:
            return 0.0
        return float(np.dot(a, b) / denom)

    def recommend(
        self,
        seed: str | None = None,
        *,
        mood: Iterable[float] | None = None,
        genre: str | None = None,
        era: str | None = None,
        origin: str | tuple[float, float] | None = None,
        weights: dict[str, float] | None = None,
        top_n: int = 18,
        diversify: bool = True,
        exclude: Iterable[str] = (),
        user: UserState | None = None,
        kind: str | None = None,
    ) -> list[dict[str, Any]]:
        """Rank the catalogue for a seed title and/or filters."""
        w = dict(DEFAULT_WEIGHTS)
        if weights:
            for key, val in weights.items():
                if key in w:
                    try:
                        w[key] = max(0.0, float(val))
                    except (TypeError, ValueError):
                        continue
        total = sum(w.values()) or 1.0
        w = {k: v / total for k, v in w.items()}

        origin_coords = resolve_place(origin) if isinstance(origin, str) else origin
        excluded = {s for s in exclude if s}
        if user:
            excluded |= user.seen

        seed_idx = self._index(seed) if seed else None
        mood_vec = np.asarray(mood, dtype=float) if mood is not None else None

        cold_start = seed_idx is None and mood_vec is None and not genre and not era
        if cold_start:
            # No signal at all: fall back to a quality-first editorial profile so
            # the honest-hits rise to the top instead of mid-rated mood matches.
            mood_vec = np.asarray([0.55, 0.5, 0.5, 0.6], dtype=float)

        content_scores = np.zeros(len(self.titles))
        if seed_idx is not None:
            content_scores = cosine_similarity(
                self.tfidf_matrix[seed_idx], self.tfidf_matrix
            ).ravel()

        cluster_scores = np.zeros(len(self.titles))
        if seed_idx is not None:
            seed_cluster = self.titles[seed_idx].cluster
            query_vec = self.tfidf_matrix[seed_idx]
            dists = []
            for cid in range(self.k):
                centroid = self.cluster_model.cluster_centers_[cid]
                dists.append(float(cosine_similarity(query_vec, centroid.reshape(1, -1))[0][0]))
            dists = np.asarray(dists)
            exp = np.exp((dists - dists.max()) / 0.15)
            probs = exp / exp.sum()
            seed_word = np.zeros(len(self.titles))
            for i, t in enumerate(self.titles):
                seed_word[i] = probs[t.cluster] if t.cluster >= 0 else 0.0
            cluster_scores = seed_word

        mood_scores = np.zeros(len(self.titles))
        if mood_vec is not None:
            norms = np.linalg.norm(self.embedding_moods, axis=1)
            target_norm = np.linalg.norm(mood_vec)
            if target_norm and np.all(norms):
                mood_scores = (self.embedding_moods @ mood_vec) / (norms * target_norm)

        rating_scores = np.array([self.bayesian_rating(t.rating) for t in self.titles])
        years = np.array([t.year for t in self.titles], dtype=float)
        year_norm = (years - years.min()) / max(1.0, (years.max() - years.min()))
        locale_scores = np.array([self.location_affinity(t, origin_coords) for t in self.titles])

        # Novelty: prefer titles with fewer TF-IDF words shared with the seed and
        # ones the user has not seen, so the shelf does not collapse into clones.
        novelty = np.ones(len(self.titles))
        if seed_idx is not None:
            novelty = 1.0 - content_scores
        if genre:
            genre_norm = genre.strip().lower()
            mask = np.array(
                [1.0 if genre_norm in [g.lower() for g in t.genres] else 0.0 for t in self.titles]
            )
            if mask.sum() == 0:
                # Fuzzy fallback: token overlap with the requested genre.
                tokens = set(genre_norm.split())
                mask = np.array(
                    [
                        1.0 if tokens & {g.lower() for g in t.genres} else 0.0
                        for t in self.titles
                    ]
                )
            filter_mask = mask
        else:
            filter_mask = None

        if era:
            era_l = era.lower()
            decade = None
            if era_l.endswith("s") and era_l[:-1].isdigit():
                decade = int(era_l[:-1])
            era_mask = np.zeros(len(self.titles))
            for i, t in enumerate(self.titles):
                if decade is not None:
                    era_mask[i] = 1.0 if (t.year // 10) * 10 == decade else 0.0
                elif era_l == "new":
                    era_mask[i] = 1.0 if t.year >= 2015 else 0.0
                elif era_l == "classic":
                    era_mask[i] = 1.0 if t.year < 2000 else 0.0
            filter_mask = era_mask if filter_mask is None else filter_mask * era_mask

        if cold_start:
            w = {"content": 0.05, "cluster": 0.0, "mood": 0.10, "rating": 0.62,
                 "novelty": 0.0, "recency": 0.18, "locale": 0.05, "diversity": w.get("diversity", 0.05)}
            total = sum(w.values()) or 1.0
            w = {k: v / total for k, v in w.items()}

        scores = (
            w["content"] * content_scores
            + w["cluster"] * cluster_scores
            + w["mood"] * mood_scores
            + w["rating"] * rating_scores
            + w["novelty"] * novelty
            + w["recency"] * year_norm
            + w["locale"] * locale_scores
        )
        if filter_mask is not None:
            scores = scores * (0.25 + 0.75 * filter_mask)

        if user is not None:
            scores = scores + self.user_affinity(user, seed_idx=seed_idx)
            if user.liked:
                liked_idx = [self._index(s) for s in user.liked[-12:]]
                liked_idx = [i for i in liked_idx if i is not None]
                if liked_idx:
                    profile = np.asarray(self.tfidf_matrix[liked_idx].mean(axis=0)).ravel()
                    profile_sims = cosine_similarity(profile.reshape(1, -1), self.tfidf_matrix).ravel()
                    scores = scores + 0.18 * profile_sims
            for slug in user.seen:
                i = self._index(slug)
                if i is not None:
                    scores[i] -= 0.35

        if kind:
            for i, t in enumerate(self.titles):
                if t.kind != kind:
                    scores[i] = -1.0

        for slug in excluded:
            i = self._index(slug)
            if i is not None and slug != seed:
                scores[i] -= 5.0
        if seed_idx is not None:
            scores[seed_idx] = -1.0

        ranked = np.argsort(-scores)
        ranked = [int(i) for i in ranked if scores[i] > -0.5]

        if diversify:
            ranked = self._mmr(ranked, scores, seed_idx=seed_idx, top_n=top_n)
            ranked = ranked[:top_n]
        else:
            ranked = ranked[:top_n]

        results = []
        for i in ranked:
            t = self.titles[i]
            item = t.to_dict()
            item["score"] = round(float(scores[i]), 4)
            item["poster_url"] = f"/static/posters/{t.poster}.webp"
            item["explain"] = self._explain(
                t,
                content=float(content_scores[i]),
                cluster=float(cluster_scores[i]),
                mood=float(mood_scores[i]),
                rating=float(rating_scores[i]),
                locale=float(locale_scores[i]),
                novelty=float(novelty[i]),
                weights=w,
            )
            results.append(item)
        return results

    # ------------------------------------------------------------- diversity
    def _mmr(
        self,
        ranked: list[int],
        scores: np.ndarray,
        *,
        seed_idx: int | None,
        top_n: int,
        lam: float = 0.72,
    ) -> list[int]:
        """Maximum marginal relevance — keeps a row varied without losing relevance."""
        candidates = ranked[: max(top_n * 4, 40)]
        if not candidates:
            return []
        chosen: list[int] = []
        pool = list(candidates)
        while pool and len(chosen) < top_n:
            best_i, best_val = None, -1e9
            for i in pool:
                redundancy = 0.0
                if chosen:
                    sims = cosine_similarity(
                        self.tfidf_matrix[i], self.tfidf_matrix[chosen]
                    ).ravel()
                    redundancy = float(np.max(sims))
                val = lam * scores[i] - (1 - lam) * redundancy
                if val > best_val:
                    best_val, best_i = val, i
            chosen.append(best_i)
            pool.remove(best_i)
        return chosen

    # ---------------------------------------------------------- explanations
    def _explain(
        self,
        title: Title,
        *,
        content: float,
        cluster: float,
        mood: float,
        rating: float,
        locale: float,
        novelty: float,
        weights: dict[str, float],
    ) -> dict[str, Any]:
        parts = {
            "story": round(weights["content"] * content, 4),
            "taste_cluster": round(weights["cluster"] * cluster, 4),
            "mood_match": round(weights["mood"] * mood, 4),
            "critic_rating": round(weights["rating"] * rating, 4),
            "filmed_near_you": round(weights["locale"] * locale, 4),
            "fresh_pick": round(weights["novelty"] * novelty, 4),
        }
        # Which inputs actually carried signal. A 0 here usually means "no data
        # yet", not "bad match", so the UI greys it out instead of shaming it.
        active = {
            "story": content > 0.02,
            "taste_cluster": cluster > 0.02,
            "mood_match": mood > 0.02,
            "critic_rating": True,
            "filmed_near_you": locale > 0.02,
            "fresh_pick": novelty > 0.02,
        }
        top = sorted(parts.items(), key=lambda kv: -kv[1])[:3]
        reason_bits = []
        labels = {
            "story": "similar story & genre",
            "taste_cluster": "same learned taste cluster",
            "mood_match": "matches your mood",
            "critic_rating": "high audience rating",
            "filmed_near_you": "filmed near you",
            "fresh_pick": "something new for you",
        }
        for key, val in top:
            if val > 0:
                reason_bits.append(labels[key])
        return {
            "parts": parts,
            "active": active,
            "reason": " · ".join(reason_bits[:2]) or "a strong all-round pick",
        }

    # ------------------------------------------------------------ user model
    def user_affinity(self, user: UserState, *, seed_idx: int | None = None) -> np.ndarray:
        """Online-learned genre preference vector blended into the ranking."""
        affinity = np.zeros(len(self.titles))
        if not user.genres and not user.mood_weights:
            return affinity
        genre_total = sum(abs(v) for v in user.genres.values()) or 1.0
        mood_total = sum(abs(v) for v in user.mood_weights.values()) or 1.0
        mood_vec = np.array([user.mood_weights.get(m, 0.0) for m in MOOD_LABELS])
        for i, t in enumerate(self.titles):
            g = sum(user.genres.get(gen, 0.0) for gen in t.genres) / genre_total
            m = 0.0
            if np.any(mood_vec):
                denom = np.linalg.norm(t.mood_vector) * np.linalg.norm(mood_vec)
                if denom:
                    m = float(np.dot(t.mood_vector, mood_vec) / denom)
            affinity[i] = 0.16 * g + 0.10 * m
        return affinity

    # ---------------------------------------------------------------- events
    def record_interaction(
        self,
        user: UserState,
        slug: str,
        action: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> UserState:
        """One SGD-style nudge of the profile. Called from ``/api/interact``."""
        title = self.by_slug.get(slug)
        if title is None:
            return user
        # Explicit taste feedback (like / skip) outweighs passive signals
        # (view / hover), and "add" sits in between. There is no playback in
        # this app, so there is deliberately no "play" signal.
        strength = {
            "view": 0.25,
            "hover": 0.10,
            "like": 1.0,
            "unlike": -1.0,
            "add": 0.6,
            "skip": -0.55,
        }.get(action, 0.2)
        lr = 0.30
        for g in title.genres:
            user.genres[g] = round(user.genres.get(g, 0.0) + lr * strength, 4)
        for mood, val in zip(MOOD_LABELS, title.moods):
            user.mood_weights[mood] = round(
                user.mood_weights.get(mood, 0.0) + lr * strength * float(val), 4
            )

        event = {
            "slug": slug,
            "action": action,
            "at": time.time(),
            "strength": strength,
        }
        if metadata:
            event["meta"] = metadata
        user.interactions.append(event)
        if action in ("view", "add", "like"):
            if slug not in user.history:
                user.history.append(slug)
        if action == "like" and slug not in user.liked:
            user.liked.append(slug)
            if slug in user.disliked:
                user.disliked.remove(slug)
        if action == "unlike" and slug in user.liked:
            user.liked.remove(slug)
        if action == "skip" and slug not in user.disliked:
            user.disliked.append(slug)
            if slug in user.liked:
                user.liked.remove(slug)
        if action in ("like", "add") and slug in user.disliked:
            user.disliked.remove(slug)
        return user

    def taste_profile(self, user: UserState) -> list[dict[str, Any]]:
        """Top genre/mood weights, normalised for the UI bars."""
        genres = sorted(user.genres.items(), key=lambda kv: -kv[1])[:6]
        max_g = max([abs(v) for _, v in genres], default=1.0) or 1.0
        moods = [(m, user.mood_weights.get(m, 0.0)) for m in MOOD_LABELS]
        max_m = max([abs(v) for _, v in moods], default=1.0) or 1.0
        return {
            "genres": [
                {"name": g, "value": round(v, 3), "pct": round(100 * abs(v) / max_g)}
                for g, v in genres
                if abs(v) > 0.01
            ],
            "moods": [
                {"name": m, "value": round(v, 3), "pct": round(100 * abs(v) / max_m)}
                for m, v in moods
            ],
            "interactions": len(user.interactions),
            "liked": len(user.liked),
            "disliked": len(user.disliked),
            # How well the model knows this person: saturates at ~20 meaningful
            # signals, which is roughly where the taste vector stops drifting.
            "confidence": min(100, round(100 * (len(user.liked) + len(user.disliked) + 0.35 * len(user.history)) / 20)),
            "signals": {
                "liked": len(user.liked),
                "disliked": len(user.disliked),
                "engaged": len(user.history),
            },
        }

    # ------------------------------------------------------------- persistence
    def save(self, out_dir: str | None = None) -> str:
        out = out_dir or self.model_dir
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, "tfidf_vectorizer.pkl"), "wb") as fh:
            pickle.dump(self.vectorizer, fh)
        with open(os.path.join(out, "cluster_model.pkl"), "wb") as fh:
            pickle.dump(self.cluster_model, fh)
        with open(os.path.join(out, "svd_model.pkl"), "wb") as fh:
            pickle.dump(self.svd, fh)
        np.save(os.path.join(out, "cosine_similarity.npy"), cosine_similarity(self.tfidf_matrix))
        meta = {
            "titles": len(self.titles),
            "k": self.k,
            "k_scores": self.k_scores,
            "silhouette": self.silhouette,
            "variance_ratio": round(self.variance_ratio, 4),
            "vocab_size": len(self.vectorizer.vocabulary_),
            "weights": self.weights,
            "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with open(os.path.join(out, "model_meta.json"), "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)
        return out

    def stats(self) -> dict[str, Any]:
        return {
            "titles": len(self.titles),
            "movies": sum(1 for t in self.titles if t.kind == "movie"),
            "series": sum(1 for t in self.titles if t.kind == "series"),
            "clusters": self.k,
            "k_scores": self.k_scores,
            "silhouette": self.silhouette,
            "variance_ratio": round(self.variance_ratio, 4),
            "vocab_size": len(self.vectorizer.vocabulary_) if self.vectorizer else 0,
            "weights": self.weights,
        }


_ENGINE: MovieHubEngine | None = None


def get_engine() -> MovieHubEngine:
    """Process-wide singleton so the models train once per worker."""
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = MovieHubEngine()
    return _ENGINE
