"""Build the static poster/backdrop library used by the MovieHub web app.

Pulls the curated poster set collected through image search, normalises each
image to 2:3 (posters) or 16:9 (backdrops) with a subtle bottom-weighted
gradient, and writes optimised WebP files into ``app/static``.

Run with:  python scripts/build_assets.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "image-search"
POSTER_OUT = ROOT / "app" / "static" / "posters"
BACKDROP_OUT = ROOT / "app" / "static" / "backdrops"

POSTER_SIZE = (420, 630)
BACKDROP_SIZE = (1600, 900)

# slug -> source filename inside image-search/
POSTERS: dict[str, str] = {
    # ------------------------------------------------------------------ global
    "dune-part-two": "dune-part-two-2024-official-movie-poster-1.jpg",
    "oppenheimer": "oppenheimer-2023-official-movie-poster-1-1.jpg",
    "interstellar": "interstellar-2014-official-movie-poster--1.jpg",
    "inception": "inception-2010-official-movie-poster-100-1.jpg",
    "blade-runner-2049": "blade-runner-2049-2017-official-movie-po-1.jpg",
    "the-batman": "the-batman-2022-official-movie-poster-10-1.jpg",
    "the-dark-knight": "the-dark-knight-2008-official-movie-post-1.jpg",
    "spider-verse": "spider-man-into-the-spider-verse-2018-of-1.jpg",
    "no-way-home": "spider-man-no-way-home-2021-official-mov-1.jpg",
    "john-wick": "john-wick-2014-movie-poster-2.jpg",
    "mad-max-fury-road": "mad-max-fury-road-2015-official-movie-po-1.jpg",
    "gladiator": "gladiator-2000-official-movie-poster-1.jpg",
    "everything-everywhere": "everything-everywhere-all-at-once-2022-o-1.jpg",
    "parasite": "parasite-2019-official-movie-poster-1.jpg",
    "top-gun-maverick": "top-gun-maverick-2022-official-movie-pos-1.jpg",
    "avatar-way-of-water": "avatar-the-way-of-water-2022-official-mo-1.jpg",
    "deadpool": "deadpool-2016-official-movie-poster-1.jpg",
    "arrival": "arrival-2016-official-movie-poster-1.jpg",
    "shawshank": "the-shawshank-redemption-official-movie--1.jpg",
    "pulp-fiction": "pulp-fiction-official-movie-poster-1.jpg",
    "the-matrix": "the-matrix-1999-movie-poster-keanu-reeve-1.jpg",
    "la-la-land": "la-la-land-2016-official-movie-poster-1.jpg",
    "spirited-away": "spirited-away-2001-official-movie-poster-1.jpg",
    "titanic": "titanic-1997-official-movie-poster-1.jpg",
    "casino-royale": "casino-royale-2006-poster-daniel-craig-p-1.jpg",
    "whiplash": "whiplash-2014-official-movie-poster-1.jpg",
    "get-out": "get-out-2017-official-movie-poster-1.jpg",
    "grand-budapest": "the-grand-budapest-hotel-official-movie--1.jpg",
    "joker": "joker-2019-film-poster-joaquin-phoenix-t-1.webp",
    "knives-out": "knives-out-2019-official-movie-poster-1.jpg",
    "the-godfather": "the-godfather-1972-official-movie-poster-1.jpg",
    "barbie": "barbie-2023-official-movie-poster-1.jpg",
    "raya-and-the-last-dragon": "raya-and-the-last-dragon-2021-movie-offi-1.jpg",
    # ------------------------------------------------------------------- hindi
    "sholay": "sholay-1975-bollywood-movie-poster-amita-1.jpg",
    "mother-india": "mother-india-1957-movie-poster-nargis-1.jpg",
    "mughal-e-azam": "mughal-e-azam-1960-movie-poster-1.jpg",
    "deewaar": "deewaar-1975-movie-poster-amitabh-bachch-1.jpg",
    "guide": "guide-1965-movie-poster-dev-anand-1.jpg",
    "andaz-apna-apna": "andaz-apna-apna-1994-poster-theatrical-a-1.jpg",
    "ddlj": "dilwale-dulhania-le-jayenge-theatrical-p-1.jpg",
    "k3g": "kabhi-khushi-kabhie-gham-2001-movie-post-1.jpg",
    "lagaan": "lagaan-2001-movie-poster-aamir-khan-1.jpg",
    "taare-zameen-par": "taare-zameen-par-2007-movie-poster-1.jpg",
    "3-idiots": "3-idiots-2009-movie-poster-1.png",
    "swades": "swades-2004-poster-shah-rukh-khan-villag-1.jpg",
    "rang-de-basanti": "rang-de-basanti-2006-movie-poster-1.jpg",
    "dil-chahta-hai": "dil-chahta-hai-2001-movie-poster-1.jpg",
    "pk": "pk-2014-aamir-khan-movie-poster-1.jpg",
    "bajrangi-bhaijaan": "bajrangi-bhaijaan-2015-movie-poster-salm-1.jpg",
    "sultan": "sultan-2016-movie-poster-salman-khan-1.jpg",
    "chak-de-india": "chak-de-india-2007-poster-shah-rukh-khan-1.jpg",
    "dangal": "dangal-2016-movie-poster-aamir-khan-1.jpg",
    "queen": "queen-2013-kangana-ranaut-movie-poster-1.jpg",
    "barfi": "barfi-ranbir-kapoor-film-poster-2012-the-1.jpg",
    "kahaani": "kahaani-2012-vidya-balan-poster-pregnant-1.jpg",
    "drishyam": "drishyam-2015-ajay-devgn-movie-poster-1.jpg",
    "andhadhun": "andhadhun-2018-film-poster-theatrical-re-1.jpg",
    "gully-boy": "gully-boy-2019-movie-poster-ranveer-sing-1.jpg",
    "uri": "uri-the-surgical-strike-2019-movie-poste-1.jpg",
    "drishyam-2": "drishyam-2-2022-poster-ajay-devgn-portra-1.jpg",
    "haider": "haider-2014-movie-poster-shahid-kapoor-1.jpg",
    "udta-punjab": "udta-punjab-2016-movie-poster-1.jpg",
    "pink": "pink-2016-poster-amitabh-bachchan-portra-1.jpg",
    "badla": "badla-2019-hindi-film-poster-theatrical--1.jpg",
    "raazi": "raazi-2018-movie-poster-alia-bhatt-1.jpg",
    "talaash": "talaash-2012-movie-poster-aamir-khan-1.webp",
    "special-26": "special-26-2013-movie-poster-akshay-kuma-1.jpg",
    "a-wednesday": "a-wednesday-2008-movie-poster-naseeruddi-1.jpg",
    "bhool-bhulaiyaa": "bhool-bhulaiyaa-2007-movie-poster-akshay-1.jpg",
    "hera-pheri": "hera-pheri-2000-poster-akshay-kumar-suni-1.jpg",
    "welcome": "welcome-2007-poster-akshay-kumar-anil-ka-1.jpg",
    "golmaal": "golmaal-2006-movie-poster-ajay-devgn-1.jpg",
    "chupke-chupke": "chupke-chupke-1975-movie-poster-dharmend-1.jpg",
    "padosan": "padosan-1968-movie-poster-kishore-kumar-1.jpg",
    "amar-akbar-anthony": "amar-akbar-anthony-1977-movie-poster-1.jpg",
    "don-1978": "don-1978-amitabh-bachchan-movie-poster-1.jpg",
    "don-2": "don-2-2011-movie-poster-shah-rukh-khan-1.jpg",
    "krrish": "krrish-2006-movie-poster-hrithik-roshan-1.jpg",
    "ra-one": "ra-one-2011-movie-poster-shah-rukh-khan-1.jpg",
    "munna-bhai-mbbs": "munna-bhai-mbbs-2003-movie-poster-sanjay-1.jpg",
    "lage-raho-munna-bhai": "lage-raho-munna-bhai-2006-movie-poster-1.jpg",
    "my-name-is-khan": "my-name-is-khan-2010-movie-poster-shah-r-1.jpg",
    "karan-arjun": "karan-arjun-1995-movie-poster-shah-rukh--1.jpg",
    "gadar": "gadar-ek-prem-katha-2001-movie-poster-su-1.jpg",
    "jab-we-met": "jab-we-met-2007-movie-poster-kareena-kap-1.jpg",
    "kal-ho-naa-ho": "kal-ho-naa-ho-2003-movie-poster-shah-ruk-1.jpg",
    "veer-zaara": "veer-zaara-2004-movie-poster-shah-rukh-k-1.jpg",
    "rockstar": "rockstar-2011-ranbir-kapoor-movie-poster-1.jpg",
    "aashiqui-2": "aashiqui-2-2013-movie-poster-aditya-roy--1.jpg",
    "sanju": "sanju-2018-movie-poster-ranbir-kapoor-1.jpg",
    "kesari": "kesari-2019-movie-poster-akshay-kumar-1.jpg",
    "tanhaji": "tanhaji-2020-movie-poster-ajay-devgn-1.jpg",
    "bhuj": "bhuj-the-pride-of-india-2021-movie-poste-1.jpg",
    "paan-singh-tomar": "paan-singh-tomar-2012-movie-poster-irrfa-1.jpg",
    "ms-dhoni": "ms-dhoni-the-untold-story-2016-movie-pos-1.jpg",
    "bhaag-milkha-bhaag": "bhaag-milkha-bhaag-2013-movie-poster-far-1.jpg",
    "october": "october-2018-varun-dhawan-movie-poster-1.jpg",
    "udaan": "udaan-2010-movie-poster-rajat-barmecha-1.jpg",
    "masaan": "masaan-2015-movie-poster-vicky-kaushal-1.jpg",
    "lunchbox": "the-lunchbox-2013-movie-poster-irrfan-kh-1.jpg",
    "newton": "newton-2017-movie-poster-rajkummar-rao-1.jpg",
    "article-15": "article-15-film-poster-2019-ayushmann-1.jpg",
    # ------------------------------------------------------------------- south
    "baahubali-the-beginning": "baahubali-the-beginning-2015-poster-prab-1.jpg",
    "baahubali-2": "baahubali-2-the-conclusion-2017-movie-po-1.jpg",
    "rrr": "rrr-2022-movie-poster-ram-charan-ntr-1.jpg",
    "kgf-chapter-2": "kgf-chapter-2-rocky-yash-poster-black-ba-1.jpg",
    "pushpa": "pushpa-the-rise-2021-movie-poster-allu-a-1.webp",
    "vikram": "vikram-2022-kamal-haasan-movie-poster-1.jpg",
    "jai-bhim": "jai-bhim-suriya-2021-poster-lijomol-jose-1.jpg",
    "soorarai-pottru": "soorarai-pottru-2020-movie-poster-portra-1.jpg",
    "super-deluxe": "super-deluxe-2019-tamil-movie-poster-1.jpg",
    "asuran": "asuran-2019-tamil-film-poster-dhanush-ma-1.jpg",
    "ratsasan": "ratsasan-2018-tamil-movie-poster-1.jpg",
    "96": "96-2018-tamil-film-poster-vijay-sethupat-1.jpg",
    "premam": "premam-2015-malayalam-movie-poster-nivin-1.jpg",
    "bangalore-days": "bangalore-days-2014-malayalam-movie-post-1.jpg",
    "kantara": "kantara-2022-official-theatrical-poster-1.jpg",
    "lucia": "lucia-2013-kannada-film-poster-1.jpg",
    "eega": "eega-naan-ee-2012-telugu-movie-poster-1.jpg",
    "arjun-reddy": "arjun-reddy-2017-movie-poster-vijay-deve-1.jpg",
    "jersey": "jersey-2019-telugu-film-poster-nani-1.jpg",
    "vada-chennai": "vada-chennai-2018-movie-poster-dhanush-1.jpg",
    "rocketry": "rocketry-the-nambi-effect-2022-movie-pos-1.jpg",
    "kaithi": "kaithi-2019-tamil-movie-poster-karthi-1.webp",
    "thani-oruvan": "thani-oruvan-2015-tamil-movie-poster-1.jpg",
    "master": "master-2021-tamil-movie-poster-vijay-1.jpg",
    "vikram-vedha": "vikram-vedha-2017-movie-poster-r-madhava-1.jpg",
    "enthiran": "enthiran-2010-movie-poster-rajinikanth-a-1.jpg",
    # ------------------------------------------------------------------ series
    "stranger-things": "stranger-things-season-4-poster-netflix--2.webp",
    "breaking-bad": "breaking-bad-official-series-poster-key--3.jpg",
    "game-of-thrones": "game-of-thrones-official-poster-1.jpg",
    "money-heist": "money-heist-la-casa-de-papel-official-po-1.jpg",
    "dark": "dark-netflix-poster-season-3-key-art-por-1.png",
    "squid-game": "squid-game-poster-season-1-official-netf-2.jpg",
    "the-crown": "the-crown-netflix-official-poster-1.jpg",
    "loki": "loki-marvel-series-official-poster-1.jpg",
    "mirzapur": "mirzapur-poster-season-1-official-amazon-2.jpg",
    "sacred-games": "sacred-games-netflix-official-poster-1.jpg",
}

# Wide 16:9 art for the featured billboard carousel.
BACKDROPS: dict[str, str] = {
    "dune-part-two": "dune-part-two-movie-wide-wallpaper-sandw-1.jpg",
    "oppenheimer": "oppenheimer-wallpaper-1920x1080-trinity--1.jpg",
    "interstellar": "interstellar-endurance-wallpaper-4k-spac-2.jpg",
    "raya-and-the-last-dragon": "raya-and-the-last-dragon-4k-wallpaper-si-1.webp",
    "rrr": "rrr-movie-wallpaper-4k-wide-still-1.webp",
    "the-batman": "the-batman-2022-wallpaper-1920x1080-goth-1.jpg",
    "blade-runner-2049": "blade-runner-2049-wallpaper-1920x1080-ci-1.jpg",
    "spider-verse": "spider-man-into-the-spider-verse-wallpap-2.jpg",
    "john-wick": "john-wick-4-wallpaper-4k-wide-neon-2.jpg",
    "baahubali-2": "baahubali-2-wallpaper-4k-prabhas-wide-1.jpg",
    "sholay": "sholay-1975-movie-wide-scene-still-lands-1.jpg",
    "parasite": "parasite-2019-movie-wide-still-house-sta-1.jpg",
}

# Neutral fallback backdrop (kept as a generated gradient, not a film still).
NEUTRAL_BACKDROP = "murder-mystery-detective-noir-silhouette-1.jpg"


def _cover(img: Image.Image, size: tuple[int, int]) -> Image.Image:
    return ImageOps.fit(img, size, method=Image.LANCZOS, centering=(0.5, 0.32))


def _poster_grade(img: Image.Image) -> Image.Image:
    """Small punch-up so low-res scans still read well on a dark wall."""
    img = ImageEnhance.Color(img).enhance(1.06)
    img = ImageEnhance.Contrast(img).enhance(1.04)
    return img.filter(ImageFilter.UnsharpMask(radius=1.2, percent=70, threshold=3))


def build_posters() -> list[str]:
    missing = []
    POSTER_OUT.mkdir(parents=True, exist_ok=True)
    for slug, filename in POSTERS.items():
        src = SOURCE / filename
        if not src.exists():
            missing.append(filename)
            continue
        with Image.open(src) as raw:
            img = raw.convert("RGB")
            img = _cover(img, POSTER_SIZE)
            img = _poster_grade(img)
            img.save(POSTER_OUT / f"{slug}.webp", "WEBP", quality=84, method=6)
    return missing


def build_backdrops() -> list[str]:
    missing = []
    BACKDROP_OUT.mkdir(parents=True, exist_ok=True)
    for slug, filename in BACKDROPS.items():
        src = SOURCE / filename
        if not src.exists():
            missing.append(filename)
            continue
        with Image.open(src) as raw:
            img = raw.convert("RGB")
            img = _cover(img, BACKDROP_SIZE)
            img = ImageEnhance.Color(img).enhance(0.96)
            img.save(BACKDROP_OUT / f"{slug}.webp", "WEBP", quality=78, method=6)
    return missing


def main() -> int:
    if not SOURCE.exists():
        print(f"missing source folder: {SOURCE}", file=sys.stderr)
        return 1
    bad_posters = build_posters()
    bad_backdrops = build_backdrops()
    made = len(list(POSTER_OUT.glob('*.webp')))
    print(f"posters written: {made}")
    print(f"backdrops written: {len(list(BACKDROP_OUT.glob('*.webp')))}")
    if bad_posters or bad_backdrops:
        print("missing sources:")
        for name in bad_posters + bad_backdrops:
            print("  -", name)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
