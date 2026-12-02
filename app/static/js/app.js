/* ==========================================================================
   MovieHub — front-end controller
   Vanilla JS, no build step. Talks to the Flask JSON API.
   ========================================================================== */
(() => {
  "use strict";

  const BOOT = window.__MOVIEHUB__ || {};
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

  const state = {
    bootstrap: null,
    heroIndex: 0,
    heroTimer: null,
    view: "home",
    slides: [],
    catalog: [],
    lab: {
      seed: "",
      genre: "",
      era: "",
      origin: "",
      mood: [0.55, 0.6, 0.45, 0.55],
      weights: { ...(BOOT.weights || {}) },
      personalised: false,
    },
    recs: [],
    profile: null,
    searchIndex: -1,
    searchItems: [],
  };

  /* ---------------------------------------------------------------- utils */
  const esc = (s) =>
    String(s ?? "").replace(/[&<>"']/g, (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c])
    );

  const debounce = (fn, wait = 180) => {
    let t;
    return (...args) => {
      clearTimeout(t);
      t = setTimeout(() => fn(...args), wait);
    };
  };

  const api = async (path, options) => {
    const resp = await fetch(path, { credentials: "same-origin", ...options });
    if (!resp.ok) throw new Error(`${resp.status} ${resp.statusText}`);
    return resp.json();
  };

  const icon = {
    spark: `<svg viewBox="0 0 24 24" fill="currentColor"><path d="M12 2.6l1.9 5.1 5.1 1.9-5.1 1.9L12 16.6l-1.9-5.1L5 9.6l5.1-1.9L12 2.6Z"/><path d="M18.6 15.2l.9 2.4 2.4.9-2.4.9-.9 2.4-.9-2.4-2.4-.9 2.4-.9.9-2.4Z" opacity=".65"/></svg>`,
    clock: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M12 7.5V12l3.2 2"/></svg>`,
    thumbDown: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="M17 14V4h2.5a1.5 1.5 0 0 1 1.5 1.5v6A1.5 1.5 0 0 1 19.5 14H17Z"/><path d="M17 4.8 12.4 3a2 2 0 0 0-2.6 1.9v5.3H4.9a2 2 0 0 0-2 2.4l1 4.6a2 2 0 0 0 2 1.6h6.9a2 2 0 0 0 1.5-.7L17 14"/></svg>`,
    plus: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"><path d="M12 5v14M5 12h14"/></svg>`,
    check: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="m4 12 5 5L20 6"/></svg>`,
    heart: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M20.8 5.6a5.5 5.5 0 0 0-7.8 0L12 6.6l-1-1a5.5 5.5 0 0 0-7.8 7.8L12 22l8.8-8.6a5.5 5.5 0 0 0 0-7.8Z"/></svg>`,
    heartFill: `<svg viewBox="0 0 24 24" fill="currentColor"><path d="M20.8 5.6a5.5 5.5 0 0 0-7.8 0L12 6.6l-1-1a5.5 5.5 0 0 0-7.8 7.8L12 22l8.8-8.6a5.5 5.5 0 0 0 0-7.8Z"/></svg>`,
    info: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M12 16v-5M12 8h.01"/></svg>`,
    star: `<svg viewBox="0 0 24 24" fill="currentColor"><path d="m12 2 3.1 6.3 6.9 1-5 4.9 1.2 6.8L12 17.8 5.8 21l1.2-6.8-5-4.9 6.9-1Z"/></svg>`,
    close: `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"><path d="M18 6 6 18M6 6l12 12"/></svg>`,
  };

  const toast = (msg) => {
    const wrap = $("#toasts");
    const el = document.createElement("div");
    el.className = "toast";
    el.innerHTML = `${icon.check}<span>${esc(msg)}</span>`;
    wrap.appendChild(el);
    setTimeout(() => {
      el.classList.add("out");
      setTimeout(() => el.remove(), 320);
    }, 2200);
  };

  const starLine = (rating) =>
    `<span style="color:var(--gold);display:inline-flex;align-items:center;gap:4px">
       ${icon.star.replace("<svg", '<svg width="11" height="11"')} ${rating.toFixed(1)}
     </span>`;

  /* ------------------------------------------------------------- tracking */
  const liked = new Set();

  async function track(slug, action, surface) {
    try {
      const data = await api("/api/interact", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ slug, action, surface }),
      });
      state.profile = data.profile;
      if (action === "like") liked.add(slug);
      if (action === "unlike") liked.delete(slug);
      return data;
    } catch (err) {
      /* offline-friendly: the UI still works */
      return null;
    }
  }

  /* --------------------------------------------------------------- cards */
  function posterOf(item) {
    return item.poster_url || item.poster || `/static/posters/${item.slug}.webp`;
  }

  function cardHTML(item, opts = {}) {
    const badge = opts.badge
      ? `<span class="card-badge ${opts.badgeHot ? "hot" : ""}">${esc(opts.badge)}</span>`
      : "";
    const kindBadge =
      item.kind === "series" && !opts.badge
        ? `<span class="card-badge">Series</span>`
        : "";
    const isLiked = liked.has(item.slug);
    return `
      <article class="card" data-slug="${esc(item.slug)}" data-surface="${esc(opts.surface || "shelf")}" tabindex="0" role="button"
               aria-label="${esc(item.title)}">
        ${badge}${kindBadge}
        <span class="card-rating">${icon.star.replace("<svg", '<svg width="9" height="9"')} ${Number(item.rating || 0).toFixed(1)}</span>
        <img src="${esc(posterOf(item))}" alt="${esc(item.title)} poster" loading="lazy" decoding="async"
             onerror="this.style.display='none'">
        <div class="card-info">
          <div class="card-title">${esc(item.title)}</div>
          <div class="card-meta">
            ${item.year ? `<span>${item.year}</span><span class="sep">•</span>` : ""}
            <span>${esc((item.genres || []).slice(0, 2).join(" / "))}</span>
          </div>
        </div>
        <div class="card-hover">
          ${item.reason ? `<div class="reason">${esc(item.reason)}</div>` : ""}
          <div class="card-hover-actions">
            <button class="mini-round" data-recommend="${esc(item.slug)}"
                    aria-label="Recommend from this title" title="Recommend from this">${icon.plus}</button>
            <button class="mini-round" data-act="less" aria-label="Less like this" title="Less like this">${icon.thumbDown}</button>
            <button class="mini-round ${isLiked ? "on" : ""}" data-act="like" aria-label="Like">
              ${isLiked ? icon.heartFill : icon.heart}
            </button>
            <button class="mini-round" data-act="info" aria-label="Why this pick" style="margin-left:auto">${icon.info}</button>
          </div>
        </div>
      </article>`;
  }

  function scoreBar(value, max = 0.6) {
    const pct = Math.max(4, Math.min(100, (value / max) * 100));
    return `<div class="score-bar"><i style="width:${pct}%"></i></div>`;
  }

  function resultCardHTML(item) {
    const isLiked = liked.has(item.slug);
    return `
      <div class="result-card">
        ${cardHTML(item, { surface: "lab" })}
        ${scoreBar(item.score)}
        <div class="result-reason">${esc(item.explain?.reason || "")}</div>
        <div style="display:flex;align-items:center;justify-content:space-between;font-size:10px;color:var(--muted-2)">
          <span style="font-variant-numeric:tabular-nums">score ${Number(item.score).toFixed(3)}</span>
          <button class="mini-round ${isLiked ? "on" : ""}" data-slug="${esc(item.slug)}" data-act="like" aria-label="Like"
                  style="width:22px;height:22px">
            ${isLiked ? icon.heartFill : icon.heart}
          </button>
        </div>
      </div>`;
  }

  /* --------------------------------------------------------------- rails */
  function railHTML(shelf, opts = {}) {
    const cards = shelf.items.map((it) => cardHTML(it, { surface: shelf.id })).join("");
    return `
      <div class="rail-block ${opts.reveal ? "reveal" : ""}" data-shelf="${esc(shelf.id)}">
        <div class="shelf-head">
          <h2 class="shelf-title">${esc(shelf.title)}</h2>
          ${shelf.subtitle ? `<span class="shelf-sub">${esc(shelf.subtitle)}</span>` : ""}
          <div class="shelf-tools">
            <button class="see-all" data-view="movies">Explore</button>
          </div>
        </div>
        <div class="rail" data-rail>
          <button class="rail-arrow prev" aria-label="Scroll left">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="m15 18-6-6 6-6"/></svg>
          </button>
          <div class="rail-track">${cards}</div>
          <button class="rail-arrow next" aria-label="Scroll right">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="m9 18 6-6-6-6"/></svg>
          </button>
        </div>
      </div>`;
  }

  function wireRails(root = document) {
    $$("[data-rail]", root).forEach((rail) => {
      if (rail.dataset.wired) return;
      rail.dataset.wired = "1";
      const track = $(".rail-track", rail);
      const step = () => Math.max(240, track.clientWidth * 0.8);
      $(".rail-arrow.prev", rail)?.addEventListener("click", () =>
        track.scrollBy({ left: -step(), behavior: "smooth" })
      );
      $(".rail-arrow.next", rail)?.addEventListener("click", () =>
        track.scrollBy({ left: step(), behavior: "smooth" })
      );
      let down = false, startX = 0, startScroll = 0, moved = 0;
      track.addEventListener("pointerdown", (e) => {
        if (e.pointerType !== "mouse") return;
        down = true; moved = 0; startX = e.pageX; startScroll = track.scrollLeft;
      });
      track.addEventListener("pointermove", (e) => {
        if (!down) return;
        moved = e.pageX - startX;
        if (Math.abs(moved) > 4) track.style.scrollBehavior = "auto";
        track.scrollLeft = startScroll - moved;
      });
      const end = () => { down = false; track.style.scrollBehavior = ""; };
      track.addEventListener("pointerup", end);
      track.addEventListener("pointerleave", end);
    });
  }

  /* ---------------------------------------------------------------- hero */
  function renderHero() {
    const hero = $("#hero");
    const slides = state.bootstrap?.hero || [];
    state.slides = slides;
    if (!slides.length) return;

    hero.innerHTML = slides
      .map(
        (s, i) => `
        <div class="hero-slide ${i === 0 ? "active" : ""}" data-index="${i}">
          <div class="hero-bg" style="background-image:url('${esc(s.backdrop)}')"></div>
          <div class="hero-shade"></div>
          <div class="hero-content">
            <span class="hero-kicker"><span class="dot"></span>${esc(s.kicker)}</span>
            <h1 class="hero-title">${esc(s.title)}</h1>
            <div class="hero-meta">
              <span>${esc(s.meta)}</span>
              <span class="sep" style="opacity:.4">•</span>
              <span class="star">${icon.star.replace("<svg", '<svg width="11" height="11" style="vertical-align:-1px"')} ${s.rating}</span>
              <span class="match">${s.match}% match</span>
              <span class="chip">${s.year}</span>
              <span class="chip">4K ULTRA HD</span>
            </div>
            <p class="hero-desc">${esc(s.description)}</p>
            <div class="hero-why" title="${esc((s.why || []).join(' · '))}">
              <span class="hero-why-label">Ranked #${i + 1} by</span>
              ${(s.why || []).slice(0, 2).map((w) => `<span class="why-chip">${esc(w)}</span>`).join("")}
            </div>
            <div class="hero-actions">
              <button class="btn-cta" data-hero-recommend="${esc(s.slug)}">
                ${icon.spark}<span>Recommend like this</span>
              </button>
              <button class="btn-round" data-recommend="${esc(s.slug)}"
                      aria-label="Recommend from this title" title="Recommend from this title">${icon.plus}</button>
              <button class="btn-round" data-hero-info="${esc(s.slug)}" aria-label="Why this pick">${icon.info}</button>
            </div>
          </div>
        </div>`
      )
      .join("") +
      `<div class="hero-dots">${slides
        .map((_, i) => `<button class="hero-dot ${i === 0 ? "active" : ""}" data-dot="${i}" aria-label="Slide ${i + 1}"></button>`)
        .join("")}</div>`;

    state.heroIndex = 0;
    wireHero();
    startHeroRotation();
  }

  function showSlide(index) {
    const slides = $$(".hero-slide", $("#hero"));
    const dots = $$(".hero-dot", $("#hero"));
    if (!slides.length) return;
    const n = slides.length;
    state.heroIndex = ((index % n) + n) % n;
    slides.forEach((s, i) => s.classList.toggle("active", i === state.heroIndex));
    dots.forEach((d, i) => d.classList.toggle("active", i === state.heroIndex));
  }

  function startHeroRotation() {
    clearInterval(state.heroTimer);
    state.heroTimer = setInterval(() => showSlide(state.heroIndex + 1), 7000);
  }

  function wireHero() {
    const hero = $("#hero");
    $$("[data-dot]", hero).forEach((dot) =>
      dot.addEventListener("click", () => {
        showSlide(Number(dot.dataset.dot));
        startHeroRotation();
      })
    );
    $$("[data-hero-info]", hero).forEach((btn) =>
      btn.addEventListener("click", () => openDetail(btn.dataset.heroInfo))
    );
    $$("[data-hero-recommend]", hero).forEach((btn) =>
      btn.addEventListener("click", async () => {
        const slug = btn.dataset.heroRecommend;
        const title = findTitle(slug);
        await track(slug, "like", "hero");
        btn.classList.add("on");
        btn.innerHTML = `${icon.check}<span>Recommending like “${esc(title)}”</span>`;
        toast(`More like “${title}” — opening the ranked output`);
        setView("lab");
        await runLab();
        refreshShelf("for-you");
      })
    );
    $$("[data-hero-info]", hero).forEach((btn) =>
      btn.addEventListener("click", () => openDetail(btn.dataset.heroInfo, { focusExplain: true }))
    );
  }

  /* ------------------------------------------------------------ my list */
  function renderMyList() {
    const shelf = (state.bootstrap?.shelves || []).find((s) => s.id === "for-you");
    const track = $("#myListTrack");
    if (!shelf) return;
    $("#myListSub").textContent = shelf.subtitle || "Picked by the recommender";
    const items = shelf.items.slice(0, 10);
    track.innerHTML = items.map((it, i) => cardHTML(it, { surface: "my-list" })).join("");
  }

  function renderShelves() {
    const stack = $("#shelfStack");
    const shelves = (state.bootstrap?.shelves || []).filter(
      (s) => !["for-you"].includes(s.id)
    );
    stack.innerHTML = shelves.map((s) => railHTML(s, { reveal: true })).join("");
    wireRails(stack);
    observeReveals();
  }

  async function refreshShelf(id) {
    try {
      const data = await api(`/api/feed?id=${encodeURIComponent(id)}`);
      const shelf = data.shelves?.[0];
      if (!shelf) return;
      const host = $(`[data-shelf="${id}"]`);
      if (host) {
        const wrap = document.createElement("div");
        wrap.innerHTML = railHTML(shelf);
        host.replaceWith(wrap.firstElementChild);
        wireRails(document);
      }
      if (id === "for-you") {
        $("#myListSub").textContent = shelf.subtitle || "";
        $("#myListTrack").innerHTML = shelf.items
          .slice(0, 10)
          .map((it) => cardHTML(it, { surface: "my-list" }))
          .join("");
      }
    } catch (err) {
      /* ignore */
    }
  }

  /* --------------------------------------------------------- genre rail */
  const GENRE_RAIL = [
    "Action", "Drama", "Thriller", "Comedy", "Romance", "Sci-Fi",
    "Crime", "Fantasy", "Mystery", "Sport", "Animation", "Horror",
  ];

  function renderGenreRail() {
    const rail = $("#genreRail");
    if (!rail) return;
    const present = new Set();
    state.catalog.forEach((t) => (t.genres || []).forEach((g) => present.add(g)));
    const genres = GENRE_RAIL.filter((g) => present.has(g));
    rail.innerHTML =
      `<button class="genre-chip" data-genre="">For you</button>` +
      genres.map((g) => `<button class="genre-chip" data-genre="${esc(g)}">${esc(g)}</button>`).join("");

    $$(".genre-chip", rail).forEach((chip) =>
      chip.addEventListener("click", () => {
        $$(".genre-chip", rail).forEach((c) => c.classList.remove("active"));
        chip.classList.add("active");
        const genre = chip.dataset.genre;
        state.lab.genre = genre;
        const sel = $("#genreSelect");
        if (sel) sel.value = genre;
        setView("lab");
        runLab();
      })
    );
    $$(".genre-chip", rail)[0]?.classList.add("active");
  }

  /* -------------------------------------------------------- local banner */
  async function renderLocalBanner(origin) {
    const section = $("#localBannerSection");
    const host = $("#localBanner");
    if (!section || !host) return;
    if (!origin) {
      section.hidden = true;
      return;
    }
    try {
      const data = await api(`/api/feed?id=near-you&origin=${encodeURIComponent(origin)}`);
      const near = (data.shelves || [])[0];
      if (!near || !near.items.length) {
        section.hidden = true;
        return;
      }
      const city = origin.split(",")[0].trim();
      host.innerHTML = `
        <div>
          <div class="section-eyebrow">Location-aware ML</div>
          <h3>Cinema shot near <em>${esc(city)}</em></h3>
          <p>
            The recommender resolves <b>${esc(origin)}</b> to coordinates offline and scores every
            title by haversine distance to its filming locations, then blends that affinity with
            the rest of the ranking.
          </p>
          <div class="banner-actions">
            <button class="btn-cta" style="height:42px;padding:0 22px" data-view="lab">
              ${icon.spark}<span>Open in ML Lab</span>
            </button>
          </div>
        </div>
        <div class="banner-posters">
          ${near.items
            .slice(0, 4)
            .map(
              (i) => `<img src="${esc(posterOf(i))}" alt="${esc(i.title)}" title="${esc(i.title)}"
                        data-slug="${esc(i.slug)}" role="button" tabindex="0">`
            )
            .join("")}
        </div>`;
      section.hidden = false;
      $$(".banner-posters img", host).forEach((img) =>
        img.addEventListener("click", () => openDetail(img.dataset.slug))
      );
    } catch (err) {
      section.hidden = true;
    }
  }

  /* ------------------------------------------------------------ clusters */
  function clusterCardHTML(c, rank) {
    const moods = Object.entries(c.mood || {})
      .map(
        ([k, v]) => `
        <div class="mood-mini-row">
          <span>${esc(k)}</span>
          <span class="track"><i style="width:${Math.round((v / 1) * 100)}%"></i></span>
        </div>`
      )
      .join("");
    const posters = (c.members || [])
      .slice(0, 5)
      .map((m) => `<img src="/static/posters/${esc(m.slug)}.webp" alt="${esc(m.title)}" loading="lazy">`)
      .join("");
    return `
      <article class="cluster-card">
        <div class="cluster-rank">Cluster ${String(rank + 1).padStart(2, "0")}</div>
        <h3 class="cluster-name">${esc(c.label || "Unnamed")}</h3>
        <div class="cluster-meta">${c.size} titles · avg ${Number(c.avg_rating).toFixed(2)}★ · ~${c.avg_year}</div>
        <div class="mood-mini">${moods}</div>
        <div class="cluster-posters">${posters}</div>
      </article>`;
  }

  function renderClusterPreview() {
    const clusters = state.bootstrap?.clusters || [];
    $("#clusterPreview").innerHTML = clusters.map(clusterCardHTML).join("");
  }

  function renderClusterGrid() {
    const clusters = state.bootstrap?.clusters || [];
    $("#clusterGrid").innerHTML = clusters.map(clusterCardHTML).join("");
    const s = state.bootstrap?.stats;
    if (s) {
      $("#clusterStatsDesc").textContent =
        `k = ${s.clusters} selected by silhouette score (${s.silhouette}) · ` +
        `${(s.variance_ratio * 100).toFixed(1)}% variance retained by SVD · ` +
        `${s.vocab_size} TF-IDF features.`;
    }
  }

  /* --------------------------------------------------------------- views */
  function setView(view) {
    if (!["home", "movies", "series", "kids", "lab"].includes(view)) view = "home";
    state.view = view;
    $$(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${view}`));
    $$(".nav-link").forEach((b) => b.classList.toggle("active", b.dataset.view === view));
    window.scrollTo({ top: 0, behavior: "smooth" });
    if (view === "lab") runLab();
    if (view === "movies") renderCatalog("movie");
    if (view === "series") renderCatalog("series");
    if (view === "kids") renderKids();
    history.replaceState(null, "", view === "home" ? "#home" : `#${view}`);
  }

  /* ------------------------------------------------------------- catalog */
  function renderCatalog(kind) {
    const grid = kind === "series" ? $("#seriesGrid") : $("#catalogGrid");
    const genre = $("#catalogGenre").value;
    const era = $("#catalogEra").value;
    const sort = $("#catalogSort").value;

    let rows = state.catalog.filter((t) => (kind === "series" ? t.kind === "series" : t.kind === "movie"));
    if (genre) rows = rows.filter((t) => (t.genres || []).includes(genre));
    if (era) {
      rows = rows.filter((t) => {
        if (era === "new") return t.year >= 2015;
        if (era === "classic") return t.year < 2000;
        const decade = parseInt(era, 10);
        return Math.floor(t.year / 10) * 10 === decade;
      });
    }
    const sorters = {
      rating: (a, b) => b.rating - a.rating,
      newest: (a, b) => b.year - a.year,
      oldest: (a, b) => a.year - b.year,
      az: (a, b) => a.title.localeCompare(b.title),
    };
    rows = [...rows].sort(sorters[sort] || sorters.rating);

    $("#catalogCount").innerHTML = `<b>${rows.length}</b> titles`;
    grid.innerHTML = rows
      .map((t) =>
        cardHTML(
          {
            slug: t.slug,
            title: t.title,
            year: t.year,
            genres: t.genres,
            rating: t.rating,
            poster: `/static/posters/${t.slug}.webp`,
            kind: t.kind,
            reason: "critic rating",
          },
          { surface: "catalog" }
        )
      )
      .join("");
  }

  async function renderKids() {
    const grid = $("#kidsGrid");
    grid.innerHTML = "";
    try {
      const data = await api("/api/recommend?mood=0.95,0.45,0.1,0.7&genre=Animation&n=8");
      let items = data.items || [];
      if (items.length < 6) {
        const extra = await api("/api/recommend?mood=0.9,0.5,0.15,0.65&genre=Family&n=8");
        items = items.concat(extra.items || []);
      }
      if (items.length < 6) {
        const extra = await api("/api/recommend?mood=0.9,0.5,0.15,0.65&genre=Adventure&n=8");
        items = items.concat(extra.items || []);
      }
      const seen = new Set();
      grid.innerHTML = items
        .filter((i) => (seen.has(i.slug) ? false : seen.add(i.slug)))
        .map((i) => cardHTML(i, { surface: "kids" }))
        .join("");
    } catch (err) {
      grid.innerHTML = `<p style="color:var(--muted)">Could not load the family shelf.</p>`;
    }
  }

  /* ----------------------------------------------------------- lab panel */
  function buildLabControls() {
    const seedSelect = $("#seedSelect");
    const genreSelect = $("#genreSelect");
    const genres = new Set();
    state.catalog.forEach((t) => (t.genres || []).forEach((g) => genres.add(g)));

    seedSelect.innerHTML =
      `<option value="">— no seed, pure discovery —</option>` +
      state.catalog
        .slice()
        .sort((a, b) => a.title.localeCompare(b.title))
        .map((t) => `<option value="${esc(t.slug)}">${esc(t.title)} (${t.year})</option>`)
        .join("");

    genreSelect.innerHTML =
      `<option value="">Any genre</option>` +
      [...genres].sort().map((g) => `<option value="${esc(g)}">${esc(g)}</option>`).join("");

    $("#catalogGenre").innerHTML =
      `<option value="">All genres</option>` +
      [...genres].sort().map((g) => `<option value="${esc(g)}">${esc(g)}</option>`).join("");

    const moodMeta = {
      fun: "Fun",
      adrenaline: "Adrenaline",
      tension: "Tension",
      emotion: "Emotion",
    };
    $("#moodSliders").innerHTML = (BOOT.moods || []).map(
      (m, i) => `
      <div class="field" style="margin-bottom:10px">
        <label>${esc(moodMeta[m] || m)} <span class="val" data-mood-val="${i}">${state.lab.mood[i].toFixed(2)}</span></label>
        <input class="range" type="range" min="0" max="1" step="0.05" value="${state.lab.mood[i]}" data-mood="${i}">
      </div>`
    ).join("");

    const weightLabels = {
      content: "Story",
      cluster: "Cluster",
      mood: "Mood",
      rating: "Rating",
      novelty: "Novelty",
      locale: "Location",
    };
    $("#weightSliders").innerHTML = Object.keys(state.lab.weights)
      .filter((k) => weightLabels[k])
      .map(
        (k) => `
        <div class="weight-row">
          <span>${weightLabels[k]}</span>
          <input class="range" type="range" min="0" max="1" step="0.02" value="${state.lab.weights[k]}" data-weight="${k}">
          <span class="num" data-weight-val="${k}">${state.lab.weights[k].toFixed(2)}</span>
        </div>`
      )
      .join("");

    $$("[data-mood]", $("#moodSliders")).forEach((input) =>
      input.addEventListener("input", () => {
        const i = Number(input.dataset.mood);
        state.lab.mood[i] = Number(input.value);
        $(`[data-mood-val="${i}"]`).textContent = Number(input.value).toFixed(2);
      })
    );
    $$("[data-weight]", $("#weightSliders")).forEach((input) =>
      input.addEventListener("input", () => {
        const k = input.dataset.weight;
        state.lab.weights[k] = Number(input.value);
        $(`[data-weight-val="${k}"]`).textContent = Number(input.value).toFixed(2);
      })
    );

    seedSelect.addEventListener("change", () => {
      state.lab.seed = seedSelect.value;
      $("#seedVal").textContent = seedSelect.value
        ? findTitle(seedSelect.value)
        : "none";
      runLab();
    });
    $("#genreSelect").addEventListener("change", (e) => {
      state.lab.genre = e.target.value;
      runLab();
    });
    $("#eraSelect").addEventListener("change", (e) => {
      state.lab.era = e.target.value;
      runLab();
    });

    const originInput = $("#originInput");
    const originVal = $("#originVal");
    originInput.value = state.lab.origin;
    const submitOrigin = debounce(() => {
      state.lab.origin = originInput.value.trim();
      originVal.textContent = state.lab.origin || "off";
      runLab();
      refreshNearYou(state.lab.origin);
      renderLocalBanner(state.lab.origin);
      try {
        localStorage.setItem("moviehub:origin", state.lab.origin);
      } catch (err) { /* ignore */ }
    }, 500);
    originInput.addEventListener("input", submitOrigin);

    $("#catalogGenre").addEventListener("change", () => renderCatalog("movie"));
    $("#catalogEra").addEventListener("change", () => renderCatalog("movie"));
    $("#catalogSort").addEventListener("change", () => renderCatalog("movie"));

    $$("#personaliseSeg button").forEach((b) =>
      b.addEventListener("click", () => {
        $$("#personaliseSeg button").forEach((x) => x.classList.remove("active"));
        b.classList.add("active");
        state.lab.personalised = b.dataset.personalised === "1";
        runLab();
      })
    );

    $("#runRecs").addEventListener("click", () => runLab());
    $("#resetRecs").addEventListener("click", () => resetLab());
    $("#savePreset").addEventListener("click", async () => {
      try {
        localStorage.setItem("moviehub:preset", JSON.stringify(state.lab));
        toast("Preset saved on this device");
      } catch (err) {
        toast("Could not save preset");
      }
    });

    try {
      const preset = JSON.parse(localStorage.getItem("moviehub:preset") || "null");
      if (preset && preset.weights) {
        state.lab = { ...state.lab, ...preset };
      }
    } catch (err) {
      /* ignore */
    }
  }

  function resetLab() {
    state.lab = {
      seed: "",
      genre: "",
      era: "",
      origin: "",
      mood: [0.55, 0.6, 0.45, 0.55],
      weights: { ...BOOT.weights },
      personalised: false,
    };
    buildLabControls();
    runLab();
    toast("Recommender reset to defaults");
  }

  async function runLab(opts = {}) {
    const lab = state.lab;
    const params = new URLSearchParams();
    if (lab.seed) params.set("seed", lab.seed);
    if (lab.genre) params.set("genre", lab.genre);
    if (lab.era) params.set("era", lab.era);
    if (lab.origin) params.set("origin", lab.origin);
    params.set("mood", lab.mood.join(","));
    params.set("n", "18");
    if (lab.personalised) params.set("personalised", "1");
    Object.keys(lab.weights).forEach((k) => {
      if (lab.weights[k]) params.set(`w_${k}`, String(lab.weights[k]));
    });

    const grid = $("#labGrid");
    if (grid && !grid.children.length) {
      grid.innerHTML = Array.from({ length: 8 })
        .map(() => `<div class="skeleton skeleton-card"></div>`)
        .join("");
    }
    try {
      const data = await api(`/api/recommend?${params.toString()}`);
      state.recs = data.items || [];
      state.profile = data.profile || state.profile;
      $("#statCandidates").textContent = data.stats?.candidates ?? state.recs.length;
      $("#statReturned").textContent = state.recs.length;
      grid.innerHTML = state.recs.map(resultCardHTML).join("");

      const chips = [];
      /* Title.to_dict() exposes `title`; older payloads used `name`. */
      const seedName = data.seed && (data.seed.title || data.seed.name);
      if (seedName) {
        chips.push(`<span class="stat-pill accent">seed: <b>${esc(seedName)}</b></span>`);
      }
      if (lab.genre) chips.push(`<span class="stat-pill">genre <b>${esc(lab.genre)}</b></span>`);
      if (lab.era) chips.push(`<span class="stat-pill">era <b>${esc(lab.era)}</b></span>`);
      if (lab.origin)
        chips.push(
          `<span class="stat-pill">filmed near <b>${esc(lab.origin)}</b>${
            data.origin_coords
              ? ` · ${data.origin_coords.map((v) => v.toFixed(2)).join(", ")}`
              : ""
          }</span>`
        );
      if (lab.personalised) chips.push(`<span class="stat-pill accent">personalised</span>`);
      $("#activeFilters").innerHTML = chips.join("");
    } catch (err) {
      grid.innerHTML = `<p style="color:var(--muted)">Recommender unavailable.</p>`;
    }
  }

  async function refreshNearYou(origin) {
    if (!origin) return;
    try {
      const data = await api(`/api/feed`);
      const near = (data.shelves || []).find((s) => s.id === "near-you");
      if (!near) return;
      const existing = $('[data-shelf="near-you"]');
      const wrap = document.createElement("div");
      wrap.innerHTML = railHTML(near);
      if (existing) existing.replaceWith(wrap.firstElementChild);
      else $("#shelfStack").appendChild(wrap.firstElementChild);
      wireRails(document);
      observeReveals();
    } catch (err) {
      /* ignore */
    }
  }

  /* -------------------------------------------------------------- detail */
  let lastFocused = null;

  async function openDetail(slug, opts = {}) {
    if (!slug) return;
    lastFocused = document.activeElement;
    const modal = $("#modal");
    const scrim = $("#modalScrim");
    modal.innerHTML = `<div style="padding:60px;display:grid;place-items:center"><div class="skeleton skeleton-card" style="width:160px"></div></div>`;
    modal.classList.add("open");
    scrim.classList.add("open");
    document.body.style.overflow = "hidden";
    track(slug, "view", "detail");

    try {
      const data = await api(`/api/movie/${encodeURIComponent(slug)}`);
      const m = data.movie;
      const explainRows = ["story", "taste_cluster", "mood_match", "critic_rating", "filmed_near_you", "fresh_pick"];
      const labels = {
        story: "Story & genre",
        taste_cluster: "Taste cluster",
        mood_match: "Mood match",
        critic_rating: "Audience rating",
        filmed_near_you: "Filmed near you",
        fresh_pick: "Fresh pick",
      };
      const similar = (data.similar || []).slice(0, 6);
      const maxPart = Math.max(
        ...similar.map((s) => Math.max(...Object.values(s.explain?.parts || { story: 0.1 }))),
        0.2
      );
      const selfExplain = similar[0]?.explain?.parts;
      const selfActive = similar[0]?.explain?.active;

      modal.innerHTML = `
        <div class="modal-hero ${data.backdrop ? "" : "no-art"}">
          <img src="${data.backdrop || data.poster}" alt="" class="${data.backdrop ? "" : "is-poster"}"
               onerror="this.src='${data.poster}'; this.classList.add('is-poster')">
          <button class="modal-close" id="modalClose" aria-label="Close">${icon.close}</button>
        </div>
        <div class="modal-body">
          <div>
            <img class="modal-poster" src="${data.poster}" alt="${esc(m.title)} poster">
            <div style="margin-top:14px;display:flex;gap:8px;flex-wrap:wrap">
              <button class="btn-primary" style="height:38px" id="modalMore">
                ${icon.spark.replace("<svg", '<svg width="12" height="12" style="vertical-align:-1px"')} More like this
              </button>
              <button class="btn-ghost" style="height:38px;flex:1" id="modalLess">
                ${icon.thumbDown.replace("<svg", '<svg width="12" height="12" style="vertical-align:-1px"')} Less
              </button>
            </div>
            <div style="margin-top:8px;display:flex;gap:8px">
              <button class="btn-ghost" style="height:36px;flex:1" id="modalRecommend" title="Seed the recommender with this title">
                ${icon.plus.replace("<svg", '<svg width="12" height="12" style="vertical-align:-1px"')} Recommend from this
              </button>
            </div>
          </div>
          <div>
            <h2 class="modal-title">${esc(m.title)}</h2>
            <div class="modal-meta">
              ${starLine(Number(m.rating))}
              <span>${m.year}</span>
              <span style="opacity:.4">•</span>
              <span>${esc(m.kind === "series" ? "Series" : "Feature film")}</span>
              <span style="opacity:.4">•</span>
              <span>${data.cluster ? esc(data.cluster.label) : ""}</span>
            </div>
            <p class="modal-desc">${esc(data.series?.blurb || m.description || "")}</p>
            <div class="genre-tags">${(m.genres || [])
              .map((g) => `<span class="genre-tag">${esc(g)}</span>`)
              .join("")}</div>

            <div class="explain-table" id="modalExplain" tabindex="-1">
              <div style="font-size:10px;letter-spacing:1.6px;text-transform:uppercase;color:var(--muted-2);margin-bottom:4px">
                ${selfExplain ? "Why the model surfaced this" : "Model signals"}
              </div>
              ${
                selfExplain
                  ? explainRows
                      .map((k) => {
                        const v = Number(selfExplain[k] || 0);
                        const on = selfActive ? selfActive[k] !== false : v > 0;
                        if (!on) {
                          return `<div class="explain-row muted">
                            <span>${labels[k]}</span>
                            <span class="track"><i style="width:0%"></i></span>
                            <b>no data yet</b>
                          </div>`;
                        }
                        return `<div class="explain-row">
                          <span>${labels[k]}</span>
                          <span class="track"><i style="width:${Math.min(100, (v / maxPart) * 100)}%"></i></span>
                          <b>${(v * 100).toFixed(0)}</b>
                        </div>`;
                      })
                      .join("")
                  : `<div class="explain-row"><span>Bayesian score</span><span class="track"><i style="width:${data.bayesian_rating * 10}%"></i></span><b>${data.bayesian_rating}</b></div>`
              }
            </div>

            <div class="shelf-head" style="margin-bottom:10px">
              <h3 class="shelf-title" style="font-size:14px">More like this</h3>
            </div>
            <div class="modal-similar">
              ${similar
                .map(
                  (s) => `
                  <button class="card" data-slug="${esc(s.slug)}" data-surface="modal" aria-label="${esc(s.title)}" style="aspect-ratio:2/3">
                    <img src="${esc(posterOf(s))}" alt="${esc(s.title)}" loading="lazy">
                    <div class="card-info"><div class="card-title">${esc(s.title)}</div></div>
                  </button>`
                )
                .join("")}
            </div>
          </div>
        </div>`;

      $("#modalClose").addEventListener("click", closeDetail);
      $("#modalMore").addEventListener("click", async () => {
        await track(m.slug, "like", "modal");
        toast(`Noted — expect more like “${m.title}”`);
        $("#modalMore").innerHTML = `${icon.check.replace("<svg", '<svg width="12" height="12" style="vertical-align:-1px"')} In your taste`;
        refreshShelf("for-you");
      });
      $("#modalLess").addEventListener("click", async () => {
        await track(m.slug, "skip", "modal");
        toast(`Got it — fewer picks like “${m.title}”`);
        $("#modalLess").innerHTML = `${icon.check.replace("<svg", '<svg width="12" height="12" style="vertical-align:-1px"')} Noted`;
        refreshShelf("for-you");
      });
      $("#modalRecommend").addEventListener("click", () => {
        closeDetail();
        recommendFrom(m.slug, "modal");
      });
      $$("[data-slug]", modal).forEach((el) =>
        el.addEventListener("click", (e) => {
          if (e.target.closest("#modalMore") || e.target.closest("#modalLess") || e.target.closest("#modalRecommend")) return;
          openDetail(el.dataset.slug);
        })
      );

      if (opts.focusExplain) {
        const explain = $("#modalExplain");
        if (explain) {
          explain.scrollIntoView({ block: "center", behavior: "smooth" });
          explain.classList.add("flash");
          setTimeout(() => explain.classList.remove("flash"), 1400);
        }
      }
    } catch (err) {
      modal.innerHTML = `<div style="padding:60px;text-align:center;color:var(--muted)">Could not load this title.</div>`;
    }
  }

  function closeDetail() {
    $("#modal").classList.remove("open");
    $("#modalScrim").classList.remove("open");
    document.body.style.overflow = "";
    if (lastFocused && lastFocused.focus) lastFocused.focus();
  }

  /* -------------------------------------------------------------- search */
  const doSearch = debounce(async (q) => {
    const box = $("#searchResults");
    if (!q) {
      box.hidden = true;
      return;
    }
    try {
      const data = await api(`/api/search?q=${encodeURIComponent(q)}`);
      state.searchItems = data.results || [];
      state.searchIndex = -1;
      if (!state.searchItems.length) {
        box.innerHTML = `<div class="search-empty">No titles match “${esc(q)}”.</div>`;
      } else {
        box.innerHTML = state.searchItems
          .map(
            (r, i) => `
            <button class="search-item" data-index="${i}" data-slug="${esc(r.slug)}">
              <img src="${esc(posterOf(r))}" alt="">
              <span class="search-item-info">
                <span class="search-item-title">${esc(r.title)}</span>
                <span class="search-item-meta">${r.year} · ${esc((r.genres || []).join(" / "))} · ★ ${r.rating}</span>
              </span>
            </button>`
          )
          .join("");
        $$(".search-item", box).forEach((el) =>
          el.addEventListener("click", () => {
            closeSearch();
            openDetail(el.dataset.slug);
          })
        );
      }
      box.hidden = false;
    } catch (err) {
      box.hidden = true;
    }
  }, 160);

  function openSearch() {
    $("#searchScrim").classList.add("open");
    $("#searchPanel").classList.add("open");
    const input = $("#searchInput");
    input.focus();
    input.select();
    doSearch(input.value);
  }

  function closeSearch() {
    $("#searchScrim").classList.remove("open");
    $("#searchPanel").classList.remove("open");
    $("#searchResults").hidden = true;
  }

  function wireSearch() {
    const input = $("#searchInput");
    $("#searchToggle").addEventListener("click", openSearch);
    $("#searchScrim").addEventListener("click", closeSearch);
    input.addEventListener("input", () => doSearch(input.value.trim()));
    input.addEventListener("keydown", (e) => {
      if (e.key === "Escape") return closeSearch();
      const items = $$(".search-item", $("#searchResults"));
      if (!items.length) return;
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault();
        state.searchIndex =
          e.key === "ArrowDown"
            ? (state.searchIndex + 1) % items.length
            : (state.searchIndex - 1 + items.length) % items.length;
        items.forEach((el, i) => el.classList.toggle("active", i === state.searchIndex));
        items[state.searchIndex].scrollIntoView({ block: "nearest" });
      }
      if (e.key === "Enter" && state.searchIndex >= 0) {
        e.preventDefault();
        const slug = items[state.searchIndex].dataset.slug;
        closeSearch();
        openDetail(slug);
      }
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        closeSearch();
        closeDetail();
      }
      const typing = ["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement?.tagName);
      if ((e.key === "/" || (e.key === "k" && (e.metaKey || e.ctrlKey))) && !typing) {
        e.preventDefault();
        openSearch();
      }
    });
  }

  /* ------------------------------------------------------------ profile */
  async function openProfile() {
    try {
      const data = await api("/api/profile");
      const p = data.profile || {};
      const genreBars = (p.genres || [])
        .map(
          (g) => `
          <div class="explain-row">
            <span>${esc(g.name)}</span>
            <span class="track"><i style="width:${g.pct}%"></i></span>
            <b>${g.pct}</b>
          </div>`
        )
        .join("");
      const moodBars = (p.moods || [])
        .map(
          (m) => `
          <div class="explain-row">
            <span>${esc(m.name)}</span>
            <span class="track"><i style="width:${m.pct}%"></i></span>
            <b>${m.pct}</b>
          </div>`
        )
        .join("");

      const modal = $("#modal");
      modal.innerHTML = `
        <div class="modal-hero" style="height:170px">
          <img src="/static/backdrops/blade-runner-2049.webp" alt="">
          <button class="modal-close" id="modalClose" aria-label="Close">${icon.close}</button>
        </div>
        <div class="modal-body" style="grid-template-columns:1fr;margin-top:-50px">
          <div>
            <h2 class="modal-title">Your taste profile</h2>
            <p class="modal-desc" style="margin-bottom:14px">
              This is the model's picture of you — the only thing that drives the recommendations.
              ${p.confidence >= 100
                ? "It has enough signal to rank confidently."
                : `Tell it more: a few <b>More like this</b> / <b>Less like this</b> clicks sharpen it fast.`}
              Everything lives in a cookie; there is no account and no personal data on the server.
            </p>

            <div class="confidence-block">
              <div class="confidence-head">
                <span>How well it knows you</span>
                <b>${p.confidence || 0}%</b>
              </div>
              <div class="confidence-bar"><i style="width:${Math.max(3, p.confidence || 0)}%"></i></div>
              <div class="confidence-legend">
                <span><b>${(p.signals || {}).liked || 0}</b> liked</span>
                <span><b>${(p.signals || {}).disliked || 0}</b> disliked</span>
                <span><b>${(p.signals || {}).engaged || 0}</b> engaged</span>
              </div>
            </div>

            <div class="explain-table">
              <div style="font-size:10px;letter-spacing:1.6px;text-transform:uppercase;color:var(--muted-2);margin-bottom:6px">Genre affinity</div>
              ${genreBars || `<div class="explain-row"><span style="grid-column:1/-1;color:var(--muted-2)">Interact with titles to build your profile</span></div>`}
            </div>
            <div class="explain-table">
              <div style="font-size:10px;letter-spacing:1.6px;text-transform:uppercase;color:var(--muted-2);margin-bottom:6px">Mood vector</div>
              ${moodBars}
            </div>
            ${
              (data.liked || []).length
                ? `<div class="shelf-head" style="margin:6px 0 10px"><h3 class="shelf-title" style="font-size:14px">Liked</h3></div>
                   <div class="modal-similar" style="grid-template-columns:repeat(6,1fr)">
                   ${data.liked
                     .slice(-6)
                     .map(
                       (slug) => `<button class="card" data-slug="${esc(slug)}" aria-label="${esc(findTitle(slug))}">
                         <img src="/static/posters/${esc(slug)}.webp" alt="${esc(findTitle(slug))}">
                         <div class="card-info"><div class="card-title">${esc(findTitle(slug))}</div></div>
                       </button>`
                     )
                     .join("")}</div>`
                : ""
            }
          </div>
        </div>`;
      modal.classList.add("open");
      $("#modalScrim").classList.add("open");
      document.body.style.overflow = "hidden";
      $("#modalClose").addEventListener("click", closeDetail);
      $$("[data-slug]", modal).forEach((el) =>
        el.addEventListener("click", () => openDetail(el.dataset.slug))
      );
    } catch (err) {
      toast("Could not load your profile");
    }
  }

  /* ------------------------------------------------------------ helpers */
  function findTitle(slug) {
    const t = state.catalog.find((x) => x.slug === slug);
    return t ? t.title : slug;
  }

  function observeReveals() {
    if (!("IntersectionObserver" in window)) {
      $$(".reveal").forEach((el) => el.classList.add("in"));
      return;
    }
    const io = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("in");
            io.unobserve(entry.target);
          }
        });
      },
      { rootMargin: "0px 0px -60px 0px", threshold: 0.06 }
    );
    $$(".reveal:not(.in)").forEach((el) => io.observe(el));
  }

  function renderPosterWall() {
    const wall = $("#posterWall");
    if (!wall) return;
    const slugs = [
      "dune-part-two", "rrr", "the-batman", "oppenheimer", "interstellar", "baahubali-2",
      "john-wick", "kantara", "raya-and-the-last-dragon", "sholay", "parasite", "spider-verse",
      "vikram", "3-idiots", "blade-runner-2049", "pushpa", "the-dark-knight", "drishyam",
    ];
    wall.innerHTML = Array.from({ length: 84 })
      .map((_, i) => {
        const slug = slugs[i % slugs.length];
        return `<img src="/static/posters/${slug}.webp" alt="" loading="lazy">`;
      })
      .join("");
  }

  /* --------------------------------------------------------- recommend-from
     The "+" affordance means "recommend from this title": it teaches the
     engine that this film is a good seed, then opens the ranked output so the
     user sees the consequence immediately. It is NOT a save-to-list button. */
  async function recommendFrom(slug, origin) {
    const title = findTitle(slug);
    if (!title) return;

    // Seed the lab state BEFORE switching views: setView("lab") already kicks
    // off a runLab(), and a stale seed there would race the seeded one.
    state.lab.seed = slug;
    const sel = $("#seedSelect");
    if (sel) sel.value = slug;
    const seedVal = $("#seedVal");
    if (seedVal) seedVal.textContent = title;

    await track(slug, "like", origin || "recommend-seed");
    toast(`Recommending from “${title}” — taste vector updated`);
    setView("lab"); // seeds are already set, so its runLab() is the seeded run
    refreshShelf("for-you");
  }

  /* ------------------------------------------------------------- wiring */
  function wireCardDelegation() {
    document.addEventListener("click", async (e) => {
      const viewBtn = e.target.closest("[data-view]");
      if (viewBtn && !e.target.closest(".card")) {
        e.preventDefault();
        setView(viewBtn.dataset.view);
        return;
      }

      /* "+" on a hero slide or a card means "recommend from this title" */
      const recBtn = e.target.closest("[data-recommend]");
      if (recBtn) {
        e.preventDefault();
        e.stopPropagation();
        const slug = recBtn.dataset.recommend;
        if (!slug) return;
        recBtn.classList.add("spin");
        await recommendFrom(slug, recBtn.closest(".hero") ? "hero" : "card");
        return;
      }

      const actBtn = e.target.closest("[data-act]");
      if (actBtn) {
        e.preventDefault();
        e.stopPropagation();
        const card = actBtn.closest("[data-slug]");
        const slug = card?.dataset.slug || actBtn.dataset.slug;
        const act = actBtn.dataset.act;
        if (!slug) return;
        if (act === "info") return openDetail(slug, { focusExplain: true });

        /* Explicit taste feedback: these are the two strongest signals the
           engine receives, and the only ones a user can give on purpose. */
        if (act === "more") {
          await track(slug, "like", card?.dataset.surface || "card");
          toast(`More like “${findTitle(slug)}” — taste vector updated`);
          refreshShelf("for-you");
          if (state.view === "lab") runLab({ silent: true });
          return;
        }
        if (act === "less") {
          await track(slug, "skip", card?.dataset.surface || "card");
          toast(`Fewer picks like “${findTitle(slug)}”`);
          refreshShelf("for-you");
          if (state.view === "lab") runLab({ silent: true });
          return;
        }
        if (act === "add") {
          // Kept for the ML Lab's explicit save action; "+" no longer uses it.
          await track(slug, "add", card?.dataset.surface);
          actBtn.innerHTML = icon.check;
          toast(`Saved “${findTitle(slug)}” to your taste history`);
          return;
        }
        if (act === "like") {
          const wasLiked = liked.has(slug);
          await track(slug, wasLiked ? "unlike" : "like", card?.dataset.surface);
          const selector =
            `[data-slug="${slug}"] [data-act="like"],` +
            ` [data-act="like"][data-slug="${slug}"]`;
          $$(selector).forEach((btn) => {
            btn.classList.toggle("on", !wasLiked);
            btn.innerHTML = wasLiked ? icon.heart : icon.heartFill;
          });
          toast(wasLiked ? "Removed from your taste profile" : `Liked “${findTitle(slug)}”`);
          refreshShelf("for-you");
          return;
        }
      }

      const card = e.target.closest(".card[data-slug]");
      if (card) openDetail(card.dataset.slug);
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && document.activeElement?.classList.contains("card")) {
        openDetail(document.activeElement.dataset.slug);
      }
    });
  }

  function wireChrome() {
    const topbar = $("#topbar");
    const onScroll = () => topbar.classList.toggle("scrolled", window.scrollY > 24);
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();

    $("#modalScrim").addEventListener("click", closeDetail);
    $("#profileBtn").addEventListener("click", openProfile);
    $(".avatar").addEventListener("click", openProfile);
  }

  /* --------------------------------------------------------------- boot */
  async function boot() {
    renderPosterWall();
    wireChrome();
    wireSearch();
    wireCardDelegation();

    // Fast first paint: skeletons
    $("#shelfStack").innerHTML = Array.from({ length: 2 })
      .map(
        () => `
        <div class="rail-block" style="margin-bottom:34px">
          <div class="skeleton" style="height:16px;width:220px;margin-bottom:14px"></div>
          <div class="rail-track">${Array.from({ length: 8 })
            .map(() => `<div class="skeleton skeleton-card"></div>`)
            .join("")}</div>
        </div>`
      )
      .join("");

    let origin = "";
    try {
      origin = localStorage.getItem("moviehub:origin") || "";
    } catch (err) {
      origin = "";
    }
    if (origin) {
      state.lab.origin = origin;
      const input = $("#originInput");
      if (input) input.value = origin;
      const val = $("#originVal");
      if (val) val.textContent = origin;
    }

    try {
      const data = await api(
        `/api/bootstrap${origin ? `?origin=${encodeURIComponent(origin)}` : ""}`
      );
      state.bootstrap = data;
      state.catalog = data.catalog || [];

      renderHero();
      renderMyList();
      renderShelves();
      renderClusterPreview();
      renderGenreRail();

      buildLabControls();
      if (origin) {
        await refreshNearYou(origin);
        renderLocalBanner(origin);
      }

      // Build a lightweight client catalogue from shelves + API for search/filters
      await hydrateCatalog();

      if (!state.lab.seed) runLab();
      observeReveals();

      const hash = (location.hash || "").replace("#", "");
      if (hash && ["movies", "series", "kids", "lab"].includes(hash)) setView(hash);
    } catch (err) {
      console.error(err);
      $("#shelfStack").innerHTML = `<p style="color:var(--muted)">Could not reach the recommender API.</p>`;
    }
  }

  async function hydrateCatalog() {
    try {
      const data = await api("/api/catalog");
      state.catalog = (data.catalog || []).map((t) => ({
        slug: t.slug,
        title: t.title,
        year: t.year,
        genres: t.genres,
        rating: t.rating,
        kind: t.kind || "movie",
      }));
    } catch (err) {
      // Fall back to whatever the shelves gave us.
      const bySlug = new Map();
      (state.bootstrap?.shelves || []).forEach((s) =>
        s.items.forEach((i) => bySlug.set(i.slug, i))
      );
      state.catalog = [...bySlug.values()].map((i) => ({
        slug: i.slug,
        title: i.title,
        year: i.year,
        genres: i.genres,
        rating: i.rating,
        kind: i.kind || "movie",
      }));
    }
    fillSeedSelect();
    fillGenreSelects();
    renderCatalog("movie");
    renderCatalog("series");
  }

  function fillSeedSelect() {
    const seedSelect = $("#seedSelect");
    if (!seedSelect || !state.catalog.length) return;
    const current = seedSelect.value;
    seedSelect.innerHTML =
      `<option value="">— no seed, pure discovery —</option>` +
      state.catalog
        .slice()
        .sort((a, b) => a.title.localeCompare(b.title))
        .map((t) => `<option value="${esc(t.slug)}">${esc(t.title)} (${t.year})</option>`)
        .join("");
    if (current) seedSelect.value = current;
  }

  function fillGenreSelects() {
    const genres = new Set();
    state.catalog.forEach((t) => (t.genres || []).forEach((g) => genres.add(g)));
    const opts =
      `<option value="">Any genre</option>` +
      [...genres].sort().map((g) => `<option value="${esc(g)}">${esc(g)}</option>`).join("");
    const lab = $("#genreSelect");
    if (lab) {
      const cur = lab.value;
      lab.innerHTML = opts;
      if (cur) lab.value = cur;
    }
    const cat = $("#catalogGenre");
    if (cat) {
      const cur = cat.value;
      cat.innerHTML = opts.replace("Any genre", "All genres");
      if (cur) cat.value = cur;
    }
  }

  document.addEventListener("DOMContentLoaded", boot);
})();
