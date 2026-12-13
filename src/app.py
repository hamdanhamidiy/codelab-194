import base64
import html
from pathlib import Path
import re

import pandas as pd
import streamlit as st

from recommender import DATA_DIR, load_data_and_model, recommend_movies, remove_year_from_title, to_norm

ROOT_DIR = Path(__file__).resolve().parents[1]
ASSETS_DIR = ROOT_DIR / 'assets'
COMPONENTS_DIR = ROOT_DIR / 'components' / 'cinematic'
FAVICON_PATH = ASSETS_DIR / 'icons' / 'favicon.svg'

st.set_page_config(
    page_title='Content-Based Movie Recommendation',
    page_icon=str(FAVICON_PATH) if FAVICON_PATH.exists() else None,
    layout='wide',
    initial_sidebar_state='collapsed',
)


@st.cache_data(show_spinner=False)
def encode_asset(path_str: str, mime: str) -> str:
    path = Path(path_str)
    if not path.exists():
        return ''
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


@st.cache_data(show_spinner=False)
def load_hero_html(total_movies: int) -> str:
    template_path = COMPONENTS_DIR / 'hero.html'
    raw = template_path.read_text(encoding='utf-8')
    fallback_uri = encode_asset(str(ASSETS_DIR / 'images' / 'film_reel_fallback.webp'), 'image/webp')
    grain_uri = encode_asset(str(ASSETS_DIR / 'textures' / 'film_grain.webp'), 'image/webp')
    return (
        raw.replace('__FALLBACK_URI__', fallback_uri)
        .replace('__GRAIN_URI__', grain_uri)
        .replace('__TOTAL_MOVIES__', f'{total_movies:,}')
    )


@st.cache_data(show_spinner=False)
def load_movie_years() -> dict[str, str]:
    movies = pd.read_csv(DATA_DIR / 'movies.csv', usecols=['title'])
    year_map: dict[str, str] = {}
    for raw_title in movies['title'].dropna().astype(str):
        match = re.search(r'\((\d{4})\)\s*$', raw_title)
        if match:
            norm = to_norm(remove_year_from_title(raw_title))
            year_map.setdefault(norm, match.group(1))
    return year_map


@st.cache_resource(show_spinner='Loading archive and recommendation model...')
def load_resources():
    return load_data_and_model()


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=Inter:wght@400;500&family=Space+Grotesk:wght@500;600;700&display=swap');

    :root {
        --obsidian: #101010;
        --ivory: #F1EFE7;
        --charcoal: #222222;
        --silver: #A5A5A5;
        --red: #C93C32;
        --hairline: rgba(16, 16, 16, 0.16);
    }

    html, body, .stApp {
        background-color: var(--ivory);
        color: var(--obsidian);
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        overflow-x: hidden;
    }

    header[data-testid="stHeader"] {
        display: none !important;
    }

    /* Full-bleed top for Hero, editorial padding for content below */
    .block-container,
    div[data-testid="stMainBlockContainer"] {
        max-width: 100% !important;
        padding: 0 !important;
        margin-top: 0 !important;
    }

    /* Fullscreen Hero iframe wrapper */
    iframe[title="st.iframe"] {
        display: block;
        width: 100% !important;
        border: 0 !important;
    }

    /* Editorial container for Sections 02, 03, Footer */
    .cine-wrap {
        max-width: 1240px;
        margin: 0 auto;
        padding: 0 44px;
    }

    /* Swiss section divider */
    .cine-section-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 8px;
        padding: 64px 0 22px 0;
        border-bottom: 1px solid var(--obsidian);
        margin-bottom: 42px;
    }
    .cine-mono {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 11px;
        letter-spacing: 0.12em;
        text-transform: uppercase;
        color: var(--charcoal);
    }
    .cine-mono-muted {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 11px;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #6E6E6E;
    }
    .cine-red-dot {
        display: inline-block;
        width: 6px;
        height: 6px;
        background: var(--red);
        margin-right: 9px;
        vertical-align: middle;
    }

    /* Section 02 — Asymmetrical Editorial Discovery */
    .disc-heading {
        font-family: 'Space Grotesk', sans-serif;
        font-size: clamp(36px, 4.4vw, 58px);
        font-weight: 600;
        line-height: 0.98;
        letter-spacing: -0.045em;
        color: var(--obsidian);
        margin: 0 0 18px 0;
    }
    .disc-copy {
        font-size: 15px;
        line-height: 1.6;
        color: #4A4A4A;
        max-width: 34ch;
        margin: 0 0 36px 0;
    }

    /* Analog 35mm vertical film strip ornament (moves subtly on scroll) */
    .disc-strip-viewport {
        height: 150px;
        overflow: hidden;
        border-top: 1px solid var(--hairline);
        border-bottom: 1px solid var(--hairline);
        position: relative;
        max-width: 280px;
    }
    #cine-discovery-strip {
        display: flex;
        flex-direction: column;
        gap: 6px;
        padding: 6px 0;
        will-change: transform;
    }
    .strip-row {
        display: grid;
        grid-template-columns: 12px 1fr 12px;
        align-items: center;
        gap: 8px;
        height: 36px;
        border-top: 1px solid rgba(16, 16, 16, 0.14);
        border-bottom: 1px solid rgba(16, 16, 16, 0.14);
        background: rgba(16, 16, 16, 0.03);
        padding: 0 4px;
    }
    .strip-perf {
        width: 6px;
        height: 10px;
        background: var(--obsidian);
        opacity: 0.22;
        margin: 0 auto;
    }
    .strip-code {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 10px;
        letter-spacing: 0.14em;
        color: #666666;
        display: flex;
        justify-content: space-between;
    }

    /* Sharp Swiss Styling for Native Streamlit Form Inputs */
    div[data-testid="stForm"] {
        border: 1px solid var(--obsidian) !important;
        border-radius: 0px !important;
        padding: 28px !important;
        background: #F6F4EE !important;
    }
    div[data-testid="stTextInput"] label,
    div[data-testid="stNumberInput"] label {
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 11px !important;
        letter-spacing: 0.1em !important;
        text-transform: uppercase !important;
        color: var(--charcoal) !important;
    }
    div[data-testid="stTextInput"] input,
    div[data-testid="stNumberInput"] input {
        background-color: var(--ivory) !important;
        border: 1px solid rgba(16, 16, 16, 0.35) !important;
        border-radius: 0px !important;
        color: var(--obsidian) !important;
        font-family: 'Inter', sans-serif !important;
        font-size: 15px !important;
        padding: 10px 12px !important;
    }
    div[data-testid="stTextInput"] input:focus,
    div[data-testid="stNumberInput"] input:focus {
        border-color: var(--obsidian) !important;
        box-shadow: inset 0 0 0 1px var(--obsidian) !important;
    }
    div[data-testid="stFormSubmitButton"] button {
        background-color: var(--obsidian) !important;
        color: var(--ivory) !important;
        border: 1px solid var(--obsidian) !important;
        border-radius: 0px !important;
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 12px !important;
        letter-spacing: 0.12em !important;
        text-transform: uppercase !important;
        padding: 12px 20px !important;
        margin-top: 8px !important;
        transition: background-color 0.2s ease, border-color 0.2s ease !important;
    }
    div[data-testid="stFormSubmitButton"] button:hover {
        background-color: var(--red) !important;
        border-color: var(--red) !important;
        color: var(--ivory) !important;
    }

    /* Sharp Expander */
    div[data-testid="stExpander"] {
        border: 1px solid var(--hairline) !important;
        border-radius: 0px !important;
        background: transparent !important;
        margin-top: 14px !important;
    }

    /* Section 03 — Editorial Movie Catalogue */
    .cat-header-row {
        display: flex;
        align-items: flex-end;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 16px;
        margin-bottom: 28px;
    }
    .cat-heading {
        font-family: 'Space Grotesk', sans-serif;
        font-size: clamp(34px, 4.2vw, 54px);
        font-weight: 600;
        line-height: 0.98;
        letter-spacing: -0.045em;
        color: var(--obsidian);
        margin: 0;
    }
    .query-strip {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 16px;
        padding: 16px 20px;
        border: 1px solid var(--obsidian);
        background: var(--obsidian);
        color: var(--ivory);
        margin-bottom: 28px;
    }
    .query-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 20px;
        font-weight: 600;
        letter-spacing: -0.02em;
    }
    .query-meta {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 11px;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: var(--silver);
    }
    .query-badge {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 11px;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: var(--ivory);
        border: 1px solid var(--red);
        background: var(--red);
        padding: 4px 10px;
    }

    /* Minimalist Swiss Typographic Result List (No Images) */
    .cat-list {
        border-top: 1px solid var(--obsidian);
    }
    .cat-row {
        display: grid;
        grid-template-columns: 52px 1fr 180px;
        align-items: center;
        gap: 24px;
        padding: 20px 14px;
        border-bottom: 1px solid var(--hairline);
        background: transparent;
        transition: background-color 0.2s ease, padding-left 0.2s ease;
        animation: cardReveal 0.45s cubic-bezier(0.16, 1, 0.3, 1) both;
    }
    .cat-row:hover {
        background: #E9E6DC;
        padding-left: 22px;
    }
    .cat-rank {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 12px;
        font-weight: 500;
        letter-spacing: 0.1em;
        color: var(--obsidian);
    }
    .cat-row:hover .cat-rank {
        color: var(--red);
    }
    .cat-title-line {
        display: flex;
        align-items: baseline;
        flex-wrap: wrap;
        gap: 10px;
    }
    .cat-title {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 20px;
        font-weight: 600;
        line-height: 1.2;
        letter-spacing: -0.025em;
        color: var(--obsidian);
        margin: 0;
    }
    .cat-year {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 11px;
        letter-spacing: 0.08em;
        color: #666666;
    }
    .cat-genres {
        font-size: 12px;
        color: #5A5A5A;
        margin-top: 4px;
        line-height: 1.4;
    }
    .cat-sim-col {
        text-align: right;
    }
    .cat-sim-row {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 11px;
        letter-spacing: 0.08em;
        color: #666666;
        margin-bottom: 6px;
    }
    .cat-sim-val {
        color: var(--obsidian);
        font-weight: 500;
    }
    .cat-bar-track {
        width: 100%;
        height: 2px;
        background: rgba(16, 16, 16, 0.15);
    }
    .cat-bar-fill {
        height: 100%;
        background: var(--red);
    }

    .cat-empty {
        border: 1px solid var(--hairline);
        padding: 44px 24px;
        text-align: center;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 12px;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #666666;
    }

    /* Minimal Footer */
    .cine-footer {
        margin-top: 84px;
        padding: 28px 0 48px 0;
        border-top: 1px solid var(--obsidian);
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 16px;
    }
    .footer-brand {
        font-family: 'Space Grotesk', sans-serif;
        font-size: 14px;
        font-weight: 600;
        letter-spacing: -0.02em;
        color: var(--obsidian);
    }
    .footer-meta {
        font-family: 'IBM Plex Mono', monospace;
        font-size: 11px;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #5E5E5E;
        text-align: right;
    }

    @keyframes cardReveal {
        from { opacity: 0; transform: translateY(14px); }
        to { opacity: 1; transform: translateY(0); }
    }

    @media (max-width: 680px) {
        .cine-wrap { padding: 0 20px; }
        .cat-row { grid-template-columns: 36px 1fr; gap: 12px; }
        .cat-sim-col { grid-column: 2; text-align: left; }
        .footer-meta { text-align: left; }
    }
    @media (prefers-reduced-motion: reduce) {
        .cat-row { animation: none !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

try:
    df, X, nn, norm_to_index = load_resources()
except Exception as error:
    st.error(f'Failed to load dataset or model: {error}')
    st.stop()

unique_titles = df['title'].nunique()
movie_years = load_movie_years()

# ------------------------------------------------------------------
# SECTION 01 — Cinematic Hero (Three.js 3D Film Reel + Scroll Scrub)
# ------------------------------------------------------------------
st.iframe(load_hero_html(unique_titles), height=740, width='stretch')

# ------------------------------------------------------------------
# SECTION 02 — Movie Discovery (Asymmetrical Swiss Editorial Layout)
# ------------------------------------------------------------------
st.markdown(
    '<div id="cine-discovery" class="cine-wrap">'
    '<div class="cine-section-bar">'
    '<span class="cine-mono"><span class="cine-red-dot"></span>02 / PENCARIAN FILM</span>'
    '<span class="cine-mono-muted">TF-IDF · COSINE NEAREST NEIGHBORS</span>'
    '</div></div>',
    unsafe_allow_html=True,
)

# Use centered editorial columns matching .cine-wrap proportions
_, col_left, col_gap, col_right, _ = st.columns([0.04, 0.95, 0.08, 1.25, 0.04])

with col_left:
    strip_rows = ''.join(
        f'<div class="strip-row">'
        f'<span class="strip-perf"></span>'
        f'<span class="strip-code"><span>35MM · {i:02d}A</span><span>ARCHIVE</span></span>'
        f'<span class="strip-perf"></span>'
        f'</div>'
        for i in range(1, 13)
    )
    st.markdown(
        f'<h2 class="disc-heading">Cari rekomendasi film.</h2>'
        f'<p class="disc-copy">Masukkan judul film dari {unique_titles:,} daftar film tersedia '
        f'untuk menemukan film paling mirip berdasarkan judul dan genre.</p>'
        f'<div class="disc-strip-viewport" aria-hidden="true">'
        f'<div id="cine-discovery-strip">{strip_rows}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

with col_right:
    with st.form('cine_search_form'):
        movie_input = st.text_input(
            'Judul film',
            placeholder='Contoh: Toy Story, Paranormal Activity, The Matrix',
        )
        num_recommendations = st.number_input(
            'Jumlah rekomendasi',
            min_value=1,
            max_value=20,
            value=5,
            step=1,
        )
        submitted = st.form_submit_button('Cari Rekomendasi', width='stretch')

    with st.expander(f'Daftar Film Tersedia ({unique_titles:,}) — Lihat semua judul'):
        st.caption('Daftar ini hanya untuk referensi — ketik judul di kotak pencarian di atas.')
        ref_df = (
            df[['title', 'title_norm', 'genre']]
            .drop_duplicates(subset='title')
            .sort_values('title')
            .assign(
                Year=lambda d: d['title_norm'].map(movie_years).fillna('—'),
                Genres=lambda d: d['genre'].apply(lambda g: ', '.join(g)),
            )
            .rename(columns={'title': 'Title'})[['Title', 'Year', 'Genres']]
            .reset_index(drop=True)
        )
        st.dataframe(ref_df, hide_index=True, width='stretch')

# ------------------------------------------------------------------
# SECTION 03 — Recommendation Results (Editorial Movie Catalogue)
# ------------------------------------------------------------------
st.markdown(
    '<div id="cine-results" class="cine-wrap">'
    '<div class="cine-section-bar">'
    '<span class="cine-mono"><span class="cine-red-dot"></span>03 / HASIL REKOMENDASI</span>'
    '<span class="cine-mono-muted">COSINE SIMILARITY INDEX</span>'
    '</div>'
    '<div class="cat-header-row"><h2 class="cat-heading">Rekomendasi Film.</h2></div>'
    '</div>',
    unsafe_allow_html=True,
)

query_clean = movie_input.strip()
_, results_col, _ = st.columns([0.04, 2.28, 0.04])

with results_col:
    if not query_clean:
        st.markdown(
            '<div class="cat-empty">Masukkan judul film di atas lalu klik Cari Rekomendasi untuk melihat hasilnya.</div>',
            unsafe_allow_html=True,
        )
    else:
        results, suggestions = recommend_movies(
            query_clean, int(num_recommendations), df, X, nn, norm_to_index
        )
        query_norm = to_norm(query_clean)

        if results:
            matched_row = df.iloc[norm_to_index[query_norm]]
            matched_title = matched_row['title']
            matched_year = movie_years.get(query_norm, '')
            matched_genres = ' / '.join(str(g) for g in matched_row['genre'])
            year_suffix = f' ({matched_year})' if matched_year else ''

            st.markdown(
                f'<div class="query-strip">'
                f'<div>'
                f'<div class="query-title">{html.escape(matched_title)}{html.escape(year_suffix)}</div>'
                f'<div class="query-meta">{html.escape(matched_genres)}</div>'
                f'</div>'
                f'<div class="query-badge">{len(results):02d} Rekomendasi</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            title_to_genres = (
                df.drop_duplicates(subset='title_norm')
                .set_index('title_norm')['genre']
                .to_dict()
            )

            rows = []
            for rank, (name, score) in enumerate(results, start=1):
                norm_name = to_norm(name)
                year = movie_years.get(norm_name, '')
                year_html = f'<span class="cat-year">{html.escape(year)}</span>' if year else ''
                genres_text = ' / '.join(str(g) for g in title_to_genres.get(norm_name, []))
                pct = max(0.0, min(100.0, score * 100.0))
                delay = min(rank * 0.04, 0.4)
                rows.append(
                    f'<article class="cat-row" style="animation-delay: {delay:.2f}s;">'
                    f'<div class="cat-rank">{rank:02d}</div>'
                    f'<div>'
                    f'<div class="cat-title-line"><h3 class="cat-title">{html.escape(name)}</h3>{year_html}</div>'
                    f'<div class="cat-genres">{html.escape(genres_text)}</div>'
                    f'</div>'
                    f'<div class="cat-sim-col">'
                    f'<div class="cat-sim-row"><span>SIMILARITY</span><span class="cat-sim-val">{score:.3f}</span></div>'
                    f'<div class="cat-bar-track"><div class="cat-bar-fill" style="width: {pct:.1f}%;"></div></div>'
                    f'</div>'
                    f'</article>'
                )
            st.markdown(f'<div class="cat-list">{"".join(rows)}</div>', unsafe_allow_html=True)

        elif suggestions:
            st.warning('Film tidak ditemukan. Mungkin maksud Anda: ' + ', '.join(suggestions))
        elif query_norm not in norm_to_index:
            st.warning('Film tidak ditemukan dalam dataset.')
        else:
            st.info('Tidak ada rekomendasi yang ditemukan.')

# ------------------------------------------------------------------
# Minimal Editorial Footer
# ------------------------------------------------------------------
st.markdown(
    '<div class="cine-wrap">'
    '<footer class="cine-footer">'
    '<div class="footer-brand">Content-Based Movie Recommendation — Ahmad Hamdan Hamidiy (202310370311194)</div>'
    '<div class="footer-meta">Machine Learning · Modul 6<br/>Universitas Muhammadiyah Malang</div>'
    '</footer></div>',
    unsafe_allow_html=True,
)
