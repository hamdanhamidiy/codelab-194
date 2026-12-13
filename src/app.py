import html
from pathlib import Path
import re

import pandas as pd
import streamlit as st

from recommender import DATA_DIR, load_data_and_model, recommend_movies, remove_year_from_title, to_norm

ROOT_DIR = Path(__file__).resolve().parents[1]
FAVICON_PATH = ROOT_DIR / 'assets' / 'icons' / 'favicon.svg'
STYLES_PATH = Path(__file__).resolve().parent / 'styles.css'

st.set_page_config(
    page_title='ciné. — Content-Based Movie Recommendation',
    page_icon=str(FAVICON_PATH) if FAVICON_PATH.exists() else None,
    layout='wide',
    initial_sidebar_state='collapsed',
)


@st.cache_data(show_spinner=False)
def load_css() -> str:
    return STYLES_PATH.read_text(encoding='utf-8')


@st.cache_resource(show_spinner='Memuat dataset dan model...')
def load_resources():
    return load_data_and_model()


@st.cache_data(show_spinner=False)
def load_unambiguous_metadata() -> tuple[dict[str, str], dict[str, str]]:
    """Map normalized title to year and genres only when unambiguous across movies.csv."""
    movies = pd.read_csv(DATA_DIR / 'movies.csv', usecols=['title', 'genres'])
    years_by_norm: dict[str, set[str]] = {}
    genres_by_norm: dict[str, set[str]] = {}

    for raw_title, raw_genres in zip(movies['title'].astype(str), movies['genres'].astype(str)):
        norm = to_norm(remove_year_from_title(raw_title))
        match = re.search(r'\((\d{4})\)\s*$', raw_title)
        years_by_norm.setdefault(norm, set()).add(match.group(1) if match else '')

        genre_text = ' · '.join(g for g in raw_genres.split('|') if g and g != '(no genres listed)')
        genres_by_norm.setdefault(norm, set()).add(genre_text)

    exact_years = {
        norm: next(iter(vals))
        for norm, vals in years_by_norm.items()
        if len(vals) == 1 and next(iter(vals))
    }
    exact_genres = {
        norm: next(iter(vals))
        for norm, vals in genres_by_norm.items()
        if len(vals) == 1 and next(iter(vals))
    }
    return exact_years, exact_genres


st.markdown(f'<style>{load_css()}</style>', unsafe_allow_html=True)

try:
    df, X, nn, norm_to_index = load_resources()
except Exception as error:
    st.error(f'Gagal memuat dataset atau model: {error}')
    st.stop()

unique_titles = df['title'].nunique()
exact_years, exact_genres = load_unambiguous_metadata()

# A. Minimal Header
st.markdown(
    '<header class="app-header">'
    '<div class="wordmark">ciné.</div>'
    '<div class="header-meta">Machine Learning / 06</div>'
    '</header>',
    unsafe_allow_html=True,
)

# B. Main Search Interface
st.markdown(
    '<section class="search-intro">'
    '<h1 class="main-heading">Rekomendasi Film.</h1>'
    '<p class="main-desc">Temukan film serupa berdasarkan judul dan genre.</p>'
    '</section>',
    unsafe_allow_html=True,
)

with st.form('recommendation_form', border=False):
    col_title, col_count, col_submit = st.columns([3.2, 1.0, 1.15], gap='medium')
    with col_title:
        movie_input = st.text_input(
            'Judul film',
            placeholder='Contoh: Toy Story, Paranormal Activity',
        )
    with col_count:
        num_recommendations = st.number_input(
            'Jumlah rekomendasi',
            min_value=1,
            max_value=20,
            value=5,
            step=1,
        )
    with col_submit:
        st.markdown('<div class="submit-align"></div>', unsafe_allow_html=True)
        submitted = st.form_submit_button('Cari Rekomendasi', width='stretch')

if submitted:
    query_clean = movie_input.strip()
    if not query_clean:
        st.session_state['search_state'] = {
            'status': 'empty',
            'query': '',
            'results': [],
            'suggestions': [],
        }
    else:
        results, suggestions = recommend_movies(
            query_clean, int(num_recommendations), df, X, nn, norm_to_index
        )
        query_norm = to_norm(query_clean)
        if results:
            matched_title = df.iloc[norm_to_index[query_norm]]['title']
            st.session_state['search_state'] = {
                'status': 'ok',
                'query': matched_title,
                'results': results,
                'suggestions': [],
            }
        elif suggestions:
            st.session_state['search_state'] = {
                'status': 'typo',
                'query': query_clean,
                'results': [],
                'suggestions': suggestions,
            }
        elif query_norm not in norm_to_index:
            st.session_state['search_state'] = {
                'status': 'not_found',
                'query': query_clean,
                'results': [],
                'suggestions': [],
            }
        else:
            st.session_state['search_state'] = {
                'status': 'no_recs',
                'query': query_clean,
                'results': [],
                'suggestions': [],
            }

formatted_count = f'{unique_titles:,}'.replace(',', '.')
st.markdown(f'<div class="archive-note">{formatted_count} judul film tersedia</div>', unsafe_allow_html=True)

with st.expander('Daftar Film Tersedia'):
    ref_df = (
        df[['title', 'genre']]
        .drop_duplicates(subset='title')
        .sort_values('title')
        .assign(Genre=lambda d: d['genre'].apply(lambda g: ', '.join(g)))
        .rename(columns={'title': 'Judul'})[['Judul', 'Genre']]
        .reset_index(drop=True)
    )
    st.dataframe(ref_df, hide_index=True, width='stretch')

# C. Recommendation Results
search_state = st.session_state.get('search_state')

if search_state:
    status = search_state['status']
    if status == 'ok':
        matched_title = search_state['query']
        results = search_state['results']
        rows_html = []
        for rank, (title, score) in enumerate(results, start=1):
            norm_title = to_norm(title)
            meta_parts = []
            if norm_title in exact_genres:
                meta_parts.append(exact_genres[norm_title])
            if norm_title in exact_years:
                meta_parts.append(exact_years[norm_title])
            meta_html = (
                f'<div class="rec-meta">{html.escape(" · ".join(meta_parts))}</div>'
                if meta_parts
                else ''
            )
            rows_html.append(
                f'<div class="rec-row">'
                f'<div class="rec-rank">{rank:02d}</div>'
                f'<div><div class="rec-title">{html.escape(title)}</div>{meta_html}</div>'
                f'<div class="rec-score">{score:.3f}</div>'
                f'</div>'
            )

        st.markdown(
            f'<section class="results-section">'
            f'<div class="results-header">'
            f'<h2 class="results-heading">Hasil untuk {html.escape(matched_title)}</h2>'
            f'<span class="results-col-label">Similarity</span>'
            f'</div>'
            f'{"".join(rows_html)}'
            f'</section>',
            unsafe_allow_html=True,
        )
    elif status == 'typo':
        suggestions_text = html.escape(', '.join(search_state['suggestions']))
        st.markdown(
            f'<div class="notice-box">'
            f'<strong>Film tidak ditemukan.</strong> Mungkin maksud Anda: {suggestions_text}.'
            f'</div>',
            unsafe_allow_html=True,
        )
    elif status == 'not_found':
        st.markdown(
            '<div class="notice-box"><strong>Film tidak ditemukan dalam dataset.</strong> '
            'Periksa ejaan atau lihat Daftar Film Tersedia di atas.</div>',
            unsafe_allow_html=True,
        )
    elif status == 'empty':
        st.markdown(
            '<div class="notice-box">Masukkan judul film terlebih dahulu sebelum mencari rekomendasi.</div>',
            unsafe_allow_html=True,
        )
    elif status == 'no_recs':
        st.markdown(
            '<div class="notice-box">Tidak ada rekomendasi yang ditemukan untuk film ini.</div>',
            unsafe_allow_html=True,
        )

# D. Minimal Footer
st.markdown(
    '<footer class="app-footer">'
    '<div>Ahmad Hamdan Hamidiy — 202310370311194</div>'
    '<div>Machine Learning · Modul 6 · Universitas Muhammadiyah Malang</div>'
    '</footer>',
    unsafe_allow_html=True,
)
