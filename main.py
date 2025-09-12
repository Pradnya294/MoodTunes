# ---------------------------------------------
# 🎶 Mood-Based Song Recommendation System
# With Auto Time Detection, Mood Detection from Text,
# Song Filtering, Album Cover, Emojis, Favorites & More
# ---------------------------------------------

import os
import re
import datetime
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from config import APP_CONFIG, DATA_PATH, FAVORITES_PATH, REQUIRED_COLUMNS, MOODS, MODEL_OPTIONS, UI_CONFIG, MOOD_EMOJIS, CUSTOM_CSS
from logger import logger

# Try to import sentence_transformers for advanced ML model
USE_SENTENCE_TRANSFORMERS = True
try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    USE_SENTENCE_TRANSFORMERS = False
    logger.warning("sentence-transformers not installed. Advanced ML model will fallback to TF-IDF.")

# Try to import transformers for sentiment analysis
USE_TRANSFORMERS = True
try:
    from transformers import pipeline
    import torch
except ImportError:
    USE_TRANSFORMERS = False

# Try to import textblob for sentiment analysis
USE_TEXTBLOB = True
try:
    from textblob import TextBlob
except Exception:
    USE_TEXTBLOB = False

# Initialize sentiment classifier globally
sentiment_classifier = None
if USE_TRANSFORMERS:
    try:
        sentiment_classifier = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment-latest", return_all_scores=True)
    except Exception as e:
        logger.warning(f"Failed to initialize sentiment classifier: {e}")
        USE_TRANSFORMERS = False

# Mood examples for embedding-based detection
mood_examples = {
    "Happy": ["I'm so happy today", "Feeling joyful and excited", "Great day ahead", "Smiling all day"],
    "Sad": ["Feeling down and sad", "I'm depressed", "Tears in my eyes", "Lonely and upset"],
    "Relaxed": ["Chilling and relaxed", "Peaceful moment", "Calm and serene", "Taking it easy"],
    "Energetic": ["Full of energy", "Ready to workout", "Pumped up", "High energy"],
    "Romantic": ["In love", "Romantic feelings", "Sweetheart", "Love is in the air"],
    "Heartbroken": ["Heartbroken", "Breakup pain", "Missing someone", "Devastated"],
    "Motivational": ["Motivated to achieve", "Goal oriented", "Success driven", "Inspired"],
    "Devotional": ["Spiritual", "Praying", "Devotion to God", "Faithful"]
}

# ─────────────────────────────────────────────────────────────
# Streamlit page config + Custom CSS
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=APP_CONFIG["name"],
    layout=UI_CONFIG["layout"],
    initial_sidebar_state=UI_CONFIG["sidebar_state"]
)

# Apply custom CSS
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# Add snowflakes effect instead of balloons popup
st.markdown("""
<div class="snowflakes" aria-hidden="true">
  <div class="snowflake">❄</div>
  <div class="snowflake">❄</div>
  <div class="snowflake">❄</div>
  <div class="snowflake">❄</div>
  <div class="snowflake">❄</div>
  <div class="snowflake">❄</div>
  <div class="snowflake">❄</div>
  <div class="snowflake">❄</div>
  <div class="snowflake">❄</div>
  <div class="snowflake">❄</div>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# Utility functions
# ─────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_dataset(path=DATA_PATH):
    if not os.path.exists(path):
        st.error(f"❌ Dataset file '{os.path.basename(path)}' not found in the app folder.")
        st.info("💡 Please ensure the CSV file is in the same directory as the app.")
        st.stop()
    try:
        df = pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        try:
            df = pd.read_csv(path, encoding="utf-8")
        except Exception as e:
            st.error(f"❌ Error reading dataset: {e}")
            st.stop()

    df.rename(columns=lambda c: str(c).strip(), inplace=True)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        st.error(f"❌ Missing columns in dataset: {missing}")
        st.markdown("**Expected columns:** " + ", ".join(REQUIRED_COLUMNS))
        st.stop()

    for c in REQUIRED_COLUMNS:
        df[c] = df[c].astype(str).str.strip().str.strip("`").str.strip()

    return df

def get_time_slot():
    hour = datetime.datetime.now().hour
    if 5 <= hour < 12:
        return "Morning"
    elif 12 <= hour < 16:
        return "Afternoon"
    elif 16 <= hour < 20:
        return "Evening"
    else:
        return "Night"

def normalize(s: str) -> str:
    return str(s).strip().lower()

def safe_extract_youtube_id(url: str) -> str | None:
    u = (url or "").strip().strip("<>").strip()
    if "watch?v=" in u:
        return u.split("watch?v=")[-1].split("&")[0].strip()
    m = re.search(r"youtu\.be/([A-Za-z0-9_\-]+)", u)
    if m: return m.group(1)
    m = re.search(r"/embed/([A-Za-z0-9_\-]+)", u)
    if m: return m.group(1)
    m = re.search(r"/shorts/([A-Za-z0-9_\-]+)", u)
    if m: return m.group(1)
    return None

def add_favorite(song_row: pd.Series):
    try:
        with open(FAVORITES_PATH, "a", encoding="utf-8") as f:
            f.write(f"{song_row['Song Name']} — {song_row['Singer']} — {song_row['YouTube Link']}\n")
        logger.info(f"Added to favorites: {song_row['Song Name']} by {song_row['Singer']}")
        st.success("⭐ Added to favorites!")
    except Exception as e:
        logger.error(f"Failed to add favorite: {e}")
        st.error("❌ Failed to add to favorites.")

def load_favorites() -> list[str]:
    if os.path.exists(FAVORITES_PATH):
        try:
            with open(FAVORITES_PATH, "r", encoding="utf-8") as f:
                return [line.strip() for line in f if line.strip()]
        except Exception as e:
            logger.error(f"Error loading favorites: {e}")
            return []
    return []

def search_songs(df: pd.DataFrame, query: str) -> pd.DataFrame:
    if not query:
        return pd.DataFrame()
    query = query.lower().strip()
    mask = (
        df["Song Name"].str.lower().str.contains(query, na=False) |
        df["Singer"].str.lower().str.contains(query, na=False) |
        df["Mood"].str.lower().str.contains(query, na=False) |
        df["Language"].str.lower().str.contains(query, na=False) |
        df["Time Slot"].str.lower().str.contains(query, na=False)
    )
    return df[mask]

def recommend(df: pd.DataFrame, mood: str, lang: str, slot: str) -> pd.DataFrame:
    filt = df[
        (df["Mood"].map(normalize) == normalize(mood)) &
        (df["Language"].map(normalize) == normalize(lang)) &
        (df["Time Slot"].map(normalize) == normalize(slot))
    ]
    if not filt.empty:
        return filt.sample(frac=1.0, random_state=None)

    filt = df[
        (df["Mood"].map(normalize) == normalize(mood)) &
        (df["Time Slot"].map(normalize) == normalize(slot))
    ]
    if not filt.empty:
        return filt.sample(frac=1.0)

    filt = df[
        (df["Time Slot"].map(normalize) == normalize(slot))
    ]
    if not filt.empty:
        return filt.sample(frac=1.0)

    return df.sample(frac=1.0)

@st.cache_data(show_spinner=False)
def get_ml_recommendations(df: pd.DataFrame, mood: str, lang: str, slot: str, top_n: int = UI_CONFIG["default_top_n"]) -> pd.DataFrame:
    try:
        lang_filtered_df = df[df["Language"].map(normalize) == normalize(lang)]
        if lang_filtered_df.empty:
            return pd.DataFrame()

        lang_filtered_df = lang_filtered_df.copy()
        lang_filtered_df['combined_features'] = (lang_filtered_df['Song Name'] + ' ' +
                                                lang_filtered_df['Singer'] + ' ' +
                                                lang_filtered_df['Mood'] + ' ' +
                                                lang_filtered_df['Time Slot'])

        tfidf = TfidfVectorizer(stop_words='english')
        tfidf_matrix = tfidf.fit_transform(lang_filtered_df['combined_features'])

        user_profile = f"{mood} {slot}"
        user_vector = tfidf.transform([user_profile])

        cosine_sim = cosine_similarity(user_vector, tfidf_matrix).flatten()

        similar_indices = cosine_sim.argsort()[-top_n:][::-1]

        exact_matches = lang_filtered_df[
            (lang_filtered_df["Mood"].map(normalize) == normalize(mood)) &
            (lang_filtered_df["Time Slot"].map(normalize) == normalize(slot))
        ]

        if not exact_matches.empty:
            ml_recs = lang_filtered_df.iloc[similar_indices]
            combined = pd.concat([exact_matches, ml_recs]).drop_duplicates()
            return combined.sample(frac=1.0).head(top_n)

        return lang_filtered_df.iloc[similar_indices]

    except Exception as e:
        logger.error(f"ML recommendation error: {e}")
        return df[
            (df["Mood"].map(normalize) == normalize(mood)) &
            (df["Language"].map(normalize) == normalize(lang)) &
            (df["Time Slot"].map(normalize) == normalize(slot))
        ].sample(frac=1.0)

@st.cache_data(show_spinner=False)
def get_advanced_ml_recommendations(df: pd.DataFrame, mood: str, lang: str, slot: str, top_n: int = UI_CONFIG["default_top_n"]) -> pd.DataFrame:
    if not USE_SENTENCE_TRANSFORMERS:
        logger.warning("Sentence transformers not available, falling back to TF-IDF model.")
        return get_ml_recommendations(df, mood, lang, slot, top_n)

    try:
        lang_filtered_df = df[df["Language"].map(normalize) == normalize(lang)]
        if lang_filtered_df.empty:
            return pd.DataFrame()

        lang_filtered_df = lang_filtered_df.copy()
        lang_filtered_df['combined_features'] = (lang_filtered_df['Song Name'] + ' ' +
                                                lang_filtered_df['Singer'] + ' ' +
                                                lang_filtered_df['Mood'] + ' ' +
                                                lang_filtered_df['Time Slot'])

        # Load pre-trained sentence transformer model
        model = SentenceTransformer('all-MiniLM-L6-v2')

        # Generate embeddings for songs
        song_embeddings = model.encode(lang_filtered_df['combined_features'].tolist(), convert_to_tensor=True)

        # Generate embedding for user profile
        user_profile = f"{mood} {slot}"
        user_embedding = model.encode([user_profile], convert_to_tensor=True)

        # Calculate cosine similarities
        cosine_sim = cosine_similarity(user_embedding.cpu().numpy(), song_embeddings.cpu().numpy()).flatten()

        similar_indices = cosine_sim.argsort()[-top_n:][::-1]

        exact_matches = lang_filtered_df[
            (lang_filtered_df["Mood"].map(normalize) == normalize(mood)) &
            (lang_filtered_df["Time Slot"].map(normalize) == normalize(slot))
        ]

        if not exact_matches.empty:
            ml_recs = lang_filtered_df.iloc[similar_indices]
            combined = pd.concat([exact_matches, ml_recs]).drop_duplicates()
            return combined.sample(frac=1.0).head(top_n)

        return lang_filtered_df.iloc[similar_indices]

    except Exception as e:
        logger.error(f"Advanced ML recommendation error: {e}")
        # Fallback to TF-IDF model
        return get_ml_recommendations(df, mood, lang, slot, top_n)

# ─────────────────────────────────────────────────────────────
# Mood detection
# ─────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def detect_mood_from_embeddings(text: str) -> str:
    """Detect mood using sentence embeddings for better semantic understanding."""
    if not USE_SENTENCE_TRANSFORMERS:
        return None

    try:
        model = SentenceTransformer('all-MiniLM-L6-v2')
        user_embedding = model.encode([text], convert_to_tensor=True)

        mood_embeddings = {}
        for mood, examples in mood_examples.items():
            mood_embeddings[mood] = model.encode(examples, convert_to_tensor=True).mean(dim=0)

        similarities = {}
        for mood, emb in mood_embeddings.items():
            sim = cosine_similarity(user_embedding.cpu().numpy(), emb.cpu().numpy().reshape(1, -1)).flatten()[0]
            similarities[mood] = sim

        best_mood = max(similarities, key=similarities.get)
        return best_mood
    except Exception as e:
        logger.warning(f"Embedding-based mood detection failed: {e}")
        return None

def detect_mood_from_text(text: str) -> str:
    if not text:
        return "Happy"

    # Try embedding-based detection first if available
    embedding_mood = detect_mood_from_embeddings(text)
    if embedding_mood:
        return embedding_mood

    # Fallback to transformers
    if USE_TRANSFORMERS and sentiment_classifier:
        try:
            results = sentiment_classifier(text)
            scores = {item['label']: item['score'] for item in results[0]}
            label_map = {
                "LABEL_0": "Sad",
                "LABEL_1": "Relaxed",
                "LABEL_2": "Happy"
            }
            best_label = max(scores, key=scores.get)
            mood = label_map.get(best_label, "Happy")
            t = text.lower()
            if any(k in t for k in ["love", "romantic", "pyaar"]):
                mood = "Romantic"
            elif any(k in t for k in ["heartbreak", "breakup", "cry"]):
                mood = "Heartbroken"
            elif any(k in t for k in ["motivational", "goal", "achieve"]):
                mood = "Motivational"
            elif any(k in t for k in ["devotional", "god", "prayer"]):
                mood = "Devotional"
            elif any(k in t for k in ["energetic", "gym", "party"]):
                mood = "Energetic"
            return mood
        except Exception as e:
            logger.warning(f"Transformer mood detection failed: {e}")

    # Fallback to TextBlob
    if USE_TEXTBLOB:
        try:
            pol = TextBlob(text).sentiment.polarity
            if pol > 0.55:   return "Happy"
            if 0.15 < pol <= 0.55: return "Motivational"
            if -0.15 <= pol <= 0.15: return "Relaxed"
            if pol < -0.55:  return "Heartbroken"
            return "Sad"
        except Exception as e:
            logger.warning(f"TextBlob mood detection failed: {e}")

    # Final fallback to keyword rules
    t = text.lower()
    rules = [
        ("Devotional",  ["bhajan","aarti","mandir","temple","bhakti","mantra","om","ram","hanuman","shiv","krishna","god","God", "Bhagwan", "Lord", "Prabhu", "Almighty", "Sarvshaktimaan", "Spiritual", "Adhyatmik", "Divine", "Pavitra", "Worship", "Pooja", "Prayer", "Prarthana", "Blessings", "Aashirwad", "Faith", "Shraddha", "Sacred", "Pavitra", "Soul", "Atma", "Devotion", "Bhakti", "Ritual", "Vidhi", "Meditation", "Dhyan", "Gratitude", "Kritagyata", "Eternal", "Anant", "Holiness", "Pavitrata"]),
        ("Motivational",["focus","goal","win","study","exam","God", "Bhagwan", "Lord", "Prabhu", "Almighty", "Sarvshaktimaan", "Spiritual", "Adhyatmik", "Divine", "Pavitra", "Worship", "Pooja", "Prayer", "Prarthana", "Blessings", "Aashirwad", "Faith", "Shraddha", "Sacred", "Pavitra", "Soul", "Atma", "Devotion", "Bhakti", "Ritual", "Vidhi", "Meditation", "Dhyan", "Gratitude", "Kritagyata", "Eternal", "Anant", "Holiness", "Pavitrata","achieve","hustle","grind","practice","jeet","mehnat","success","struggle"]),
        ("Energetic",   ["gym","workout","dance","pumped","energy","party","power","run","hype","beast"]),
        ("Happy",       ["happy","khush","smile","awesome","great","mast","fun","excited"]),
        ("Romantic",    ["love","pyaar","ishq","romance","date","kiss","crush","dil","duniya","jaan","sweetheart","beloved"]),
        ("Heartbroken", ["breakup","Missing you","heartbreak","judaai","betrayal","toota","alone","devastated","cry","crying","dil","tutaa","Aashiq"]),
        ("Relaxed",     ["calm","chill","shaant","lofi","cozy","slow","peace","aaram"]),
        ("Sad",         ["sad","lonely","cry","tears","udaas","dard","low","upset"]),
    ]
    for mood, kws in rules:
        if any(k in t for k in kws):
            return mood
    return "Relaxed"

# ─────────────────────────────────────────────────────────────
# Load data
# ─────────────────────────────────────────────────────────────
df = load_dataset()

# Populate available languages dynamically
available_langs = sorted(df["Language"].dropna().astype(str).str.strip().unique().tolist())
if "Marathi" not in available_langs:
    available_langs.append("Marathi")
    available_langs.sort()

# Reorder to put common languages first
preferred_order = ["Hindi", "English", "Marathi"]
for lang in preferred_order:
    if lang in available_langs:
        available_langs.remove(lang)
        available_langs.insert(0, lang)

# Remove duplicates while preserving order
available_langs = list(dict.fromkeys(available_langs))

# ─────────────────────────────────────────────────────────────
# Sidebar Navigation
# ─────────────────────────────────────────────────────────────
st.sidebar.markdown(f'<h2 style="color: #6A0DAD; text-align: center;">🎧 {APP_CONFIG["name"]}</h2>', unsafe_allow_html=True)
st.sidebar.markdown("---")

pages = ["🏠 Home", "🎵 Recommendations", "⭐ Favorites", "⚙️ Settings"]
selected_page = st.sidebar.radio("Navigate", pages, index=0)

st.sidebar.markdown("---")
st.sidebar.markdown('<h4 style="color: #6A0DAD;">🔍 Search Songs</h4>', unsafe_allow_html=True)

search_query = st.sidebar.text_input(
    "Search by song name, singer, mood, or language:",
    placeholder="e.g., happy, romantic, Bollywood...",
    help="Search across all songs in the database"
)

if search_query:
    search_results = search_songs(df, search_query)
    if not search_results.empty:
        st.sidebar.success(f"Found {len(search_results)} songs matching '{search_query}'")
        st.sidebar.markdown("---")

        for idx, song in search_results.head(UI_CONFIG["max_search_results"]).iterrows():
            with st.sidebar.expander(f"🎵 {song['Song Name']} - {song['Singer']}"):
                st.markdown(f"**Mood:** {song['Mood']} | **Language:** {song['Language']} | **Time:** {song['Time Slot']}")
                if st.button("▶ Play", key=f"play_{idx}"):
                    st.session_state.search_selected_song = song
                    st.rerun()

        if len(search_results) > UI_CONFIG["max_search_results"]:
            st.sidebar.info(f"And {len(search_results) - UI_CONFIG['max_search_results']} more results...")

        if st.sidebar.button("🎵 Add All to Recommendations", use_container_width=True):
            st.session_state.recommended_songs = search_results.reset_index(drop=True)
            st.session_state.current_song_index = 0
            st.sidebar.success("Added search results to recommendations!")
            st.rerun()
    else:
        st.sidebar.warning(f"No songs found for '{search_query}'")

st.sidebar.markdown("---")

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False

dark_mode = st.sidebar.checkbox("🌙 Dark Mode", value=st.session_state.dark_mode)
if dark_mode != st.session_state.dark_mode:
    st.session_state.dark_mode = dark_mode
    st.rerun()

# ─────────────────────────────────────────────────────────────
# Page Content
# ─────────────────────────────────────────────────────────────
def display_song_card(song: pd.Series):
    st.markdown('<div class="song-card">', unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 3, 1])
    with col1:
        if st.button("⏮", key="prev_btn", disabled=(st.session_state.current_song_index == 0)):
            if st.session_state.current_song_index > 0:
                st.session_state.current_song_index -= 1
                st.rerun()

    with col2:
        st.markdown(f"<h3 style='text-align: center; color: #6A0DAD;'>{song['Song Name']}</h3>", unsafe_allow_html=True)
        st.markdown(f"<p style='text-align: center;'><strong>By:</strong> {song['Singer']}</p>", unsafe_allow_html=True)

    with col3:
        if st.button("⏭", key="next_btn", disabled=(st.session_state.current_song_index == len(st.session_state.recommended_songs) - 1)):
            if st.session_state.current_song_index < len(st.session_state.recommended_songs) - 1:
                st.session_state.current_song_index += 1
                st.rerun()

    col4, col5, col6 = st.columns(3)
    with col4:
        st.markdown(f'<div class="mood-indicator mood-{song["Mood"]}">{song["Mood"]}</div>', unsafe_allow_html=True)
    with col5:
        st.markdown(f'<div class="language-pill">{song["Language"]}</div>', unsafe_allow_html=True)
    with col6:
        st.markdown(f'<div style="padding: 0.3rem 0.8rem; border-radius: 50px; background: #E0E0E0; display: inline-block; font-weight: 600;">{song["Time Slot"]}</div>', unsafe_allow_html=True)

    # YouTube link + thumbnail
    yt = song["YouTube Link"]
    vid = safe_extract_youtube_id(yt)
    if vid:
        st.image(f"https://img.youtube.com/vi/{vid}/0.jpg", caption="Album Art", use_container_width=True)

    # Play button
    st.markdown(f'<div style="text-align: center; margin: 1rem 0;"><a href="{yt}" target="_blank" style="background: linear-gradient(135deg, #FF0000 0%, #CC0000 100%); color: white; padding: 0.8rem 2rem; border-radius: 50px; text-decoration: none; font-weight: 600; display: inline-block;">▶ Play on YouTube</a></div>', unsafe_allow_html=True)

    # Mood emoji
    st.markdown(f'<p style="text-align: center; font-size: 1.5rem;">{MOOD_EMOJIS.get(song["Mood"], "🎶")}</p>', unsafe_allow_html=True)

    # Song counter
    st.markdown(f'<p style="text-align: center; color: #888;">Song {st.session_state.current_song_index + 1} of {len(st.session_state.recommended_songs)}</p>', unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

    # Add to favorites
    if st.button("⭐ Add to Favorites", use_container_width=True):
        add_favorite(song)
        st.success("Added to your favorites! ✨")

if selected_page == "🏠 Home":
    st.markdown(f'<h1 class="main-header">🎧 {APP_CONFIG["name"]}</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Your personal <strong>AI DJ</strong> that plays songs by your <strong>Mood + Time of Day</strong> 🌞🌙</p>', unsafe_allow_html=True)

    time_slot = get_time_slot()
    st.markdown(f'<div class="card"><div class="time-slot">🕒 {time_slot} Vibes</div><p>Based on your current time, we recommend songs perfect for this time of day!</p></div>', unsafe_allow_html=True)

    st.markdown('<div class="card"><h3>🤖 Choose Recommendation Model</h3></div>', unsafe_allow_html=True)

    selected_model = st.selectbox("Select recommendation algorithm:", list(MODEL_OPTIONS.keys()), help="Choose the AI model for song recommendations")

    model_info = MODEL_OPTIONS[selected_model]
    st.markdown(f"""
    <div style="background: linear-gradient(135deg, #f0f8ff 0%, #e6f3ff 100%);
                border-radius: 10px; padding: 1rem; margin: 0.5rem 0; border-left: 4px solid #4A90E2; color: black;">
        <strong>📊 Model Details:</strong><br>
        <strong>Description:</strong> {model_info['description']}<br>
        <strong>Accuracy:</strong> {model_info['accuracy']}<br>
        <strong>Features:</strong> {model_info['features']}
    </div>
    """, unsafe_allow_html=True)

    input_mode = st.radio("Choose input method:", ["Type a Sentence (AI Detects Mood)", "Select Manually"], horizontal=True)

    if input_mode == "Type a Sentence (AI Detects Mood)":
        sentence = st.text_input("👀 Tell me how you feel (English/Hinglish):", placeholder="e.g., I'm feeling happy and energetic today!")
        mood = detect_mood_from_text(sentence) if sentence else "Happy"
        st.markdown(f'<div class="mood-indicator mood-{mood}">Detected Mood: {mood}</div>', unsafe_allow_html=True)
    else:
        mood = st.selectbox("Select your mood:", MOODS)

    st.markdown('<div class="card"><h3>🌐 Select Language Preference</h3></div>', unsafe_allow_html=True)

    cols = st.columns(len(available_langs))
    for i, lang in enumerate(available_langs):
        with cols[i]:
            if st.button(lang, key=f"lang_{lang}"):
                st.session_state.selected_language = lang

    if "selected_language" not in st.session_state:
        st.session_state.selected_language = available_langs[0]

    st.markdown(f'<div class="language-pill">Selected: {st.session_state.selected_language}</div>', unsafe_allow_html=True)

    if "current_song_index" not in st.session_state:
        st.session_state.current_song_index = 0
    if "recommended_songs" not in st.session_state:
        st.session_state.recommended_songs = pd.DataFrame()

    st.markdown("---")
    if st.button("🎶 Find My Perfect Songs", use_container_width=True):
        with st.spinner("Searching for songs that match your vibe....."):
            if selected_model == "ML-Based (TF-IDF + Cosine Similarity)":
                recs = get_ml_recommendations(df, mood, st.session_state.selected_language, time_slot)
            elif selected_model == "Advanced ML (Sentence Embeddings)":
                recs = get_advanced_ml_recommendations(df, mood, st.session_state.selected_language, time_slot)
            else:
                recs = recommend(df, mood, st.session_state.selected_language, time_slot)

        if recs.empty:
            st.warning("No songs found matching your criteria. Try different mood or language!")
        else:
            st.success(f"Found {len(recs)} songs that match your mood using {selected_model}!")
            st.markdown('<div class="star-glow">⭐</div>', unsafe_allow_html=True)
            st.session_state.recommended_songs = recs.reset_index(drop=True)
            st.session_state.current_song_index = 0
            st.info(f"🎯 **Model Performance:** {model_info['accuracy']} accuracy with {model_info['features']}")

    if not st.session_state.recommended_songs.empty:
        current_song = st.session_state.recommended_songs.iloc[st.session_state.current_song_index]
        st.session_state.last_song = current_song
        display_song_card(current_song)

elif selected_page == "🎵 Recommendations":
    st.markdown(f'<h1 class="main-header">🎵 Your Recommendations</h1>', unsafe_allow_html=True)

    if not st.session_state.recommended_songs.empty:
        current_song = st.session_state.recommended_songs.iloc[st.session_state.current_song_index]
        st.session_state.last_song = current_song
        display_song_card(current_song)
    else:
        st.info("No recommendations yet. Go to Home page to get song recommendations!")

elif selected_page == "⭐ Favorites":
    st.markdown(f'<h1 class="main-header">⭐ Your Favorite Songs</h1>', unsafe_allow_html=True)

    favs = load_favorites()
    if favs:
        st.markdown(f'<div class="card"><h3>You have {len(favs)} favorite songs</h3></div>', unsafe_allow_html=True)
        for i, f in enumerate(favs):
            # Extract YouTube link from favorite string
            parts = f.split(" — ")
            yt_link = parts[2] if len(parts) > 2 else None
            if yt_link:
                st.markdown(f'<div class="song-card">🎵 <a href="{yt_link}" target="_blank" style="text-decoration:none; color:inherit;">{f}</a></div>', unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="song-card">🎵 {f}</div>', unsafe_allow_html=True)
    else:
        st.info("No favorites added yet. Add songs to your favorites from the Recommendations page!")

elif selected_page == "⚙️ Settings":
    st.markdown(f'<h1 class="main-header">⚙️ Settings</h1>', unsafe_allow_html=True)

    st.markdown('<div class="card"><h3>🎨 Theme Settings</h3></div>', unsafe_allow_html=True)
    st.info("Dark mode toggle is available in the sidebar.")

    st.markdown('<div class="card"><h3>📊 App Information</h3></div>', unsafe_allow_html=True)
    st.markdown(f"""
    - **Version:** {APP_CONFIG["version"]}
    - **Features:** AI-powered mood detection, ML recommendations, favorites system
    - **Dataset:** Custom song database with mood, language, and time-based filtering
    - **Author:** {APP_CONFIG["author"]}
    """)

    st.markdown('<div class="card"><h3>🔧 Data Management</h3></div>', unsafe_allow_html=True)
    if st.button("Clear Favorites", use_container_width=True):
        if os.path.exists(FAVORITES_PATH):
            os.remove(FAVORITES_PATH)
            st.success("Favorites cleared!")
            st.rerun()
        else:
            st.info("No favorites to clear.")

st.markdown("---")
st.markdown(f'<div class="footer"><p>Developed with ❤️ by {APP_CONFIG["author"]}</p></div>', unsafe_allow_html=True)
