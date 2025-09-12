"""
Configuration settings for MoodTunes application.
"""
import os
from typing import Dict, List

# Application Configuration
APP_CONFIG = {
    "name": "MoodTunes",
    "version": "2.1.0",
    "description": "AI-powered mood-based song recommendation system",
    "author": "MoodTunes Team"
}

# File Paths
DATA_PATH = os.path.join(os.path.dirname(__file__), "merge.csv")
FAVORITES_PATH = os.path.join(os.path.dirname(__file__), "favorites.txt")

# Required Dataset Columns
REQUIRED_COLUMNS = ["Time Slot", "Mood", "Song Name", "Singer", "Language", "YouTube Link"]

# Available Moods
MOODS = [
    "Happy", "Energetic", "Sad", "Relaxed",
    "Romantic", "Heartbroken", "Motivational", "Devotional"
]

# Available Languages (will be populated from dataset)
AVAILABLE_LANGUAGES = []

# Time Slots
TIME_SLOTS = ["Morning", "Afternoon", "Evening", "Night"]

# Model Options
MODEL_OPTIONS = {
    "ML-Based (TF-IDF + Cosine Similarity)": {
        "description": "Advanced AI-powered recommendations using machine learning",
        "accuracy": "85-90%",
        "features": "Content-based filtering, semantic similarity"
    },
    "Advanced ML (Sentence Embeddings)": {
        "description": "Cutting-edge AI using sentence embeddings for deeper semantic understanding",
        "accuracy": "90-95%",
        "features": "Semantic embeddings, contextual similarity"
    },
    "Rule-Based Filtering": {
        "description": "Traditional filtering based on exact matches",
        "accuracy": "70-80%",
        "features": "Exact mood/language/time matching"
    }
}

# UI Configuration
UI_CONFIG = {
    "page_title": "🎶 Mood-Based Song Recommender",
    "layout": "centered",
    "sidebar_state": "expanded",
    "max_search_results": 5,
    "default_top_n": 10
}

# Mood Emojis
MOOD_EMOJIS = {
    "Happy": "😄🎉✨",
    "Energetic": "⚡🔥💪",
    "Sad": "😢💔",
    "Relaxed": "😌🌙",
    "Romantic": "💕🌹",
    "Heartbroken": "💔😭",
    "Motivational": "🚀🌟",
    "Devotional": "🙏✨"
}

# CSS Styling
CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');

    * {
        font-family: 'Poppins', sans-serif;
    }

    .main-header {
        text-align: center;
        margin-bottom: 0.5rem;
        color: #ff007f;
        font-size: clamp(2rem, 5vw, 3rem);
        font-weight: 900;
        text-shadow: 0 0 10px #ff007f, 0 0 20px #ff007f, 0 0 30px #ff007f;
    }

    .sub-header {
        font-size: clamp(1rem, 3vw, 1.2rem);
        color: #4A4A4A;
        text-align: center;
        margin-bottom: 2rem;
    }

    .stButton button {
        background: linear-gradient(135deg, #6A0DAD 0%, #8A2BE2 100%);
        color: white;
        border: none;
        border-radius: 50px;
        padding: 0.5rem 2rem;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 6px rgba(106, 13, 173, 0.2);
        width: 100%;
        max-width: 300px;
    }

    .stButton button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(106, 13, 173, 0.3);
        background: linear-gradient(135deg, #8A2BE2 0%, #6A0DAD 100%);
    }

    .card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 20px;
        padding: 1.5rem;
        box-shadow: 0 8px 16px rgba(0,0,0,0.1);
        margin-bottom: 1.5rem;
        border-left: 5px solid #6A0DAD;
    }

    .time-slot {
        background: linear-gradient(135deg, #6A0DAD 0%, #8A2BE2 100%);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 50px;
        display: inline-block;
        font-weight: 600;
        margin-bottom: 1rem;
    }

    .song-card {
        background: purple;
        border-radius: 15px;
        padding: 1.5rem;
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
        margin-bottom: 1.5rem;
        transition: all 0.3s ease;
    }

    .song-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 16px rgba(0,0,0,0.15);
    }

    .mood-indicator {
        display: inline-block;
        padding: 0.3rem 0.8rem;
        border-radius: 50px;
        font-weight: 600;
        margin-right: 0.5rem;
    }

    .mood-Happy { background: linear-gradient(135deg, #FFD700 0%, #FFA500 100%); color: white; }
    .mood-Energetic { background: linear-gradient(135deg, #FF4500 0%, #FF6347 100%); color: white; }
    .mood-Sad { background: linear-gradient(135deg, #1E90FF 0%, #87CEEB 100%); color: white; }
    .mood-Relaxed { background: linear-gradient(135deg, #32CD32 0%, #90EE90 100%); color: white; }
    .mood-Romantic { background: linear-gradient(135deg, #FF1493 0%, #FF69B4 100%); color: white; }
    .mood-Heartbroken { background: linear-gradient(135deg, #4B0082 0%, #9370DB 100%); color: white; }
    .mood-Motivational { background: linear-gradient(135deg, #008080 0%, #20B2AA 100%); color: white; }
    .mood-Devotional { background: linear-gradient(135deg, #8B4513 0%, #CD853F 100%); color: white; }

    .language-pill {
        display: inline-block;
        padding: 0.3rem 0.8rem;
        border-radius: 50px;
        background: linear-gradient(135deg, #6A0DAD 0%, #8A2BE2 100%);
        color: white;
        font-weight: 600;
        margin-right: 0.5rem;
    }

    .footer {
        text-align: center;
        margin-top: 3rem;
        color: #888888;
        font-size: 0.9rem;
    }

    /* Responsive design */
    @media (max-width: 768px) {
        .main-header {
            font-size: 2rem;
        }
        .sub-header {
            font-size: 1rem;
        }
        .card {
            padding: 1rem;
        }
        .song-card {
            padding: 1rem;
        }
        .stButton button {
            padding: 0.4rem 1.5rem;
            font-size: 0.9rem;
        }
    }

    @media (max-width: 480px) {
        .main-header {
            font-size: 1.5rem;
        }
        .card {
            padding: 0.8rem;
        }
        .song-card {
            padding: 0.8rem;
        }
        .stButton button {
            padding: 0.3rem 1rem;
            font-size: 0.8rem;
        }
    }

    /* Dark mode support */
    @media (prefers-color-scheme: dark) {
        body {
            background-color: #1e1e1e;
            color: #ffffff;
        }
        .card {
            background: linear-gradient(135deg, #4a4a4a 0%, #6a6a6a 100%);
        }
        .song-card {
            background: #333;
        }
    }

    /* Glowing Star Animation */
    .star-glow {
        font-size: 3rem;
        color: gold;
        text-align: center;
        animation: glow 2s ease-in-out infinite alternate;
    }

    @keyframes glow {
        from {
            text-shadow: 0 0 5px gold, 0 0 10px gold, 0 0 15px gold;
        }
        to {
            text-shadow: 0 0 10px gold, 0 0 20px gold, 0 0 30px gold;
        }
    }

    /* Snowflakes Animation */
    .snowflakes {
        position: fixed;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        pointer-events: none;
        z-index: 9999;
    }

    .snowflake {
        position: absolute;
        color: #fff;
        font-size: 1rem;
        user-select: none;
        animation: snowfall linear infinite;
    }

    .snowflake:nth-child(1) { left: 10%; animation-duration: 10s; animation-delay: -2s; }
    .snowflake:nth-child(2) { left: 20%; animation-duration: 12s; animation-delay: -4s; }
    .snowflake:nth-child(3) { left: 30%; animation-duration: 8s; animation-delay: -1s; }
    .snowflake:nth-child(4) { left: 40%; animation-duration: 15s; animation-delay: -3s; }
    .snowflake:nth-child(5) { left: 50%; animation-duration: 10s; animation-delay: -5s; }
    .snowflake:nth-child(6) { left: 60%; animation-duration: 12s; animation-delay: -2s; }
    .snowflake:nth-child(7) { left: 70%; animation-duration: 9s; animation-delay: -4s; }
    .snowflake:nth-child(8) { left: 80%; animation-duration: 14s; animation-delay: -1s; }
    .snowflake:nth-child(9) { left: 90%; animation-duration: 11s; animation-delay: -3s; }
    .snowflake:nth-child(10) { left: 5%; animation-duration: 13s; animation-delay: -5s; }

    @keyframes snowfall {
        0% {
            top: -10px;
            transform: translateX(0) rotate(0deg);
            opacity: 1;
        }
        100% {
            top: 100vh;
            transform: translateX(100px) rotate(360deg);
            opacity: 0;
        }
    }
</style>
"""

# Logging Configuration
LOGGING_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "default": {
            "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        }
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "default",
            "level": "INFO"
        },
        "file": {
            "class": "logging.FileHandler",
            "filename": "moodtunes.log",
            "formatter": "default",
            "level": "DEBUG"
        }
    },
    "root": {
        "level": "INFO",
        "handlers": ["console", "file"]
    }
}
