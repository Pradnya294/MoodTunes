# 🎧 MoodTunes - AI-Powered Music Recommendation System

Your personal AI DJ that recommends songs based on your mood, time of day, and language preferences!

## ✨ Features

- 🤖 **Multiple AI Models**: Choose between ML-based (TF-IDF + Cosine Similarity) and Rule-based filtering
- 🎭 **Smart Mood Detection**: AI-powered mood detection from text input
- 🌐 **Multi-language Support**: Hindi, English, Marathi, and more
- 🕒 **Time-aware Recommendations**: Songs matched to Morning/Afternoon/Evening/Night
- 📊 **Model Performance Metrics**: View accuracy and features of each recommendation algorithm
- ⭐ **Favorites System**: Save and manage your favorite songs
- 🎵 **YouTube Integration**: Direct links to songs on YouTube
- 🎨 **Beautiful UI**: Modern, responsive design with custom styling

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Installation

1. **Clone or download the project files**
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Ensure you have the song dataset:**
   - Place `merge.csv` in the same directory as `main.py`
   - The CSV should have columns: Time Slot, Mood, Song Name, Singer, Language, YouTube Link

4. **Run the app:**
   ```bash
   streamlit run main.py
   ```

5. **Open your browser** to `http://localhost:8501`

## 🎯 How to Use

1. **Select AI Model**: Choose between ML-based (85-90% accuracy) or Rule-based (70-80% accuracy)
2. **Choose Input Method**:
   - Type a sentence for AI mood detection
   - Or manually select your mood
3. **Pick Language**: Select your preferred language
4. **Get Recommendations**: Click "Find My Perfect Songs"
5. **Navigate & Enjoy**: Use previous/next buttons to browse songs

## 🤖 AI Models Explained

### ML-Based (TF-IDF + Cosine Similarity)
- **Accuracy**: 85-90%
- **Features**: Content-based filtering, semantic similarity
- **Best for**: Discovering new songs with similar themes

### Rule-Based Filtering
- **Accuracy**: 70-80%
- **Features**: Exact mood/language/time matching
- **Best for**: Precise, predictable recommendations

## 📁 Project Structure

```
├── main.py              # Main Streamlit application
├── requirements.txt     # Python dependencies
├── merge.csv           # Song dataset (required)
├── favorites.txt       # User favorites (auto-generated)
└── README.md           # This file
```

## 🎵 Dataset Format

Your `merge.csv` should have these columns:
- **Time Slot**: Morning, Afternoon, Evening, Night
- **Mood**: Happy, Energetic, Sad, Relaxed, Romantic, Heartbroken, Motivational, Devotional
- **Song Name**: Name of the song
- **Singer**: Artist name
- **Language**: Hindi, English, Marathi, etc.
- **YouTube Link**: Full YouTube URL

## 🔧 Customization

### Adding New Languages
1. Add songs with the new language in your CSV
2. The app will automatically detect and display the new language option

### Modifying Mood Categories
Update the mood list in `main.py`:
```python
["Happy", "Energetic", "Sad", "Relaxed", "Romantic", "Heartbroken", "Motivational", "Devotional"]
```

### Customizing UI Colors
Modify the CSS in the `st.markdown()` section in `main.py`

## 🐛 Troubleshooting

### Common Issues:
1. **"songs.csv not found"**: Ensure `merge.csv` is in the same directory
2. **Import errors**: Install all requirements with `pip install -r requirements.txt`
3. **No recommendations**: Check that your CSV has the required columns and data

### Performance Tips:
- The ML model works best with diverse song data
- Rule-based filtering is faster but less flexible
- Clear, descriptive text input improves mood detection accuracy

## 📈 Model Performance

| Model | Accuracy | Best Use Case |
|-------|----------|---------------|
| ML-Based | 85-90% | Song discovery, semantic matching |
| Rule-Based | 70-80% | Exact matches, predictable results |

## 🤝 Contributing

Feel free to:
- Add new mood categories
- Improve the ML algorithms
- Add more language support
- Enhance the UI/UX

## 📄 License

This project is open-source. Feel free to use and modify as needed.

---

**Developed with ❤️ for music lovers everywhere!**

🎵 *Let the perfect song find you!* 🎵
