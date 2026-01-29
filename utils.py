import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from textblob import TextBlob
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import pandas as pd

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

def preprocess_text(text):
    """
    Preprocess text by removing special characters, stopwords, and performing tokenization
    """
    # Convert to lowercase
    text = text.lower()
    
    # Remove special characters and digits
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Tokenize
    tokens = word_tokenize(text)
    
    # Remove stopwords
    stop_words = set(stopwords.words('english'))
    tokens = [token for token in tokens if token not in stop_words]
    
    return ' '.join(tokens)

def analyze_sentiment_textblob(text):
    """
    Analyze sentiment using TextBlob (rule-based approach)
    """
    analysis = TextBlob(text)
    
    # Get polarity score (-1 to 1)
    polarity = analysis.sentiment.polarity
    
    # Classify sentiment
    if polarity > 0.1:
        sentiment = "Positive"
        emoji = "😊"
    elif polarity < -0.1:
        sentiment = "Negative"
        emoji = "😞"
    else:
        sentiment = "Neutral"
        emoji = "😐"
    
    return {
        'sentiment': sentiment,
        'polarity': polarity,
        'subjectivity': analysis.sentiment.subjectivity,
        'emoji': emoji
    }

def create_sentiment_chart(sentiment_counts):
    """
    Create a pie chart for sentiment distribution
    """
    fig = px.pie(
        values=list(sentiment_counts.values),  # Remove parentheses - use .values not .values()
        names=list(sentiment_counts.keys()),
        title="Sentiment Distribution",
        color=list(sentiment_counts.keys()),
        color_discrete_map={
            'Positive': '#2E8B57',
            'Negative': '#DC143C', 
            'Neutral': '#FFD700'
        }
    )
    return fig

def create_word_cloud(text, sentiment):
    """
    Create a word cloud for the given text
    """
    if not text.strip():
        return None
        
    wordcloud = WordCloud(
        width=800,
        height=400,
        background_color='white',
        colormap='viridis' if sentiment == 'Positive' else 'Reds' if sentiment == 'Negative' else 'Blues',
        max_words=100
    ).generate(text)
    
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.imshow(wordcloud, interpolation='bilinear')
    ax.axis('off')
    ax.set_title(f'Word Cloud - {sentiment} Sentiment')
    
    return fig

def get_sentiment_color(sentiment):
    """
    Get color for sentiment
    """
    colors = {
        'Positive': '#2E8B57',  # Sea Green
        'Negative': '#DC143C',  # Crimson
        'Neutral': '#FFD700'    # Gold
    }
    return colors.get(sentiment, '#808080')