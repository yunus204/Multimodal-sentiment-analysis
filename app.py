import streamlit as st
import torch
from transformers import (
    pipeline, 
    AutoTokenizer, 
    AutoModelForSequenceClassification,
    ViTImageProcessor, 
    ViTForImageClassification
)
from PIL import Image
import numpy as np
import pandas as pd
from utils import (
    preprocess_text, 
    analyze_sentiment_textblob,
    create_sentiment_chart,
    create_word_cloud,
    get_sentiment_color
)
import io
import requests
from datetime import datetime
import nltk
import ssl

try:
    _create_unverified_https_context = ssl._create_unverified_context
except AttributeError:
    pass
else:
    ssl._create_default_https_context = _create_unverified_https_context

# Download required NLTK data
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('punkt_tab')  # This is the missing resource
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')

print("NLTK data downloaded successfully!")

# Page configuration
st.set_page_config(
    page_title="Sentiment Analysis System",
    page_icon="😊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sentiment-positive {
        background-color: #2E8B57;
        color: white;
        padding: 10px;
        border-radius: 5px;
        text-align: center;
    }
    .sentiment-negative {
        background-color: #DC143C;
        color: white;
        padding: 10px;
        border-radius: 5px;
        text-align: center;
    }
    .sentiment-neutral {
        background-color: #FFD700;
        color: black;
        padding: 10px;
        border-radius: 5px;
        text-align: center;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_text_model():
    """Load pre-trained sentiment analysis model for text"""
    try:
        # Using a smaller model for faster loading
        model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSequenceClassification.from_pretrained(model_name)
        return pipeline("sentiment-analysis", model=model, tokenizer=tokenizer)
    except Exception as e:
        st.error(f"Error loading text model: {e}")
        return None
@st.cache_resource
def load_image_model():
    """Load pre-trained model for image sentiment analysis"""
    try:
        # Using a model trained on facial expressions
        processor = ViTImageProcessor.from_pretrained('dima806/facial_emotions_image_detection')
        model = ViTForImageClassification.from_pretrained('dima806/facial_emotions_image_detection')
        return processor, model
    except Exception as e:
        st.error(f"Error loading image model: {e}")
        return None, None

def analyze_sentiment_deep_learning(text, classifier):
    """Analyze sentiment using deep learning model"""
    try:
        # Truncate text if it's too long
        if len(text) > 1000:  # Rough character limit to avoid token limit
            text = text[:1000] + "... [truncated]"
        
        result = classifier(text, truncation=True, max_length=512)[0]  # Add truncation
        label = result['label']
        score = result['score']
        
        # Map labels to our sentiment categories
        label_mapping = {
            'positive': 'Positive',
            'negative': 'Negative', 
            'neutral': 'Neutral',
            'lab_0': 'Negative',
            'lab_1': 'Neutral',
            'lab_2': 'Positive'
        }
        
        sentiment = label_mapping.get(label, 'Neutral')
        emoji = "😊" if sentiment == "Positive" else "😞" if sentiment == "Negative" else "😐"
        
        return {
            'sentiment': sentiment,
            'confidence': score,
            'emoji': emoji
        }
    except Exception as e:
        st.error(f"Error in deep learning analysis: {e}")
        return None

def analyze_image_sentiment(image, processor, model):
    """Analyze sentiment from image"""
    try:
        # Preprocess the image
        inputs = processor(images=image, return_tensors="pt")
        
        # Get predictions
        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            predicted_class_idx = logits.argmax(-1).item()
            
        # Get the predicted label
        predicted_label = model.config.id2label[predicted_class_idx]
        
        # Map emotions to sentiments
        emotion_to_sentiment = {
            'happy': 'Positive',
            'sad': 'Negative',
            'angry': 'Negative',
            'surprise': 'Neutral',
            'fear': 'Negative',
            'disgust': 'Negative',
            'neutral': 'Neutral'
        }
        
        sentiment = emotion_to_sentiment.get(predicted_label.lower(), 'Neutral')
        emoji = "😊" if sentiment == "Positive" else "😞" if sentiment == "Negative" else "😐"
        
        return {
            'sentiment': sentiment,
            'emotion': predicted_label,
            'confidence': torch.nn.functional.softmax(logits, dim=-1)[0][predicted_class_idx].item(),
            'emoji': emoji
        }
    except Exception as e:
        st.error(f"Error in image analysis: {e}")
        return None

def main():
    # Initialize session state for history
    if 'text_history' not in st.session_state:
        st.session_state.text_history = []
    if 'image_history' not in st.session_state:
        st.session_state.image_history = []
    
    # Header
    st.markdown('<div class="main-header">😊 Sentiment Analysis System 😊</div>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("About")
        st.info("""
        This Sentiment Analysis System can:
        - Analyze text sentiment (Positive/Negative/Neutral)
        - Analyze sentiment from images (facial expressions)
        - Process multiple inputs (batch analysis)
        - Provide visualizations and insights
        """)
        
        st.header("Models Used")
        st.success("""
        - Text: RoBERTa (Twitter trained)
        - Images: Vision Transformer (ViT)
        - Rule-based: TextBlob
        """)
        
        st.header("Team Members")
        st.text("""
        MD. Yunus Mulla 
        MD. Owais Pendari 
        Salman Killedar
        Kumar Y Kutre
        """)
    
    # Main content tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "📝 Single Text Analysis", 
        "📊 Batch Analysis", 
        "🖼️ Image Analysis", 
        "📈 Results Dashboard"
    ])
    
    # Load models
    with st.spinner("Loading AI models... This may take a few seconds."):
        text_classifier = load_text_model()
        image_processor, image_model = load_image_model()
    
    # Tab 1: Single Text Analysis
    with tab1:
        st.header("Single Text Sentiment Analysis")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            input_text = st.text_area(
                "Enter text to analyze:",
                height=150,
                placeholder="Type your text here...\n\nExample: I absolutely love this product! It's amazing and has completely changed my daily routine for the better."
            )
            
            analysis_method = st.radio(
                "Select analysis method:",
                ["Deep Learning (RoBERTa)", "Rule-based (TextBlob)", "Both"]
            )
        
        with col2:
            st.subheader("Quick Examples")
            example_texts = [
                "I love this product! It's amazing!",
                "This is the worst experience ever.",
                "The weather is okay today.",
                "The service was terrible but the food was good."
            ]
            
            for example in example_texts:
                if st.button(example, key=example):
                    input_text = example
        
        if st.button("Analyze Sentiment", type="primary") and input_text:
            with st.spinner("Analyzing sentiment..."):
                # Preprocess text
                processed_text = preprocess_text(input_text)
                
                results = {}
                
                # Perform analysis based on selected method
                if analysis_method in ["Deep Learning (RoBERTa)", "Both"] and text_classifier:
                    dl_result = analyze_sentiment_deep_learning(input_text, text_classifier)
                    if dl_result:
                        results['deep_learning'] = dl_result
                
                if analysis_method in ["Rule-based (TextBlob)", "Both"]:
                    tb_result = analyze_sentiment_textblob(input_text)
                    results['textblob'] = tb_result
                
                # Display results
                if results:
                    st.subheader("Analysis Results")
                    
                    # Create columns for results
                    cols = st.columns(len(results))
                    
                    for idx, (method, result) in enumerate(results.items()):
                        with cols[idx]:
                            sentiment = result['sentiment']
                            emoji = result['emoji']
                            confidence = result.get('confidence', result.get('polarity', 0))
                            
                            st.markdown(f"### {method.replace('_', ' ').title()}")
                            st.markdown(
                                f"<div class='sentiment-{sentiment.lower()}'>"
                                f"<h2>{emoji} {sentiment}</h2>"
                                f"</div>",
                                unsafe_allow_html=True
                            )
                            
                            if 'confidence' in result:
                                st.metric("Confidence", f"{confidence:.2%}")
                            elif 'polarity' in result:
                                st.metric("Polarity Score", f"{confidence:.3f}")
                                st.metric("Subjectivity", f"{result['subjectivity']:.3f}")
                    
                    # Word Cloud
                    if processed_text:
                        st.subheader("Word Cloud")
                        fig = create_word_cloud(processed_text, sentiment)
                        if fig:
                            st.pyplot(fig)
                    
                    # Save to history
                    st.session_state.text_history.append({
                        'timestamp': datetime.now(),
                        'text': input_text[:100] + "..." if len(input_text) > 100 else input_text,
                        'sentiment': sentiment,
                        'method': analysis_method,
                        'full_text': input_text
                    })
    
    # Tab 2: Batch Analysis
    with tab2:
        st.header("Batch Text Analysis")
        
        batch_option = st.radio(
            "Choose input method:",
            ["Upload CSV file", "Enter multiple texts"]
        )
        
        if batch_option == "Upload CSV file":
            uploaded_file = st.file_uploader("Upload CSV file with text column", type=['csv'])
            if uploaded_file:
                df = pd.read_csv(uploaded_file)
                st.write("Preview of uploaded data:")
                st.dataframe(df.head())
                
                text_column = st.selectbox("Select text column", df.columns)
                
                if st.button("Analyze Batch") and text_column:
                    with st.spinner("Analyzing batch data..."):
                        results = []
                        progress_bar = st.progress(0)
                        
                        for i, text in enumerate(df[text_column].astype(str)):
                            if text_classifier:
                                result = analyze_sentiment_deep_learning(text, text_classifier)
                                if result:
                                    results.append({
                                        'text': text[:100] + "..." if len(text) > 100 else text,
                                        'sentiment': result['sentiment'],
                                        'confidence': result['confidence'],
                                        'emoji': result['emoji']
                                    })
                            
                            progress_bar.progress((i + 1) / len(df))
                        
                        results_df = pd.DataFrame(results)
                        st.subheader("Batch Analysis Results")
                        st.dataframe(results_df)
                        
                        # Sentiment distribution
                        sentiment_counts = results_df['sentiment'].value_counts()
                        fig = create_sentiment_chart(sentiment_counts)
                        st.plotly_chart(fig)
        
        else:  # Enter multiple texts
            batch_texts = st.text_area(
                "Enter multiple texts (one per line):",
                height=200,
                placeholder="Enter each text on a new line...\n\nExample:\nI love this!\nThis is terrible.\nIt's okay."
            )
            
            if st.button("Analyze Multiple Texts") and batch_texts:
                texts = [text.strip() for text in batch_texts.split('\n') if text.strip()]
                
                with st.spinner(f"Analyzing {len(texts)} texts..."):
                    results = []
                    progress_bar = st.progress(0)
                    
                    for i, text in enumerate(texts):
                        if text_classifier:
                            result = analyze_sentiment_deep_learning(text, text_classifier)
                            if result:
                                results.append({
                                    'text': text[:100] + "..." if len(text) > 100 else text,
                                    'sentiment': result['sentiment'],
                                    'confidence': result['confidence'],
                                    'emoji': result['emoji']
                                })
                        
                        progress_bar.progress((i + 1) / len(texts))
                    
                    if results:
                        results_df = pd.DataFrame(results)
                        st.subheader("Analysis Results")
                        st.dataframe(results_df)
                        
                        # Sentiment distribution
                        sentiment_counts = results_df['sentiment'].value_counts()
                        fig = create_sentiment_chart(sentiment_counts)
                        st.plotly_chart(fig)
    
    # Tab 3: Image Analysis
    with tab3:
        st.header("Image Sentiment Analysis")
        
        if image_processor is None or image_model is None:
            st.warning("Image analysis model could not be loaded. Using demo mode.")
        
        image_source = st.radio(
            "Image source:",
            ["Upload image", "Use sample image", "Enter image URL"]
        )
        
        image = None
        
        if image_source == "Upload image":
            uploaded_image = st.file_uploader("Choose an image", type=['jpg', 'jpeg', 'png'])
            if uploaded_image:
                image = Image.open(uploaded_image)
        
        elif image_source == "Use sample image":
            sample_option = st.selectbox(
                "Choose sample image type:",
                ["Happy", "Sad", "Neutral"]
            )
            
            # Create sample images (in real implementation, you'd have actual images)
            st.info("In a full implementation, this would load actual sample images.")
            # For demo purposes, we'll create a colored image
            if st.button("Generate Sample Image"):
                color_map = {
                    "Happy": (255, 255, 0),    # Yellow
                    "Sad": (0, 0, 255),        # Blue  
                    "Neutral": (128, 128, 128) # Gray
                }
                color = color_map.get(sample_option, (128, 128, 128))
                image = Image.new('RGB', (300, 300), color)
        
        elif image_source == "Enter image URL":
            image_url = st.text_input("Enter image URL:")
            if image_url:
                try:
                    response = requests.get(image_url, timeout=10)
                    image = Image.open(io.BytesIO(response.content))
                except Exception as e:
                    st.error(f"Error loading image from URL: {e}")
        
        if image:
            st.image(image, caption="Uploaded Image", use_column_width=True)
            
            if st.button("Analyze Image Sentiment", type="primary"):
                with st.spinner("Analyzing image..."):
                    if image_processor and image_model:
                        result = analyze_image_sentiment(image, image_processor, image_model)
                    else:
                        # Demo result
                        result = {
                            'sentiment': 'Neutral',
                            'emotion': 'neutral',
                            'confidence': 0.85,
                            'emoji': '😐'
                        }
                    
                    if result:
                        st.subheader("Image Analysis Results")
                        
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.markdown(
                                f"<div class='sentiment-{result['sentiment'].lower()}'>"
                                f"<h2>{result['emoji']} {result['sentiment']}</h2>"
                                f"</div>",
                                unsafe_allow_html=True
                            )
                        
                        with col2:
                            st.metric("Detected Emotion", result['emotion'])
                        
                        with col3:
                            st.metric("Confidence", f"{result['confidence']:.2%}")
                        
                        # Save to history
                        st.session_state.image_history.append({
                            'timestamp': datetime.now(),
                            'sentiment': result['sentiment'],
                            'emotion': result['emotion'],
                            'confidence': result['confidence']
                        })
    
    # Tab 4: Results Dashboard
    with tab4:
        st.header("Analysis History Dashboard")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Text Analysis History")
            if st.session_state.text_history:
                text_history_df = pd.DataFrame(st.session_state.text_history)
                st.dataframe(text_history_df)
                
                # Text sentiment distribution
                if len(text_history_df) > 0:
                    text_sentiment_counts = text_history_df['sentiment'].value_counts()
                    fig = create_sentiment_chart(text_sentiment_counts)
                    st.plotly_chart(fig)
            else:
                st.info("No text analysis history yet.")
        
        with col2:
            st.subheader("Image Analysis History")
            if st.session_state.image_history:
                image_history_df = pd.DataFrame(st.session_state.image_history)
                st.dataframe(image_history_df)
                
                # Image sentiment distribution
                if len(image_history_df) > 0:
                    image_sentiment_counts = image_history_df['sentiment'].value_counts()
                    fig = create_sentiment_chart(image_sentiment_counts)
                    st.plotly_chart(fig)
            else:
                st.info("No image analysis history yet.")
        
        # Clear history button
        if st.button("Clear All History"):
            st.session_state.text_history = []
            st.session_state.image_history = []
            st.success("History cleared!")
            st.rerun()

if __name__ == "__main__":
    main()