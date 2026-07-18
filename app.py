import streamlit as st
import pandas as pd
import numpy as np
import re
import spacy
import nltk
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.experimental import enable_halving_search_cv
from sklearn.model_selection import HalvingGridSearchCV, train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import plotly.express as px
import plotly.graph_objects as go
import pickle
import os
import time

# Set Page Config with a premium styling feel
st.set_page_config(
    page_title="Sentiment Analysis Dashboard",
    page_icon="🎭",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium CSS styling for modern card layout, gradients, typography, and glassmorphism
st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
        
        html, body, [class*="css"] {
            font-family: 'Outfit', sans-serif;
        }
        
        .main {
            background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 100%);
            color: #f8fafc;
        }
        
        .stButton>button {
            background: linear-gradient(90deg, #6366f1 0%, #a855f7 100%);
            color: white;
            border: none;
            padding: 10px 24px;
            font-weight: 600;
            border-radius: 8px;
            transition: all 0.3s ease;
            box-shadow: 0 4px 15px rgba(99, 102, 241, 0.4);
        }
        
        .stButton>button:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 20px rgba(99, 102, 241, 0.6);
            color: white;
        }
        
        .metric-card {
            background: rgba(30, 41, 59, 0.7);
            border: 1px solid rgba(255, 255, 255, 0.1);
            backdrop-filter: blur(12px);
            padding: 20px;
            border-radius: 16px;
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
            text-align: center;
        }
        
        .metric-value {
            font-size: 2.2rem;
            font-weight: 700;
            background: linear-gradient(90deg, #38bdf8, #818cf8);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        
        .metric-label {
            font-size: 0.9rem;
            color: #94a3b8;
            text-transform: uppercase;
            letter-spacing: 1px;
            margin-top: 5px;
        }

        .sentiment-card {
            padding: 24px;
            border-radius: 16px;
            border: 1px solid rgba(255, 255, 255, 0.15);
            text-align: center;
            margin-top: 20px;
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.4);
        }
        
        .sentiment-positive {
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.2) 0%, rgba(5, 150, 105, 0.2) 100%);
            border-color: rgba(16, 185, 129, 0.4);
        }
        
        .sentiment-negative {
            background: linear-gradient(135deg, rgba(239, 68, 68, 0.2) 0%, rgba(220, 38, 38, 0.2) 100%);
            border-color: rgba(239, 68, 68, 0.4);
        }
    </style>
""", unsafe_allow_html=True)

# Load spaCy model with disabled parser and NER for speed
try:
    nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])
except OSError:
    st.error("spaCy English model 'en_core_web_sm' is missing. Please run: python -m spacy download en_core_web_sm")
    st.stop()

# Helper function to load raw data
@st.cache_data
def load_raw_data():
    if not os.path.exists('train.txt') or not os.path.exists('val.txt'):
        st.error("Dataset files 'train.txt' or 'val.txt' are missing in the workspace directory.")
        st.stop()
    df_train = pd.read_csv('train.txt', delimiter=";", names=['text','label'])
    df_val = pd.read_csv('val.txt', delimiter=";", names=['text','label'])
    df = pd.concat([df_train, df_val]).reset_index(drop=True)
    return df

# Batch processing via nlp.pipe
@st.cache_data
def preprocess_dataset(texts_list):
    cleaned_texts = [re.sub('[^a-zA-Z]', ' ', str(text)).lower() for text in texts_list]
    output = []
    for doc in nlp.pipe(cleaned_texts, batch_size=1000, n_process=1):
        cleaned_tokens = []
        for token in doc:
            if not token.is_stop and not token.is_punct and not token.is_space and token.text.strip() != '':
                lemma = token.lemma_.lower().strip()
                if lemma and len(lemma) > 2:
                    cleaned_tokens.append(lemma)
        output.append(' '.join(cleaned_tokens))
    return output

# Cached loader that checks if preprocessed CSV exists
@st.cache_data
def load_processed_data():
    if os.path.exists('preprocessed_df.csv'):
        df_proc = pd.read_csv('preprocessed_df.csv')
        df_proc['clean_text'] = df_proc['clean_text'].fillna('')
        return df_proc
    else:
        st.info("No preprocessed cache found. Preprocessing dataset (one-time operation)...")
        df_raw = load_raw_data()
        df_raw['clean_text'] = preprocess_dataset(list(df_raw['text']))
        df_raw['mapped_label'] = df_raw['label'].map({'surprise': 1, 'joy': 1, 'love': 1, 'fear': 0, 'anger': 0, 'sadness': 0})
        df_raw.to_csv('preprocessed_df.csv', index=False)
        return df_raw

# Sidebar layout
st.sidebar.markdown("<h1 style='text-align: center;'>🎭 Emotion & Sentiment</h1>", unsafe_allow_html=True)
st.sidebar.markdown("<p style='text-align: center; color: #94a3b8;'>Sentiment Analysis Dashboard & Classifier</p>", unsafe_allow_html=True)
st.sidebar.markdown("---")

menu = st.sidebar.radio(
    "Navigation Menu",
    ["📊 Dataset Insights", "⚙️ Model Training & Tuning", "🔮 Sentiment Predictor"]
)

# Load data (super fast due to CSV cache)
df = load_processed_data()

if menu == "📊 Dataset Insights":
    st.markdown("<h2 style='color: #6366f1;'>📊 Dataset Insights & Exploratory Analysis</h2>", unsafe_allow_html=True)
    st.markdown("Explore the emotion dataset statistics, distribution, and word frequencies.")
    
    # KPIs in cards
    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    with kpi1:
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{len(df):,}</div>
                <div class="metric-label">Total Sentences</div>
            </div>
        """, unsafe_allow_html=True)
    with kpi2:
        num_pos = len(df[df['label'].isin(['joy', 'love', 'surprise'])])
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{num_pos:,}</div>
                <div class="metric-label">Positive Emotions</div>
            </div>
        """, unsafe_allow_html=True)
    with kpi3:
        num_neg = len(df[df['label'].isin(['sadness', 'anger', 'fear'])])
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{num_neg:,}</div>
                <div class="metric-label">Negative Emotions</div>
            </div>
        """, unsafe_allow_html=True)
    with kpi4:
        avg_len = int(df['text'].apply(lambda x: len(x.split())).mean())
        st.markdown(f"""
            <div class="metric-card">
                <div class="metric-value">{avg_len}</div>
                <div class="metric-label">Avg Words / Sentence</div>
            </div>
        """, unsafe_allow_html=True)
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### 🎭 Original Emotion Distribution")
        counts = df['label'].value_counts().reset_index()
        counts.columns = ['Emotion', 'Count']
        fig = px.bar(
            counts, 
            y='Emotion', 
            x='Count', 
            orientation='h',
            color='Emotion',
            color_discrete_sequence=px.colors.qualitative.Pastel,
            template="plotly_dark"
        )
        fig.update_layout(showlegend=False, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)
        
    with col2:
        st.markdown("### ☯️ Positive vs Negative Split")
        df_mapped = df.copy()
        df_mapped['Sentiment'] = df_mapped['label'].map({
            'surprise': 'Positive', 'joy': 'Positive', 'love': 'Positive', 
            'fear': 'Negative', 'anger': 'Negative', 'sadness': 'Negative'
        })
        sent_counts = df_mapped['Sentiment'].value_counts().reset_index()
        sent_counts.columns = ['Sentiment', 'Count']
        fig2 = px.pie(
            sent_counts, 
            names='Sentiment', 
            values='Count',
            color='Sentiment',
            color_discrete_map={'Positive': '#10b981', 'Negative': '#ef4444'},
            hole=0.4,
            template="plotly_dark"
        )
        fig2.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig2, use_container_width=True)
        
    st.markdown("### ☁️ Word Cloud of Cleaned Texts")
    wordcloud_select = st.selectbox("Generate Word Cloud for:", ["All Text", "Positive Sentiments", "Negative Sentiments"])
    
    if wordcloud_select == "Positive Sentiments":
        subset = df[df['label'].isin(['joy', 'love', 'surprise'])]
    elif wordcloud_select == "Negative Sentiments":
        subset = df[df['label'].isin(['sadness', 'anger', 'fear'])]
    else:
        subset = df
        
    subset_sample = subset.sample(n=min(5000, len(subset)), random_state=42)
    
    with st.spinner("Generating Word Cloud..."):
        # Instant join utilizing clean_text from CSV cache! No tokenization delay.
        combined_text = " ".join(list(subset_sample['clean_text'].astype(str)))
        
        if combined_text.strip():
            wc = WordCloud(width=1200, height=600, background_color='#0f172a', colormap='rainbow', max_words=150).generate(combined_text)
            fig_wc, ax = plt.subplots(figsize=(12, 6))
            ax.imshow(wc, interpolation='bilinear')
            ax.axis('off')
            fig_wc.patch.set_facecolor('#0f172a')
            st.pyplot(fig_wc)
        else:
            st.warning("No words found to generate Word Cloud.")
            
    st.markdown("### 📋 Dataset Sample Viewer")
    st.dataframe(df.head(100), use_container_width=True)


elif menu == "⚙️ Model Training & Tuning":
    st.markdown("<h2 style='color: #a855f7;'>⚙️ Model Training & Grid Search</h2>", unsafe_allow_html=True)
    st.markdown("Configure Random Forest hyperparameters, perform Halving Grid Search, and evaluate model performance.")
    
    st.markdown("### 🛠️ Configuration Settings")
    col1, col2, col3 = st.columns(3)
    with col1:
        sample_size = st.slider("Dataset Training Sample Size", min_value=1000, max_value=len(df), value=8000, step=1000,
                                help="Select sample size for Grid Search. Performance is cached and fast.")
    with col2:
        cv_folds = st.slider("Cross-Validation Folds (CV)", min_value=2, max_value=5, value=3)
    with col3:
        test_size = st.slider("Test Split Size (%)", min_value=10, max_value=40, value=20, step=5) / 100.0

    st.markdown("### 🎛️ Hyperparameter Grid Search Options")
    col_param1, col_param2 = st.columns(2)
    with col_param1:
        n_estimators_options = st.multiselect("n_estimators (Number of Trees)", [50, 100, 200], default=[100])
        max_depth_options = st.multiselect("max_depth (Max Tree Depth)", [10, 20, None], default=[20])
    with col_param2:
        min_samples_split = st.multiselect("min_samples_split", [2, 5, 10], default=[5])
        min_samples_leaf = st.multiselect("min_samples_leaf", [1, 2, 5], default=[2])

    train_btn = st.button("🚀 Start Grid Search & Train Model")
    
    if train_btn:
        status_placeholder = st.empty()
        status_placeholder.info("1. Loading cached preprocessed data (instant)...")
        
        # Sample data
        df_sampled = df.sample(n=sample_size, random_state=42).reset_index(drop=True)
        df_sampled['mapped_label'] = df_sampled['label'].map({
            'surprise': 1, 'joy': 1, 'love': 1, 
            'fear': 0, 'anger': 0, 'sadness': 0
        })
        
        # Extract features (using pre-processed text from cache)
        preprocessed = list(df_sampled['clean_text'].astype(str))
        
        status_placeholder.info("2. Extracting features via CountVectorizer (min_df=2)...")
        
        # Vectorize
        cv = CountVectorizer(ngram_range=(1,2), min_df=2)
        x = cv.fit_transform(preprocessed)
        y = df_sampled['mapped_label']
        
        # Split
        x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=test_size, random_state=42)
        
        status_placeholder.info("3. Running HalvingGridSearchCV...")
        
        # Define model & params
        model = RandomForestClassifier(n_jobs=-1, random_state=42)
        parameters = {
            'max_features': ['sqrt'],
            'n_estimators': n_estimators_options if n_estimators_options else [100],
            'max_depth': max_depth_options if max_depth_options else [20],
            'min_samples_split': min_samples_split if min_samples_split else [5],
            'min_samples_leaf': min_samples_leaf if min_samples_leaf else [2],
            'bootstrap': [True]
        }
        
        grid_search = HalvingGridSearchCV(
            model,
            parameters,
            cv=cv_folds,
            factor=3,
            n_jobs=-1,
            random_state=42
        )
        
        start_time = time.time()
        grid_search.fit(x_train, y_train)
        fit_time = time.time() - start_time
        
        # Best model
        best_model = grid_search.best_estimator_
        y_pred = best_model.predict(x_test)
        acc = accuracy_score(y_test, y_pred)
        
        # Save model
        with open('model.pkl', 'wb') as f:
            pickle.dump(best_model, f)
        with open('vectorizer.pkl', 'wb') as f:
            pickle.dump(cv, f)
            
        status_placeholder.success(f"🎉 Model Training Complete in {fit_time:.2f} seconds!")
        
        # Results metrics
        st.markdown("### 🏆 Training Results")
        res1, res2 = st.columns(2)
        with res1:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{acc*100:.2f}%</div>
                    <div class="metric-label">Testing Accuracy</div>
                </div>
            """, unsafe_allow_html=True)
        with res2:
            st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{grid_search.best_params_}</div>
                    <div class="metric-label">Best Parameters Selected</div>
                </div>
            """, unsafe_allow_html=True)
            
        st.markdown("<br>", unsafe_allow_html=True)
        
        eval1, eval2 = st.columns(2)
        with eval1:
            st.markdown("#### 🧩 Confusion Matrix")
            cm = confusion_matrix(y_test, y_pred)
            fig_cm = px.imshow(
                cm, 
                text_auto=True, 
                color_continuous_scale='Purples', 
                labels=dict(x="Predicted", y="Actual", color="Count"),
                x=['Negative (0)', 'Positive (1)'],
                y=['Negative (0)', 'Positive (1)'],
                template="plotly_dark"
            )
            fig_cm.update_layout(paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            st.plotly_chart(fig_cm, use_container_width=True)
            
        with eval2:
            st.markdown("#### 📋 Classification Report")
            rep_dict = classification_report(y_test, y_pred, output_dict=True)
            rep_df = pd.DataFrame(rep_dict).transpose()
            st.dataframe(rep_df.style.background_gradient(cmap='Purples'), use_container_width=True)


elif menu == "🔮 Sentiment Predictor":
    st.markdown("<h2 style='color: #38bdf8;'>🔮 Real-time Sentiment Predictor</h2>", unsafe_allow_html=True)
    st.markdown("Type any text below and see how the trained Random Forest model classifies its sentiment.")
    
    # Load model and vectorizer
    if os.path.exists('model.pkl') and os.path.exists('vectorizer.pkl'):
        with open('model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('vectorizer.pkl', 'rb') as f:
            cv = pickle.load(f)
            
        user_input = st.text_area(
            "Enter sentence to analyze:",
            placeholder="Type your feelings here... e.g., I feel amazing and full of joy today!"
        )
        
        if user_input:
            # Single text preprocessing (ultra-fast)
            cleaned = re.sub('[^a-zA-Z]', ' ', user_input).lower()
            doc = nlp(cleaned)
            cleaned_tokens = []
            for token in doc:
                if not token.is_stop and not token.is_punct and not token.is_space and token.text.strip() != '':
                    lemma = token.lemma_.lower().strip()
                    if lemma and len(lemma) > 2:
                        cleaned_tokens.append(lemma)
            processed_input = ' '.join(cleaned_tokens)
            
            # Predict
            features = cv.transform([processed_input])
            prediction = model.predict(features)[0]
            probs = model.predict_proba(features)[0]
            
            st.markdown("### Classification Result")
            if prediction == 1:
                st.markdown(f"""
                    <div class="sentiment-card sentiment-positive">
                        <h2 style='margin: 0; color: #10b981;'>😊 Positive Sentiment</h2>
                        <p style='color: #a7f3d0; font-size: 1.1rem; margin-top: 10px;'>
                            The model detected a positive emotion.
                        </p>
                    </div>
                """, unsafe_allow_html=True)
                confidence = probs[1] * 100
            else:
                st.markdown(f"""
                    <div class="sentiment-card sentiment-negative">
                        <h2 style='margin: 0; color: #ef4444;'>😔 Negative Sentiment</h2>
                        <p style='color: #fca5a5; font-size: 1.1rem; margin-top: 10px;'>
                            The model detected a negative emotion.
                        </p>
                    </div>
                """, unsafe_allow_html=True)
                confidence = probs[0] * 100
                
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(f"**Confidence Level:** {confidence:.2f}%")
            st.progress(confidence / 100.0)
            
            # Show word tokens used by model
            st.markdown("---")
            st.markdown("#### 🔍 Processing Analysis")
            st.markdown(f"**Original Text:** *\"{user_input}\"*")
            st.markdown(f"**Processed Tokens:** `{processed_input if processed_input else '(None - all words filtered out)'}`")
            
    else:
        st.error("No model found. Please train the model in the Training tab first.")
