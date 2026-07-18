import pandas as pd
import numpy as np
import re
import spacy
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.ensemble import RandomForestClassifier
import pickle
import os
import time

print("Loading data...")
df_train = pd.read_csv('train.txt', delimiter=";", names=['text','label'])
df_val = pd.read_csv('val.txt', delimiter=";", names=['text','label'])
df = pd.concat([df_train, df_val]).reset_index(drop=True)
df['mapped_label'] = df['label'].map({'surprise': 1, 'joy': 1, 'love': 1, 'fear': 0, 'anger': 0, 'sadness': 0})

print("Loading spaCy model (disabled parser & NER for speed)...")
nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

def preprocess(texts_list):
    # Pre-clean strings
    cleaned_texts = [re.sub('[^a-zA-Z]', ' ', str(text)).lower() for text in texts_list]
    
    output = []
    # Use batch processing via nlp.pipe
    for doc in nlp.pipe(cleaned_texts, batch_size=1000, n_process=1):
        cleaned_tokens = []
        for token in doc:
            if not token.is_stop and not token.is_punct and not token.is_space and token.text.strip() != '':
                lemma = token.lemma_.lower().strip()
                if lemma and len(lemma) > 2:
                    cleaned_tokens.append(lemma)
        output.append(' '.join(cleaned_tokens))
    return output

print("Preprocessing dataset using optimized batch pipeline...")
start = time.time()
preprocessed_texts = preprocess(list(df['text']))
print(f"Preprocessing completed in {time.time() - start:.2f} seconds!")

# Save preprocessed text to CSV for instant app load
df['clean_text'] = preprocessed_texts
df.to_csv('preprocessed_df.csv', index=False)
print("Saved preprocessed_df.csv successfully!")

print("Vectorizing text using CountVectorizer (min_df=2)...")
cv = CountVectorizer(ngram_range=(1,2), min_df=2)
x = cv.fit_transform(preprocessed_texts)
y = df['mapped_label']

print("Training Random Forest Classifier...")
start = time.time()
model = RandomForestClassifier(n_estimators=100, max_depth=20, n_jobs=-1, random_state=42)
model.fit(x, y)
print(f"Training completed in {time.time() - start:.2f} seconds!")

print("Saving model and vectorizer...")
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)
with open('vectorizer.pkl', 'wb') as f:
    pickle.dump(cv, f)

print("Baseline training completed successfully! model.pkl and vectorizer.pkl saved.")
