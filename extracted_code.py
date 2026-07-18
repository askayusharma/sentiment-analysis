# --- CELL 0 ---
import numpy as np  #It is a faster array than list and performs faster calculation
import pandas as pd #to import the dataset and perform data manipulation
import matplotlib.pyplot as plt #Both are be using to present the data
import seaborn as sns #Both are be using to present the data
import re #for the data cleaning

import nltk #natural language processing
from nltk.corpus import stopwords #list or collection of word
import spacy #change all the words into base word
#wordcloud
from wordcloud import WordCloud
#It is going to use the words which are going to be frequently used and create a wordcloud with text represented in larger size for the larger words

#Now downloading the wordnet and stopword using nltk
nltk.download('stopwords')
nltk.download('wordnet') #It is going to create a network around the the words

#time to create vector
from sklearn.feature_extraction.text import CountVectorizer #It is going to count the words aka Vectorization
#from sklearn.model_selection import GridSearchCV #To perform the hyperparameter tuning on random forest to find the best parameter value





from sklearn.experimental import enable_halving_search_cv
from sklearn.model_selection import HalvingGridSearchCV




#Grid search CV can also use extra search cv
from sklearn.ensemble import RandomForestClassifier

#Evaluation Metrics
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report#To get all the precision and recall
from sklearn.metrics import ConfusionMatrixDisplay #To plot the confusion matrix



# --- CELL 1 ---
nlp = spacy.load("en_core_web_sm")



# --- CELL 2 ---
df_train=pd.read_csv('train.txt',delimiter=";",names=['text','label'])
df_val=pd.read_csv('val.txt',delimiter=";",names=['text','label'])



# --- CELL 3 ---
df=pd.concat([df_train,df_val]) #This concatinates both train validation dataset
df.reset_index(inplace=True,drop=True) #This changes the index value that are going to show error after concat in series



# --- CELL 4 ---
df.label.unique() #to get all the unique emotions



# --- CELL 5 ---
df.label.value_counts().plot.barh() #counting for every emotion and showcasing



# --- CELL 6 ---
df['label'].replace(to_replace=['surprise','joy','love'],value=1,inplace=True)
df['label'].replace(to_replace=['fear','anger','sadness'],value=0,inplace=True)



# --- CELL 7 ---
#creating function for removing the stop words as well as converting words into its base form by converting whole text into proper strings without any number or symbol
def transformation(df_columns):
  output = []
  for text_item in df_columns:
    # 1. Clean the raw text (remove non-alphabetic, lowercase)
    cleaned_text = re.sub('[^a-zA-Z]', ' ', str(text_item))
    cleaned_text = cleaned_text.lower()

    # 2. Process the cleaned text with spaCy
    doc = nlp(cleaned_text)

    # 3. Extract lemmas, filtering out stopwords, punctuation, spaces, and single-character words
    cleaned_tokens = []
    for token in doc:
      # Check if it's a stopword, punctuation, or whitespace and ensure text is not empty
      if not token.is_stop and not token.is_punct and not token.is_space and token.text.strip() != '':
        # Lowercase the lemma to ensure consistency
        lemma = token.lemma_.lower().strip()
        # Add condition to ensure lemma is not empty and has length > 1
        if lemma and len(lemma) > 2:
          cleaned_tokens.append(lemma)

    # 4. Join back into a string
    output.append(' '.join(cleaned_tokens))
  return output



# --- CELL 8 ---
var=transformation(df.text)



# --- CELL 9 ---
word=''
for i in var:
  for j in i:
    word+=' '.join(j)




# --- CELL 10 ---
wordcloud = WordCloud(width=1000, height=500, background_color='white',min_font_size=10).generate(word)
plt.figure(figsize=(10, 5))
plt.imshow(wordcloud)
plt.axis('off')  
plt.title("sentiment analysis wordcloud")
plt.show()



# --- CELL 11 ---
cv=CountVectorizer(ngram_range=(1,2))
traindata=cv.fit_transform(var)
x_train=traindata
y_train=df.label



# --- CELL 12 ---
model = RandomForestClassifier(n_jobs=-1, random_state=42)
parameters = {
    # 1. REMOVE 'auto'. In modern scikit-learn, 'auto' is deprecated or identical to 'sqrt'.
    'max_features': ['sqrt'], 
    
    # 2. DROP 1000 and 1500. Random Forest performance plateaus after 100-200 trees.
    # More trees only add time, not accuracy.
    'n_estimators': [100, 200], 
    
    # 3. KEEP None out for now. 'None' allows trees to grow infinitely, consuming massive RAM.
    'max_depth': [5, 10, 20], 
    
    'min_samples_leaf': [1, 2, 5],
    'min_samples_split': [5, 10],
    'bootstrap': [True]
}




# --- CELL 13 ---
grid_search = HalvingGridSearchCV(
    model, 
    parameters, 
    cv=5, 
    factor=3,        # Controls how many candidates are eliminated each round
    n_jobs=-1, 
    random_state=42
)
grid_search.fit(x_train, y_train)



# --- CELL 14 ---
grid_search.best_params_
rfc=RandomForestClassifier(max_features=grid_search.best_params_['max_features'],
                            n_estimators=grid_search.best_params_['n_estimators'],
                            max_depth=grid_search.best_params_['max_depth'],
                            min_samples_leaf=grid_search.best_params_['min_samples_leaf'],
                            min_samples_split=grid_search.best_params_['min_samples_split'],
                            bootstrap=grid_search.best_params_['bootstrap'])



# --- CELL 15 ---



