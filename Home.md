# One Class Convolutional Neural Network: Novelty Detection in Misinformation Tweets

The purpose of this research is to propose a method on 
effectively detecting misinformation shared on social media. 
Using One Class Convolutional Neural Network (OC-CNN), 
the hope is to detect these posts regardless of volume and ratio 
of reliable and unreliable posts. Others have run experiments 
prior, but I will be using an imbalance set of data to mimic a 
real case scenario. More specifically, I will be using tweets 
on the topic of COVID-19.

### Loading Packages
```python
import os
import sys
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
from nltk import word_tokenize, pos_tag
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet

#pre-processing of text
import string
import re
import nltk
from nltk.tokenize import TweetTokenizer, word_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords

import pandas as pd #to work with csv files
import matplotlib.pyplot as plt

from sklearn import svm
from sklearn.svm import OneClassSVM
import plotly
from plotly import graph_objs
from sklearn.datasets import make_classification
import pandas as pd
import numpy as np
from collections import Counter

import matplotlib.pyplot as plt
from sklearn.svm import OneClassSVM
from sklearn.metrics import classification_report

from gensim.models import Word2Vec, KeyedVectors
# Load vectors directly from the file
import gensim
import numpy as np
import matplotlib.pyplot as plt

import plotly
from plotly import graph_objs
```
## Cleaning text:

```python
def clean_text(str_list, lemmatize=True):
    clean_list = []

    for text in str_list:
        # Remove pound sign from hashtags
        text = re.sub(r'#', '', text)
        # Remove URLs
        text = re.sub(r"https?:\/\/t.co\/[A-Za-z0-9]*", '', text)

        words = word_tokenize(text)
        clean_words = []

        lemmatizer = WordNetLemmatizer()  # Move lemmatizer initialization outside the loop
        
        for word in words:
            # Drop words with fewer than 2 characters and drop any punctuation "words", this will also get rid of the emojis
            if len(word) > 1 and re.match(r'^\w+$', word):
                if lemmatize:
                    word = lemmatizer.lemmatize(word)  # Apply lemmatization
                clean_words.append(word)
        
        # Remove stop words
        stop_words = set(nltk.corpus.stopwords.words('english'))
        clean_words = [word for word in clean_words if word.lower() not in stop_words]
        
        clean_text = ' '.join(clean_words)
        clean_list.append(clean_text)
    
    return clean_list


```

## Importing Data and Applying Clean Text Function

*The data is available on the repository*

```python
test_tweets = pd.read_csv('COVID19_Dataset-text_labels_only.csv')


#Filter tweets for train data (false)
false_tweets = pd.read_csv('Train.csv')
# Filter rows where the 'Origin' column is equal to 'Twitter'
false_tweets.query("label == 0")
#Changing Label to 1 to make it more consistent with the other dataset
false_tweets.loc[false_tweets['label'] == 0, 'label'] = 1

# Display the head of the datasets
print("COVID-19 Dataset:")
print(test_tweets.head())
print("\nFake News Dataset (Twitter Origin):")
print(false_tweets.head())




#Clean data 
test_tweets['clean tweet'] = clean_text(test_tweets['Tweet'])
false_tweets['clean text'] = clean_text(false_tweets['text'])

#View Data set
test_tweets.head()
false_tweets.head()



```
![Clean Text](https://github.com/rchlrolle/Deep_Learning_Project/assets/155335768/c9700fac-42ae-4d55-96ae-460ff41fe8a1)



## Bar Graphs: Amount of Tweets in Each Set

```python
false = len(false_tweets[false_tweets['label']== 1])
dist = [
    graph_objs.Bar(
        x=["false tweets"],
        y=[false],
)]
plotly.offline.iplot({"data":dist, "layout":graph_objs.Layout(title="Amount of False Tweets in Training Set")})

```
![False Tweets in Training Set](https://github.com/rchlrolle/Deep_Learning_Project/assets/155335768/39662971-5983-4de0-8137-0ada638026dd)

```python
df = test_tweets
false = len(df[df["Is_Unreliable"] == 1])
true = len(df[df["Is_Unreliable"] == 0])
dist = [
    graph_objs.Bar(
        x=["false", "true"],
        y=[false, true],
)]
plotly.offline.iplot({"data":dist, "layout":graph_objs.Layout(title="Original: Sentiment type distribution in testing set")})
```
![Balanced Testing Dataset](https://github.com/rchlrolle/Deep_Learning_Project/assets/155335768/5ca82dae-4ce2-4d41-ac8e-2d2a8a415c1b)


## Creating an Imbalance Set

```python
def create_imbalance(df, removal_count=250):
    # Shuffle the DataFrame to ensure randomness
    df_shuffled = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Get the count of tweets labeled as false
    false_count = len(df_shuffled[df_shuffled['Is_Unreliable'] == 1])
    
    # Determine the number of false tweets to remove
    remove_false_count = min(removal_count, false_count)
    
    # Remove false tweets
    removed_count = 0
    indexes_to_remove = []
    for index, row in df_shuffled.iterrows():
        if row['Is_Unreliable'] == 1:
            indexes_to_remove.append(index)
            removed_count += 1
            if removed_count >= remove_false_count:
                break
    
    df_balanced = df_shuffled.drop(indexes_to_remove)
    
    return df_balanced

less_false_test_data = create_imbalance(test_tweets, removal_count=250)
```

#### After Applying Function

```python
df = less_false_test_data
false = len(df[df["Is_Unreliable"] == 1])
true = len(df[df["Is_Unreliable"] == 0])
dist = [
    graph_objs.Bar(
        x=["false", "true"],
        y=[false, true],
)]
plotly.offline.iplot({"data":dist, "layout":graph_objs.Layout(title="After: Sentiment type distribution in testing set")})


```
![Imbalance Testing Dataset](https://github.com/rchlrolle/Deep_Learning_Project/assets/155335768/99c1c6c2-44a4-4b95-a9f8-bb3dbc5aa1d6)

## Word Embedding

```python
# Load pre-trained Word2Vec model
word2vec_model = KeyedVectors.load_word2vec_format('GoogleNews-vectors-negative300.bin', binary=True)

def embedding_feats(list_of_lists):
    DIMENSION = 300
    zero_vector = np.zeros(DIMENSION)
    feats = []
    for tokens in list_of_lists:
        feat_for_this =  np.zeros(DIMENSION)
        count_for_this = 0
        for token in tokens:
            if token in word2vec_model:
                feat_for_this += word2vec_model[token]
                count_for_this +=1
        feats.append(feat_for_this/count_for_this)        
    return feats

train_feats = embedding_feats(false_tweets['clean text'])
test_feats = embedding_feats(less_false_test_data['clean tweet'])

# Convert to dense matrices
dense_train_X = np.array(train_feats)
dense_test_X = np.array(test_feats)

```

## Training CNN Model
```python

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from keras.models import Sequential
from keras.layers import Embedding, Conv1D, MaxPooling1D, GlobalMaxPooling1D, Dense, Dropout, Flatten, BatchNormalization
from keras.callbacks import EarlyStopping, ModelCheckpoint

# Define your data
X_train = dense_train_X
y_train = false_tweets['label']
X_test = dense_test_X
y_test = less_false_test_data['Is_Unreliable']

# Define embedding parameters
MAX_SEQUENCE_LENGTH = 100
MAX_NUM_WORDS = 5000
EMBEDDING_DIM = 300

# Define the embedding layer
embedding_layer = Embedding(input_dim=MAX_NUM_WORDS,
                            output_dim=EMBEDDING_DIM,
                            input_length=MAX_SEQUENCE_LENGTH,
                            trainable=False)

from sklearn.metrics import precision_score, recall_score
from keras.callbacks import EarlyStopping, ModelCheckpoint

# Define a 1D CNN model class for one-class classification
cnnmodel = Sequential()
cnnmodel.add(embedding_layer)
cnnmodel.add(Conv1D(filters=16, kernel_size=10, activation='relu'))
cnnmodel.add(Dropout(0.5))
cnnmodel.add(Flatten())
cnnmodel.add(Dense(1, activation='sigmoid'))  # Output layer with sigmoid activation for binary classification

# Compile the model
cnnmodel.compile(loss='binary_crossentropy',
                 optimizer='adam',
                 metrics=['accuracy'])

# Print model summary
cnnmodel.summary()

# Define callbacks
early_stopping = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
model_checkpoint = ModelCheckpoint('best_model.keras', monitor='val_loss', save_best_only=True)  # Changed filepath to .keras

# Train the model
history = cnnmodel.fit(X_train, y_train, epochs=20, validation_split=0.2,
                       callbacks=[early_stopping, model_checkpoint])

# Evaluate on test set
test_loss, test_acc = cnnmodel.evaluate(X_test, y_test)
print(f"Test accuracy with CNN: {test_acc:.3f}")
```

## Evaluation

```python
import numpy as np
from sklearn.metrics import classification_report


# Predict probabilities
y_pred = cnnmodel.predict(X_test)

# Convert probabilities to class labels
y_pred = np.argmax(y_pred, axis=1)

# Generate classification report
report = classification_report(y_test, y_pred)

# Print the report
print(report)

```

## Visualization

The model can overfitting. Unable to generalized to testing dataset. The One Class SVM seems to work better with this problem. [One SVM Research](https://github.com/rchlrolle/NLP_final_project/wiki/Misinformation-Detection-in-Twitter-Posts)



```python
from sklearn.decomposition import PCA

X = X_test

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)


df = pd.DataFrame({
    'Feature 1': X_pca[:, 0],  # the first feature of dense_test_X
    'Feature 2': X_pca[:, 1],  # the second feature of dense_test_X
    'Binary Label': y_test,
    'one_class_cnn_prediction': y_pred,
})

# Display the DataFrame
print(df)

#Visualize the actual and predicted anomalies
fig, (ax0, ax1)= plt.subplots(1,2, sharey=True, figsize=(20,6) )

#Ground truth 
ax0.set_title('Original')
ax0.scatter(df['Feature 1'], df['Feature 2'], c=df['Binary Label'], cmap='rainbow')


#One-Class SVM Predictions
ax1.set_title('One-Class CNN Predictions')
ax1.scatter(df['Feature 1'], df['Feature 2'], c=df['one_class_cnn_prediction'], cmap='rainbow')

```
![One-Class CNN Results](https://github.com/rchlrolle/Deep_Learning_Project/assets/155335768/a061291d-d01f-4f83-af5f-cc31c264ecc2)

