import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense
import pickle
import re
import os

# Limit rows for faster training
NUM_ROWS_TO_USE = 500

def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text) # remove HTML tags
    text = re.sub(r'[^a-z\s]', '', text) # remove punctuation
    return text

def train():
    file_path = 'IMDB Dataset 2.csv'
    if not os.path.exists(file_path):
        print(f"Error: {file_path} not found.")
        return

    print("Loading data...")
    df = pd.read_csv(file_path, nrows=NUM_ROWS_TO_USE)
    
    print("Preprocessing data...")
    text_data = df['review'].apply(clean_text).tolist()
    
    # Combine all reviews into one large string
    corpus = " ".join(text_data)
    # Split into sentences or smaller chunks if necessary, but we'll use a sliding window of words
    words = corpus.split()
    
    # Limit to a smaller subset of words if it's too big, just for assignment demonstration
    MAX_WORDS = 20000
    if len(words) > MAX_WORDS:
        words = words[:MAX_WORDS]
        corpus = " ".join(words)

    tokenizer = Tokenizer()
    tokenizer.fit_on_texts([corpus])
    total_words = len(tokenizer.word_index) + 1

    # Create input sequences
    input_sequences = []
    # We will use previous 5 words to predict the next
    seq_length = 5
    tokens = tokenizer.texts_to_sequences([corpus])[0]
    
    for i in range(seq_length, len(tokens)):
        seq = tokens[i-seq_length:i+1]
        input_sequences.append(seq)
        
    input_sequences = np.array(input_sequences)
    
    # Create predictors and label
    X, y = input_sequences[:,:-1], input_sequences[:,-1]
    y = tf.keras.utils.to_categorical(y, num_classes=total_words)
    
    # Build LSTM model
    print("Building model...")
    model = Sequential()
    model.add(Embedding(total_words, 50, input_length=seq_length))
    model.add(LSTM(100))
    model.add(Dense(total_words, activation='softmax'))
    
    model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
    
    print("Training model...")
    model.fit(X, y, epochs=10, verbose=1, batch_size=64)
    
    # Save model and tokenizer
    print("Saving model and tokenizer...")
    model.save('lstm_next_word_model.h5')
    with open('tokenizer.pickle', 'wb') as handle:
        pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)
        
    print("Training complete! Model saved.")

if __name__ == "__main__":
    train()
