from fastapi import FastAPI
from pydantic import BaseModel
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
import numpy as np
import re
import os

app = FastAPI(title="LSTM Next Word Predictor API")

# Global variables for model and tokenizer
model = None
tokenizer = None
seq_length = 5

def clean_text(text):
    text = text.lower()
    text = re.sub(r'<.*?>', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    return text

@app.on_event("startup")
def load_assets():
    global model, tokenizer
    model_path = 'lstm_next_word_model.h5'
    tokenizer_path = 'tokenizer.pickle'
    
    if os.path.exists(model_path) and os.path.exists(tokenizer_path):
        model = tf.keras.models.load_model(model_path)
        with open(tokenizer_path, 'rb') as handle:
            tokenizer = pickle.load(handle)
        print("Model and Tokenizer loaded successfully.")
    else:
        print("Warning: Model or Tokenizer not found. Please run train_lstm.py first.")

class PredictRequest(BaseModel):
    text: str

class PredictResponse(BaseModel):
    next_word: str
    confidence: float

@app.post("/predict", response_model=PredictResponse)
def predict_next_word(request: PredictRequest):
    if model is None or tokenizer is None:
        return {"error": "Model not loaded properly. Train the model first."}
    
    input_text = clean_text(request.text)
    token_list = tokenizer.texts_to_sequences([input_text])[0]
    
    if len(token_list) < seq_length:
        token_list = [0]*(seq_length - len(token_list)) + token_list
    else:
        token_list = token_list[-seq_length:]
        
    token_list = np.array([token_list])
    
    predicted_probs = model.predict(token_list, verbose=0)
    predicted_word_index = np.argmax(predicted_probs, axis=-1)[0]
    confidence = float(np.max(predicted_probs))
    
    next_word = ""
    for word, index in tokenizer.word_index.items():
        if index == predicted_word_index:
            next_word = word
            break
            
    return PredictResponse(next_word=next_word, confidence=confidence)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8081)
