# analyzer/ml_logic/predictor.py
import torch
import spacy
import nltk
import re
import string
import json
import os
from .model_definition import TextCNN
from nltk.corpus import stopwords

# --- 1. إعداد المسارات ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'cnn_model_weights.pth')
VOCAB_PATH = os.path.join(BASE_DIR, 'vocab.json')

# --- 2. تحميل الموارد ---
NLP_STOPWORDS = stopwords.words('english')
NLP_SPACY = spacy.load("en_core_web_sm")
with open(VOCAB_PATH, 'r', encoding='utf-8') as f:
    VOCAB = json.load(f)

# --- 3. إعداد النموذج ---
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
VOCAB_SIZE = len(VOCAB)
EMBED_DIM = 100
NUM_FILTERS = 100
FILTER_SIZES = [2, 3, 4]
OUTPUT_DIM = 1
DROPOUT = 0.5
MAX_LEN = 200

MODEL = TextCNN(VOCAB_SIZE, EMBED_DIM, NUM_FILTERS, FILTER_SIZES, OUTPUT_DIM, DROPOUT)
MODEL.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
MODEL.to(DEVICE)
MODEL.eval()

print("✅ Sentiment model loaded successfully.")

# --- 4. دوال المساعدة ---
def text_to_sequence(text, vocab, max_len):
    tokens = text.split()
    sequence = [vocab.get(word, vocab["<UNK>"]) for word in tokens if isinstance(vocab.get(word, vocab["<UNK>"]), int)]
    if len(sequence) < max_len:
        sequence.extend([vocab["<PAD>"]] * (max_len - len(sequence)))
    else:
        sequence = sequence[:max_len]
    return sequence

# --- 5. الدالة الرئيسية للتنبؤ ---
def predict_sentiment_local(sentence):
    MODEL.eval()
    sentence = re.sub(r'<[^<>]*>', '', sentence)
    sentence = re.sub(r'https ? ://\s+|www\.\s+', '', sentence)
    sentence = sentence.lower()
    sentence = re.sub('[{}]'.format(string.punctuation), '', sentence)
    sentence = ' '.join([word for word in sentence.split() if word not in NLP_STOPWORDS])

    doc = NLP_SPACY(sentence)
    sentence = " ".join([token.lemma_ for token in doc])

    sequence = text_to_sequence(sentence, VOCAB, MAX_LEN)
    tensor = torch.tensor(sequence, dtype=torch.long).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        prediction = MODEL(tensor)

    prob = torch.sigmoid(prediction).item()
    sentiment = "Positive" if prob > 0.5 else "Negative"
    confidence = prob if sentiment == "Positive" else (1 - prob)

    return sentiment, confidence