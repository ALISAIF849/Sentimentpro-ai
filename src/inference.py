# inference.py
# Placeholder for inference script

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import os


def predict_sentiment(review_text, model_path='models/checkpoint-200'):
    model_name = 'distilbert-base-uncased'
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    model.eval()
    inputs = tokenizer(review_text, return_tensors='pt', truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
        pred = torch.argmax(probs, dim=1).item()
        label_map = {0: 'negative', 1: 'positive'}
        return label_map[pred], float(probs[0][pred])

def main():
    review = input('Enter a customer review: ')
    sentiment, confidence = predict_sentiment(review)
    print(f'Sentiment: {sentiment} (confidence: {confidence:.2f})')

if __name__ == '__main__':
    main()
