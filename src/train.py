# train.py
from data_preprocessing import load_and_split_data
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
import torch
import pandas as pd
import os

def main():
    data_path = os.path.join('data', 'Restaurant_Reviews.tsv')
    train_df, test_df = load_and_split_data(data_path)
    print('Train and test data loaded. Sample:')
    print(train_df.head())

    # Prepare for HuggingFace model training
    model_name = 'distilbert-base-uncased'
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Tokenize data
    def tokenize(batch):
        return tokenizer(batch['review'], padding=True, truncation=True, max_length=128)

    train_encodings = tokenizer(list(train_df['review']), truncation=True, padding=True, max_length=128)
    test_encodings = tokenizer(list(test_df['review']), truncation=True, padding=True, max_length=128)

    # Convert labels to ids
    label2id = {'negative': 0, 'positive': 1}
    train_labels = train_df['sentiment'].map(label2id).tolist()
    test_labels = test_df['sentiment'].map(label2id).tolist()

    import torch
    class ReviewDataset(torch.utils.data.Dataset):
        def __init__(self, encodings, labels):
            self.encodings = encodings
            self.labels = labels
        def __getitem__(self, idx):
            item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
            item['labels'] = torch.tensor(self.labels[idx])
            return item
        def __len__(self):
            return len(self.labels)

    train_dataset = ReviewDataset(train_encodings, train_labels)
    test_dataset = ReviewDataset(test_encodings, test_labels)

    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

    training_args = TrainingArguments(
        output_dir='./models',
        num_train_epochs=2,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        eval_strategy='epoch',
        save_strategy='epoch',
        logging_dir='./logs',
        logging_steps=10,
        load_best_model_at_end=True,
        metric_for_best_model='eval_loss',
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
    )

    trainer.train()
    print('Training complete. Model saved to ./models')

if __name__ == '__main__':
    main()
