# SentimentPro AI: Domain-Tuned Customer Sentiment Engine

SentimentPro AI is a full-stack sentiment analysis project for customer reviews. It uses a fine-tuned transformer model on restaurant reviews and adds a polished React frontend with a FastAPI backend so you can enter a review in the browser and immediately see the predicted sentiment.

## What This Project Does

You provide a customer review such as:

- "The food was great and the service was fast."
- "The waiter was rude and the meal was cold."

The system then:

1. Sends the review from the frontend to the backend API.
2. The backend loads the latest trained model checkpoint.
3. The model predicts whether the review is positive or negative.
4. The backend returns the sentiment and confidence score.
5. The frontend displays the result in a clean, easy-to-read card.

## Live User Flow

1. Open the frontend in your browser.
2. Paste or type a review.
3. Click Analyze Sentiment.
4. See the predicted label and confidence.

## Tech Stack

### Machine Learning
- Python
- HuggingFace Transformers
- PyTorch
- scikit-learn
- pandas

### Backend
- FastAPI
- Uvicorn
- CORS middleware for frontend communication

### Frontend
- React
- Vite
- Modern CSS with a light blue 3D-styled theme

## Project Structure

```text
sentimentpro-ai/
├── backend/
│   ├── app.py
│   └── README.md
├── data/
│   └── Restaurant_Reviews.tsv
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       ├── App.jsx
│       ├── api.js
│       ├── main.jsx
│       └── styles.css
├── models/
│   └── checkpoint-*/
├── notebooks/
├── src/
│   ├── data_preprocessing.py
│   ├── evaluate.py
│   ├── inference.py
│   ├── train.py
│   └── utils.py
├── requirements.txt
└── README.md
```

## Dataset

The included dataset is:

- `data/Restaurant_Reviews.tsv`

It contains two columns:

- `Review` - the review text
- `Liked` - numeric sentiment label
  - `1` = positive
  - `0` = negative

The preprocessing code converts those labels to:

- `positive`
- `negative`

## Model Pipeline

### Training
The training script at [src/train.py](src/train.py) does the following:

1. Loads `Restaurant_Reviews.tsv`.
2. Splits the data into train and test sets.
3. Tokenizes review text.
4. Fine-tunes `distilbert-base-uncased` for binary classification.
5. Saves checkpoints in `models/`.

### Inference
The CLI inference script at [src/inference.py](src/inference.py) lets you type a review in the terminal and get a prediction.

### API Serving
The backend at [backend/app.py](backend/app.py) exposes the trained model through HTTP endpoints so the frontend can call it.

## Backend API

### Health Check
`GET /health`

Example response:

```json
{
  "status": "ok",
  "model_path": "models/checkpoint-200"
}
```

### Predict Sentiment
`POST /predict`

Request body:

```json
{
  "review": "The food was amazing and the staff were friendly."
}
```

Example response:

```json
{
  "sentiment": "positive",
  "confidence": 0.97,
  "model_path": "models/checkpoint-200"
}
```

## Frontend UI Features

The React UI was designed to be visually clear and easy to use.

### Visual Theme
- Light blue color palette
- Layered 3D-style card design
- Soft shadows and depth effects
- Floating decorative spheres
- Responsive layout for desktop and mobile

### User Experience
- Large text area for review input
- One-click sentiment analysis
- Sample review chips for quick testing
- Clear sentiment badge and confidence bar
- Error message display for invalid input or API issues

## Setup Instructions

### 1. Install Python Dependencies
From the project root:

```bash
pip install -r requirements.txt
```

### 2. Train the Model
From the project root:

```bash
python src/train.py
```

Training saves checkpoints under `models/checkpoint-*`.

### 3. Start the Backend API
From the project root:

```bash
uvicorn backend.app:app --reload --port 8000
```

Useful backend URLs:

- `http://127.0.0.1:8000/health`
- `http://127.0.0.1:8000/docs`

### 4. Start the Frontend
Open a new terminal and run:

```bash
cd frontend
npm install
npm run dev
```

Then open the local URL shown by Vite, usually:

```text
http://127.0.0.1:5173
```

## How Frontend and Backend Connect

The frontend calls the backend from [frontend/src/api.js](frontend/src/api.js).

The request goes to:

```text
POST http://127.0.0.1:8000/predict
```

The backend:

1. Accepts the review text.
2. Tokenizes it using the HuggingFace tokenizer.
3. Runs inference on the loaded model.
4. Returns the sentiment label and confidence.

## Example Use Cases

- Restaurant review classification
- Customer support feedback analysis
- Product review sentiment scoring
- Feedback triage for business dashboards

## Troubleshooting

### Backend cannot find the model
Make sure you trained the model first and that the `models/` folder contains a checkpoint directory such as `checkpoint-200`.

### Frontend cannot connect to backend
Make sure the backend is running on port `8000` and the frontend is calling the correct API URL in [frontend/src/api.js](frontend/src/api.js).

### Prediction errors in the browser
Check the browser developer console and backend terminal. Most issues are usually caused by:

- backend not running
- model checkpoint missing
- Python dependency not installed

### React build or install issues
Run the following inside `frontend/`:

```bash
npm install
npm run build
```

## Requirements

- Python 3.8+
- Node.js 18+
- Internet access the first time you download the pretrained transformer model

## Key Files

- [src/train.py](src/train.py) - trains the sentiment model
- [src/inference.py](src/inference.py) - terminal-based prediction script
- [backend/app.py](backend/app.py) - FastAPI model API
- [frontend/src/App.jsx](frontend/src/App.jsx) - main frontend UI
- [frontend/src/styles.css](frontend/src/styles.css) - full visual styling
- [data/Restaurant_Reviews.tsv](data/Restaurant_Reviews.tsv) - training dataset

## Next Improvements You Can Add

- Save prediction history in the UI
- Add a CSV upload page for batch predictions
- Add charts for sentiment summaries
- Add authentication for multi-user dashboards
- Deploy frontend and backend to cloud hosting

## Notes

- The backend automatically loads the latest checkpoint from `models/checkpoint-*`.
- The frontend uses a fixed local backend URL during development.
- The current model is a binary classifier: positive or negative.

## License

Add your preferred license here if you plan to publish the project publicly.
