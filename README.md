# SentimentPro AI: Domain-Tuned Customer Sentiment Engine

A fine-tuned sentiment classifier for domain-specific customer reviews. Built with Python, HuggingFace Transformers, and Scikit-learn, with a React + FastAPI full-stack experience.

## Project Structure
- `data/` - Labeled customer review dataset (already includes `Restaurant_Reviews.tsv`).
- `notebooks/` - Jupyter notebooks for EDA and prototyping.
- `src/` - Model training, evaluation, and CLI inference scripts.
- `models/` - Saved model checkpoints after training.
- `backend/` - FastAPI API for serving sentiment predictions.
- `frontend/` - React app for the review input and sentiment dashboard.

## Run The Model Training
1. Install Python dependencies:
	- `pip install -r requirements.txt`
2. Train the model:
	- `python src/train.py`

## Run Backend API (FastAPI)
1. Start backend from project root:
	- `uvicorn backend.app:app --reload --port 8000`
2. Check health:
	- Open `http://127.0.0.1:8000/health`

## Run Frontend (React)
1. Open a new terminal:
	- `cd frontend`
2. Install dependencies:
	- `npm install`
3. Start development server:
	- `npm run dev`
4. Open URL shown in terminal (default: `http://127.0.0.1:5173`)

## How Frontend Connects To Model
- Frontend sends review text to: `POST http://127.0.0.1:8000/predict`
- Backend loads latest checkpoint from `models/checkpoint-*`
- Backend returns:
  - `sentiment` (positive or negative)
  - `confidence`
  - `model_path`

## Requirements
- Python 3.8+
- Node.js 18+
- See `requirements.txt` and `frontend/package.json` for packages.

## UI Theme
- Light-blue visual system
- 3D-style cards, button depth, soft spheres, and layered grid background
- Mobile-friendly responsive layout
