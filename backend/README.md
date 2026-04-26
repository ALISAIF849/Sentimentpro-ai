# Backend (FastAPI)

## Run
1. Install dependencies from project root:
   - `pip install -r requirements.txt`
2. Start API server from project root:
   - `uvicorn backend.app:app --reload --port 8000`

## Endpoints
- `GET /health`
- `POST /predict`

### Example request
```json
{
  "review": "The food was fresh and service was excellent"
}
```
