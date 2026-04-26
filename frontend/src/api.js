const API_BASE_URL = "http://127.0.0.1:8000";

export async function predictSentiment(review) {
  const response = await fetch(`${API_BASE_URL}/predict`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ review }),
  });

  if (!response.ok) {
    const data = await response.json().catch(() => ({}));
    throw new Error(data.detail || "Prediction failed. Please try again.");
  }

  return response.json();
}
