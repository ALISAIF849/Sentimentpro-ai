import { useMemo, useState } from "react";
import { predictSentiment } from "./api";

const SAMPLE_REVIEWS = [
  "The sushi was incredibly fresh and beautifully presented.",
  "Service took forever and the food arrived cold.",
  "Great atmosphere, fair prices, and very friendly staff.",
];

function App() {
  const [review, setReview] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const confidencePercent = useMemo(() => {
    if (!result) return 0;
    return Math.round(result.confidence * 100);
  }, [result]);

  const handlePredict = async (event) => {
    event.preventDefault();
    setError("");

    const normalized = review.trim();
    if (!normalized) {
      setError("Please enter a review before predicting.");
      return;
    }

    try {
      setLoading(true);
      const prediction = await predictSentiment(normalized);
      setResult(prediction);
    } catch (err) {
      setError(err.message || "Something went wrong while predicting sentiment.");
      setResult(null);
    } finally {
      setLoading(false);
    }
  };

  const useSample = (text) => {
    setReview(text);
    setError("");
  };

  return (
    <div className="page-shell">
      <div className="decor-sphere decor-sphere-a" />
      <div className="decor-sphere decor-sphere-b" />
      <div className="decor-grid" />

      <main className="app-card">
        <header className="app-header">
          <p className="eyebrow">AI-Powered Review Intelligence</p>
          <h1>SentimentPro Review Studio</h1>
          <p className="subtext">
            Paste a customer review, run a prediction, and instantly understand emotional tone.
          </p>
        </header>

        <form className="review-form" onSubmit={handlePredict}>
          <label htmlFor="review-input">Customer Review</label>
          <textarea
            id="review-input"
            value={review}
            onChange={(e) => setReview(e.target.value)}
            placeholder="Example: The pasta was delicious, but the wait time was too long."
            rows={6}
          />

          <div className="actions-row">
            <button type="submit" disabled={loading}>
              {loading ? "Analyzing..." : "Analyze Sentiment"}
            </button>
          </div>

          <div className="sample-row">
            {SAMPLE_REVIEWS.map((sample) => (
              <button
                key={sample}
                type="button"
                className="sample-chip"
                onClick={() => useSample(sample)}
              >
                Use Sample
              </button>
            ))}
          </div>
        </form>

        {error ? <p className="error-box">{error}</p> : null}

        {result ? (
          <section className="result-card">
            <div className="sentiment-row">
              <span
                className={`sentiment-pill ${
                  result.sentiment === "positive" ? "positive" : "negative"
                }`}
              >
                {result.sentiment.toUpperCase()}
              </span>
              <p>Model: {result.model_path}</p>
            </div>

            <div className="confidence-wrap">
              <div className="confidence-labels">
                <span>Confidence</span>
                <span>{confidencePercent}%</span>
              </div>
              <div className="progress-track">
                <div
                  className="progress-fill"
                  style={{ width: `${confidencePercent}%` }}
                  aria-hidden="true"
                />
              </div>
            </div>
          </section>
        ) : null}
      </main>
    </div>
  );
}

export default App;
