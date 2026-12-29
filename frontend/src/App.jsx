import { useEffect, useState } from "react";
import "./App.css";

const API_URL = "http://127.0.0.1:8000";

const initialForm = {
  trip_distance: "3.5",
  duration_minutes: "15",
  passenger_count: "1",
  pickup_hour: "14",
  pickup_day_of_week: "2",
  PULocationID: "161",
  DOLocationID: "236",
  VendorID: "2",
};

function App() {
  const [form, setForm] = useState(initialForm);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [apiStatus, setApiStatus] = useState("checking");

  useEffect(() => {
    fetch(`${API_URL}/health`)
      .then((response) => {
        if (!response.ok) throw new Error();
        return response.json();
      })
      .then(() => setApiStatus("online"))
      .catch(() => setApiStatus("offline"));
  }, []);

  const handleChange = (event) => {
    setForm({
      ...form,
      [event.target.name]: event.target.value,
    });
  };

  const handleSubmit = async (event) => {
    event.preventDefault();

    setLoading(true);
    setError("");
    setResult(null);

    const payload = {
      trip_distance: Number(form.trip_distance),
      duration_minutes: Number(form.duration_minutes),
      passenger_count: Number(form.passenger_count),
      pickup_hour: Number(form.pickup_hour),
      pickup_day_of_week: Number(form.pickup_day_of_week),
      PULocationID: Number(form.PULocationID),
      DOLocationID: Number(form.DOLocationID),
      VendorID: Number(form.VendorID),
    };

    try {
      const response = await fetch(`${API_URL}/predict`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify(payload),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Prediction failed.");
      }

      setResult(data);
    } catch (err) {
      setError(err.message || "Impossible de contacter l'API.");
    } finally {
      setLoading(false);
    }
  };

  const fields = [
    {
      name: "trip_distance",
      label: "Distance du trajet",
      unit: "miles",
      step: "0.1",
      min: "0",
    },
    {
      name: "duration_minutes",
      label: "Durée du trajet",
      unit: "minutes",
      step: "0.1",
      min: "0",
    },
    {
      name: "passenger_count",
      label: "Nombre de passagers",
      unit: "passagers",
      step: "1",
      min: "0",
    },
    {
      name: "pickup_hour",
      label: "Heure de départ",
      unit: "0–23",
      step: "1",
      min: "0",
      max: "23",
    },
    {
      name: "pickup_day_of_week",
      label: "Jour de la semaine",
      unit: "0–6",
      step: "1",
      min: "0",
      max: "6",
    },
    {
      name: "PULocationID",
      label: "Pickup Location ID",
      unit: "ID",
      step: "1",
      min: "0",
    },
    {
      name: "DOLocationID",
      label: "Dropoff Location ID",
      unit: "ID",
      step: "1",
      min: "0",
    },
    {
      name: "VendorID",
      label: "Vendor ID",
      unit: "ID",
      step: "1",
      min: "0",
    },
  ];

  return (
    <div className="app">
      <header className="navbar">
        <a className="brand" href="#">
          <span className="brand-icon">T</span>
          <span>Taxi<span className="brand-accent">Predict</span></span>
        </a>

        <div className="api-status">
          <span className={`status-dot ${apiStatus}`} />
          API {apiStatus === "online" ? "Connectée" :
            apiStatus === "offline" ? "Hors ligne" : "Connexion..."}
        </div>
      </header>

      <main>
        <section className="hero">
          <div className="eyebrow">
            <span className="eyebrow-line" />
            MACHINE LEARNING · NYC TAXI
          </div>

          <h1>
            Estimez votre course
            <br />
            <span>en quelques secondes.</span>
          </h1>

          <p className="hero-description">
            Entrez les informations de votre trajet et notre modèle
            d'intelligence artificielle estimera votre tarif.
          </p>
        </section>

        <section className="content-grid">
          <div className="form-card">
            <div className="card-heading">
              <div>
                <span className="section-number">01 / INFORMATIONS</span>
                <h2>Détails du trajet</h2>
              </div>
              <span className="taxi-icon">↗</span>
            </div>

            <form onSubmit={handleSubmit}>
              <div className="fields-grid">
                {fields.map((field) => (
                  <div className="field" key={field.name}>
                    <label htmlFor={field.name}>{field.label}</label>
                    <div className="input-wrapper">
                      <input
                        id={field.name}
                        name={field.name}
                        type="number"
                        value={form[field.name]}
                        onChange={handleChange}
                        min={field.min}
                        max={field.max}
                        step={field.step}
                        required
                      />
                      <span className="input-unit">{field.unit}</span>
                    </div>
                  </div>
                ))}
              </div>

              <button
                className="predict-button"
                type="submit"
                disabled={loading || apiStatus !== "online"}
              >
                {loading ? "Calcul en cours..." : "Estimer le tarif"}
                {!loading && <span>→</span>}
              </button>

              {error && <p className="error-message">{error}</p>}
            </form>
          </div>

          <aside className="result-card">
            <span className="section-number">02 / RÉSULTAT</span>

            <div className="result-content">
              <div className="result-symbol">$</div>
              <h2>Votre tarif estimé</h2>

              {result ? (
                <>
                  <div className="fare">
                    {result.predicted_fare.toFixed(2)}
                    <span> USD</span>
                  </div>
                  <p className="result-caption">
                    Estimation calculée par le modèle ML.
                  </p>
                </>
              ) : (
                <>
                  <div className="fare placeholder">--.--</div>
                  <p className="result-caption">
                    Votre estimation apparaîtra ici après la prédiction.
                  </p>
                </>
              )}
            </div>

            <div className="model-info">
              <div className="model-info-heading">
                <span className="model-indicator" />
                MODÈLE EN PRODUCTION
              </div>

              <div className="model-row">
                <span>Nom</span>
                <strong>NYC Taxi Predictor</strong>
              </div>

              <div className="model-row">
                <span>Alias MLflow</span>
                <strong>champion</strong>
              </div>

              <div className="model-row">
                <span>Version utilisée</span>
                <strong>
                  {result ? `v${result.model_version}` : "En attente"}
                </strong>
              </div>
            </div>
          </aside>
        </section>

        <footer>
          <span>EVENT-DRIVEN MLOPS PROJECT</span>
          <span>POWERED BY FASTAPI · REACT · MLFLOW</span>
        </footer>
      </main>
    </div>
  );
}

export default App;