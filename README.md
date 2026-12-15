# Anomaly-Agent: Explainable IoT/IIoT Edge Security (Render Deployment)

Implementation of **Anomaly-Agent** (*Autonomous LLM Agent: A Memory-Augmented, Edge-Optimized SHAP Explanations With Zero-Day Attack Resilience in IoT/Industrial IoT Networks*) supporting five benchmark datasets:

1. **Edge-IIoTset**
2. **CIC-IoT2023**
3. **ToN-IoT**
4. **BoT-IoT**
5. **MQTT-IoT-IDS2020**

## Project Structure

- `app/main.py` — FastAPI web server & REST endpoints
- `app/inference.py` — Lightweight Random Forest, SVM, and Naïve Bayes classifiers + TreeSHAP attribution
- `app/agent.py` — ReAct reasoning loop, sensitivity thresholds (`aggressive`, `balanced`, `conservative`), MITRE/CVE RAG lookup, and Long-Term Memory (LTM) retrieval
- `app/templates/index.html` & `app/static/app.js` — Interactive dashboard UI
- `training/train_real_datasets.py` — Offline script to swap in models trained on your full local CSV datasets

## Deploy to Render

1. Extract this ZIP and push the folder to a GitHub repository.
2. In Render, click **New + -> Web Service** and connect your repository.
3. Use these settings (or deploy via `render.yaml`):
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
4. *(Optional)* Add `LLM_API_KEY` (e.g., DeepSeek or OpenAI-compatible API key) under **Environment Variables** in Render. If omitted, the agent automatically uses its deterministic SHAP + RAG/LTM synthesis engine.
