from fastapi import FastAPI, HTTPException, Request, UploadFile, File, Form
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from app.schemas import AnalyzeRequest, AnalyzeResponse
from app.inference import DATASET_CONFIGS, ModelRegistry
from app.agent import run_anomaly_agent

app = FastAPI(title="Anomaly-Agent | Explainable IoT/IIoT Security")
app.mount("/static", StaticFiles(directory="app/static"), name="static")
templates = Jinja2Templates(directory="app/templates")

registry = ModelRegistry()


@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    datasets_meta = [
        {
            "id": ds_id,
            "name": cfg["name"],
            "domain": cfg["domain"],
            "description": cfg["description"],
            "metrics": cfg["metrics"],
            "features": cfg["features"],
            "classes": cfg["classes"],
        }
        for ds_id, cfg in DATASET_CONFIGS.items()
    ]
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "datasets": datasets_meta}
    )


@app.get("/health")
async def health():
    return {"status": "ok", "datasets_loaded": list(DATASET_CONFIGS.keys())}


@app.get("/api/datasets/{dataset_id}")
async def get_dataset_details(dataset_id: str):
    if dataset_id not in DATASET_CONFIGS:
        raise HTTPException(status_code=404, detail="Unknown dataset")
    cfg = DATASET_CONFIGS[dataset_id]
    return {
        "id": dataset_id,
        "name": cfg["name"],
        "domain": cfg["domain"],
        "description": cfg["description"],
        "metrics": cfg["metrics"],
        "features": cfg["features"],
        "classes": cfg["classes"],
        "samples": registry.get_samples(dataset_id),
    }


@app.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze(payload: AnalyzeRequest):
    if payload.dataset not in DATASET_CONFIGS:
        raise HTTPException(status_code=404, detail="Unknown dataset")

    cfg = DATASET_CONFIGS[payload.dataset]
    features = dict(payload.features)
    if not features and payload.sample_id:
        for s in registry.get_samples(payload.dataset):
            if s["id"] == payload.sample_id:
                features = dict(s["features"])
                break

    votes, shap_items = registry.predict_and_explain(payload.dataset, features)
    agent_out = await run_anomaly_agent(
        dataset_id=payload.dataset,
        sensitivity_mode=payload.sensitivity_mode,
        votes=votes,
        shap_items=shap_items,
    )

    return AnalyzeResponse(
        dataset=payload.dataset,
        dataset_name=cfg["name"],
        prediction=agent_out["prediction"],
        attack_type=agent_out["attack_type"],
        confidence=agent_out["confidence"],
        sensitivity_mode=agent_out["sensitivity_mode"],
        classifier_votes=votes,
        shap_features=shap_items,
        retrieved_knowledge=agent_out["retrieved_knowledge"],
        memory_matches=agent_out["memory_matches"],
        reasoning_trace=agent_out["reasoning_trace"],
        explanation=agent_out["explanation"],
        final_json=agent_out["final_json"],
    )


@app.post("/api/upload-dataset")
async def upload_dataset(
    file: UploadFile = File(...),
    dataset: str = Form("edge_iiotset"),
    sensitivity_mode: str = Form("balanced"),
):
    if dataset not in DATASET_CONFIGS:
        raise HTTPException(status_code=404, detail="Unknown dataset")
    raw_bytes = await file.read()
    return registry.analyze_uploaded_dataset(
        dataset_id=dataset,
        filename=file.filename or "uploaded_traffic.csv",
        raw_bytes=raw_bytes,
        sensitivity_mode=sensitivity_mode,
    )
