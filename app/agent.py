import os
import json
import httpx
from app.inference import DATASET_CONFIGS

with open("app/knowledge_base.json") as f:
    KNOWLEDGE_BASE = json.load(f)

with open("app/memory_store.json") as f:
    MEMORY_STORE = json.load(f)

SENSITIVITY_THRESHOLDS = {
    "aggressive": 0.35,    # High recall, flags subtle anomalies
    "balanced": 0.52,      # Balanced precision & recall
    "conservative": 0.72,  # Minimizes false alarms on constrained edge nodes
}


def retrieve_threat_knowledge(dataset_id: str, top_shap: list[dict], votes: dict) -> list[dict]:
    query_tokens = set(dataset_id.lower().split("_"))
    for item in top_shap[:4]:
        query_tokens.update(item["feature"].lower().split("_"))
    for v in votes.values():
        query_tokens.update(str(v["prediction"]).lower().replace("-", "_").split("_"))

    scored = []
    for entry in KNOWLEDGE_BASE:
        kw_set = set(k.lower() for k in entry["keywords"])
        overlap = len(query_tokens & kw_set)
        if overlap > 0:
            scored.append((overlap, entry))

    scored.sort(key=lambda x: x[0], reverse=True)
    results = [item[1] for item in scored[:2]]
    if not results:
        results = [KNOWLEDGE_BASE[0]]
    return [{"id": r["id"], "title": r["title"], "summary": r["summary"]} for r in results]


def retrieve_long_term_memory(dataset_id: str, top_shap: list[dict]) -> list[dict]:
    matches = []
    top_feat_names = {s["feature"].lower() for s in top_shap[:3]}
    for mem in MEMORY_STORE:
        recency_score = max(0.0, 1.0 - (mem["days_ago"] / 30.0))
        ds_bonus = 0.45 if mem["dataset"] == dataset_id else 0.10
        sig_tokens = set(mem["signature"].lower().replace("+", " ").split())
        sem_overlap = 0.25 if any(any(fn in tok for tok in sig_tokens) for fn in top_feat_names) else 0.05
        score = round(0.4 * recency_score + 0.6 * (ds_bonus + sem_overlap), 3)
        matches.append({
            "case_id": mem["case_id"],
            "attack_type": mem["attack_type"],
            "signature": mem["signature"],
            "resolution": mem["resolution"],
            "relevance_score": score
        })
    matches.sort(key=lambda x: x["relevance_score"], reverse=True)
    return matches[:2]


async def call_optional_llm(prompt_payload: dict) -> str | None:
    api_key = os.getenv("LLM_API_KEY", "").strip()
    if not api_key:
        return None
    api_url = os.getenv("LLM_API_URL", "https://api.deepseek.com/v1/chat/completions")
    model = os.getenv("LLM_MODEL", "deepseek-reasoner")

    system_msg = (
        "You are Anomaly-Agent, an explainable IoT/IIoT edge security agent. "
        "Synthesize classifier votes, SHAP values, MITRE/CVE threat intel, and LTM cases "
        "into a concise 2-3 sentence technical explanation."
    )
    try:
        async with httpx.AsyncClient(timeout=12.0) as client:
            resp = await client.post(
                api_url,
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": system_msg},
                        {"role": "user", "content": json.dumps(prompt_payload)}
                    ],
                    "temperature": 0.2,
                    "max_tokens": 220,
                },
            )
            if resp.status_code == 200:
                data = resp.json()
                return data["choices"][0]["message"]["content"].strip()
    except Exception:
        return None
    return None


async def run_anomaly_agent(
    dataset_id: str,
    sensitivity_mode: str,
    votes: dict[str, dict],
    shap_items: list[dict],
) -> dict:
    mode = sensitivity_mode.lower() if sensitivity_mode.lower() in SENSITIVITY_THRESHOLDS else "balanced"
    threshold = SENSITIVITY_THRESHOLDS[mode]
    cfg = DATASET_CONFIGS[dataset_id]

    # Weighted aggregation across RF (0.50), SVM (0.30), NB (0.20)
    weights = {"RandomForest": 0.50, "SVM": 0.30, "NaiveBayes": 0.20}
    malicious_score = sum(votes[m]["malicious_prob"] * weights[m] for m in weights)
    distinct_preds = {votes[m]["prediction"] for m in votes}
    conflict_detected = len(distinct_preds) > 1

    # Pick dominant attack label if malicious
    attack_candidates = [
        (votes[m]["confidence"], votes[m]["prediction"])
        for m in votes if votes[m]["prediction"] != "Benign"
    ]
    attack_candidates.sort(reverse=True)
    top_attack = attack_candidates[0][1] if attack_candidates else cfg["classes"][1]

    # Retrieve external threat intel & long-term memory
    kb_hits = retrieve_threat_knowledge(dataset_id, shap_items, votes)
    ltm_hits = retrieve_long_term_memory(dataset_id, shap_items)

    # Boost confidence slightly when conflict occurs and threat intel + LTM strongly corroborate
    effective_score = malicious_score
    if conflict_detected and malicious_score >= 0.38 and ltm_hits[0]["relevance_score"] >= 0.65:
        effective_score = min(0.98, malicious_score + 0.12)

    is_malicious = effective_score >= threshold
    verdict = "Malicious" if is_malicious else "Benign"
    final_attack = top_attack if is_malicious else "Benign"
    final_conf = round(effective_score if is_malicious else (1.0 - effective_score), 3)

    top_f1 = shap_items[0]
    top_f2 = shap_items[1] if len(shap_items) > 1 else shap_items[0]

    default_explanation = (
        f"In {mode} mode (threshold {threshold:.2f}), Anomaly-Agent classified the {cfg['name']} flow as "
        f"{verdict} ({final_attack}) with {final_conf:.1%} confidence. "
        f"Primary SHAP drivers: {top_f1['feature']}={top_f1['value']} (SHAP {top_f1['shap_value']:+.3f}) and "
        f"{top_f2['feature']}={top_f2['value']} (SHAP {top_f2['shap_value']:+.3f}), "
        f"cross-referenced with {kb_hits[0]['id']} and historical case {ltm_hits[0]['case_id']}."
    )

    llm_explanation = await call_optional_llm({
        "dataset": cfg["name"],
        "sensitivity_mode": mode,
        "verdict": verdict,
        "attack_type": final_attack,
        "confidence": final_conf,
        "classifier_votes": votes,
        "top_shap": shap_items[:3],
        "threat_intel": kb_hits[0],
        "memory_case": ltm_hits[0],
    })
    explanation = llm_explanation or default_explanation

    trace = [
        {
            "step": 1,
            "phase": "Observation",
            "detail": f"Initialized edge pipeline on {cfg['name']} under '{mode}' sensitivity (malicious threshold = {threshold:.2f})."
        },
        {
            "step": 2,
            "phase": "Action -> Classify",
            "detail": f"RF: {votes['RandomForest']['prediction']} ({votes['RandomForest']['confidence']}), "
                      f"SVM: {votes['SVM']['prediction']} ({votes['SVM']['confidence']}), "
                      f"NB: {votes['NaiveBayes']['prediction']} ({votes['NaiveBayes']['confidence']})."
        },
        {
            "step": 3,
            "phase": "Reasoning & RAG/LTM",
            "detail": (
                f"{'Classifier conflict detected; ' if conflict_detected else 'Ensemble consensus checked; '}"
                f"retrieved {kb_hits[0]['id']} ({kb_hits[0]['title']}) and LTM {ltm_hits[0]['case_id']} "
                f"(score {ltm_hits[0]['relevance_score']})."
            )
        },
        {
            "step": 4,
            "phase": "Action -> SHAP Explainer",
            "detail": f"Top drivers: {top_f1['feature']} ({top_f1['shap_value']:+.3f}), "
                      f"{top_f2['feature']} ({top_f2['shap_value']:+.3f})."
        },
        {
            "step": 5,
            "phase": "Termination",
            "detail": f"Final decision: {verdict} ({final_attack}) with confidence {final_conf:.3f}."
        }
    ]

    final_json = {
        "prediction": f"{verdict} ({final_attack})" if is_malicious else "Benign",
        "confidence": final_conf,
        "explanation": explanation,
        "sensitivity_mode": mode
    }

    return {
        "prediction": verdict,
        "attack_type": final_attack,
        "confidence": final_conf,
        "sensitivity_mode": mode,
        "retrieved_knowledge": kb_hits,
        "memory_matches": ltm_hits,
        "reasoning_trace": trace,
        "explanation": explanation,
        "final_json": final_json,
    }
