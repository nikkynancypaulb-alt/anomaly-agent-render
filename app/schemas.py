from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    dataset: str = Field(..., description="Dataset identifier")
    sensitivity_mode: str = Field("balanced", description="aggressive | balanced | conservative")
    sample_id: str | None = Field(None, description="Optional sample ID from preset samples")
    features: dict[str, float] = Field(default_factory=dict, description="Custom or edited traffic features")


class ShapContribution(BaseModel):
    feature: str
    value: float
    shap_value: float
    impact: str


class ReasoningStep(BaseModel):
    step: int
    phase: str
    detail: str


class AnalyzeResponse(BaseModel):
    dataset: str
    dataset_name: str
    prediction: str
    attack_type: str
    confidence: float
    sensitivity_mode: str
    classifier_votes: dict[str, dict[str, float | str]]
    shap_features: list[ShapContribution]
    retrieved_knowledge: list[dict[str, str]]
    memory_matches: list[dict[str, str | float]]
    reasoning_trace: list[ReasoningStep]
    explanation: str
    final_json: dict
