from pydantic import BaseModel, Field


class LLMResult(BaseModel):

    content: str
    model: str
    finish_reason: str | None = None

    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)

    latency: float = Field(ge=0)

    @property
    def is_complete(self) -> bool:
        return self.finish_reason == "stop"
class EvaluationResult(BaseModel):
    objective_fulfillment: int = Field(ge=0, le=100)
    completeness: int = Field(ge=0, le=100)
    quality: int = Field(ge=0, le=100)
    practical_usefulness: int = Field(ge=0, le=100)
    gaps: list[str]
    recommendations: list[str]

    @property
    def overall_score(self) -> float:
        return (
            self.objective_fulfillment
            + self.completeness
            + self.quality
            + self.practical_usefulness
        ) / 4