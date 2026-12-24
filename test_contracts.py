# %% Import dependencies

from contracts import EvaluationResult


# %% Create sample evaluation

result = EvaluationResult(
    objective_fulfillment=95,
    completeness=80,
    quality=90,
    practical_usefulness=85,
    gaps=["Missing links"],
    recommendations=["Add verified links"]
)


# %% Calculate overall score

print(result.overall_score)