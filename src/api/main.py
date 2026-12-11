from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, StrictInt, model_validator

from src.v2.scoring import bundle, score
from src.v2.common import NOTICE

app = FastAPI(title='Behavioural Loan Risk Research Demo', description=NOTICE)


class ScoreRequest(BaseModel):
    model_config = ConfigDict(extra='forbid')
    loan_id: StrictInt | None = None
    features: dict[str, Any] | None = None
    counterfactual: bool = False

    @model_validator(mode='after')
    def one_input(self):
        if (self.loan_id is None) == (self.features is None):
            raise ValueError('Provide exactly one of loan_id or features')
        return self


@app.get('/health')
def health():
    try:
        _, schema, borrowers, _ = bundle()
    except (OSError, ValueError) as exc:
        raise HTTPException(503, 'Demo model bundle is unavailable or incompatible') from exc
    return {'status': 'ok', 'borrowers': len(borrowers), 'model_id': schema['model_id'], 'notice': NOTICE}


@app.get('/schema')
def schema():
    _, metadata, _, _ = bundle()
    return {key: metadata[key] for key in ['raw_columns', 'numeric', 'categorical', 'bounds']}


@app.post('/score')
def score_borrower(request: ScoreRequest):
    try:
        return score(request.loan_id, request.features, request.counterfactual)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(503, 'Demo model bundle is unavailable') from exc
