"""Start with python -m uvicorn api:app --app-dir src from the repo root."""

import os
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

from inference import Engine, Settings
from tokenizer import ROOT


class Prompt(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    prompt: str = Field(min_length=1, max_length=1000)
    mode: Literal["greedy", "sample"] = "sample"
    temperature: float = Field(default=0.85, ge=0.1, le=2)
    top_k: int = Field(default=20, ge=1, le=100)
    top_p: float = Field(default=0.9, ge=0.05, le=1)
    seed: int = Field(default=42, ge=0, le=2_147_483_647)

    @field_validator("prompt")
    @classmethod
    def nonempty(cls, value):
        if not value.strip():
            raise ValueError("Enter a prompt.")
        return value

    def settings(self):
        return Settings(self.mode, self.temperature, self.top_k, self.top_p, self.seed)


class Step(Prompt):
    generated: list[int] = Field(default_factory=list, max_length=64)


class Generation(Prompt):
    max_new_tokens: int = Field(default=20, ge=1, le=64)


@asynccontextmanager
async def lifespan(app):
    app.state.engine = Engine(os.getenv("WORDGPT_CHECKPOINT"))
    yield


app = FastAPI(title="WordGPT", version="2.0", lifespan=lifespan)


@app.get("/api/info")
def info():
    return app.state.engine.info()


@app.post("/api/step")
def step(request: Step):
    """Predict one token and return the sampling distribution and attention window."""
    try:
        return app.state.engine.step(request.prompt, request.generated, request.settings())
    except ValueError as error:
        raise HTTPException(422, str(error)) from error


@app.post("/api/generate")
def generate(request: Generation):
    """Generate a complete continuation with reproducible sampling."""
    return app.state.engine.generate(request.prompt, request.settings(), request.max_new_tokens)


app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="playground")
