"""Explicit lazy model availability registry."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from f1_strategy.models.demo import DemoPredictor


class ModelUnavailableError(LookupError):
    """Raised rather than silently selecting a different model."""


@dataclass(frozen=True)
class ModelEntry:
    name: str
    framework: str
    version: str
    available: bool
    reason: str | None = None


class ModelRegistry:
    def __init__(self) -> None:
        self._models: dict[str, Any] = {}
        self._entries: dict[str, ModelEntry] = {}

    @classmethod
    def with_demo(cls) -> ModelRegistry:
        registry = cls()
        registry.register(DemoPredictor(), framework="numpy")
        for name, framework in (
            ("keras-lstm", "keras"),
            ("pytorch-transformer", "pytorch"),
            ("tensorflow-tcn", "tensorflow"),
        ):
            registry._entries[name] = ModelEntry(
                name, framework, "not-trained", False, "Train this model to make it available."
            )
        registry._entries["hist-gradient-boosting-baseline"] = ModelEntry(
            "hist-gradient-boosting-baseline",
            "scikit-learn",
            "1.1.0",
            False,
            "Failed the real-data pace promotion gate; inspect historical evidence.",
        )
        return registry

    def register(self, model: Any, *, framework: str) -> None:
        self._models[model.model_name] = model
        self._entries[model.model_name] = ModelEntry(
            model.model_name, framework, model.model_version, True
        )

    def get(self, name: str) -> Any:
        if name not in self._models:
            reason = self._entries.get(name)
            detail = reason.reason if reason else "unknown model name"
            raise ModelUnavailableError(f"model '{name}' is unavailable: {detail}")
        return self._models[name]

    def entries(self) -> tuple[ModelEntry, ...]:
        return tuple(self._entries[name] for name in sorted(self._entries))
