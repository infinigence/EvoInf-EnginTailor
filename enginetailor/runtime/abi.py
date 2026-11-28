"""Versioned compatibility contract between an Engine Capsule and Runtime Host."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


class RuntimeABIError(ValueError):
    """A runtime ABI declaration is malformed or incompatible."""


@dataclass(frozen=True, order=True)
class RuntimeABI:
    """One semantic ABI version.

    Major versions are incompatible. A host can load a Capsule requiring the
    same major version and a minor version less than or equal to the host's.
    """

    name: str
    major: int
    minor: int

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise RuntimeABIError("runtime ABI name must be a non-empty string")
        if self.name != self.name.strip() or any(
            character in self.name for character in ("\x00", "\n", "\r")
        ):
            raise RuntimeABIError("runtime ABI name is not canonical")
        for field in ("major", "minor"):
            value = getattr(self, field)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise RuntimeABIError(f"runtime ABI {field} must be an integer >= 0")
        if self.major < 1:
            raise RuntimeABIError("runtime ABI major must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "major": self.major, "minor": self.minor}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> RuntimeABI:
        if not isinstance(value, Mapping):
            raise RuntimeABIError("runtime ABI must be an object")
        if set(value) != {"name", "major", "minor"}:
            raise RuntimeABIError("runtime ABI has an invalid schema")
        return cls(
            name=value["name"],
            major=value["major"],
            minor=value["minor"],
        )

    def supports(self, required: RuntimeABI) -> bool:
        """Return whether this host ABI can load ``required``."""
        if not isinstance(required, RuntimeABI):
            raise TypeError("required must be a RuntimeABI")
        return (
            self.name == required.name
            and self.major == required.major
            and self.minor >= required.minor
        )

    def require_supports(self, required: RuntimeABI) -> None:
        if not self.supports(required):
            raise RuntimeABIError(
                "runtime ABI is incompatible: "
                f"host={self.name}/{self.major}.{self.minor}, "
                f"required={required.name}/{required.major}.{required.minor}"
            )


CURRENT_RUNTIME_ABI = RuntimeABI(name="enginetailor.runtime", major=1, minor=8)
