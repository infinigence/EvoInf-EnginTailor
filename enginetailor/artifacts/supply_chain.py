"""Signed, reproducible supply-chain statements for Engine Capsules."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from cryptography.hazmat.primitives.asymmetric.ed25519 import (
        Ed25519PrivateKey,
        Ed25519PublicKey,
    )

from .capsule import CapsuleContractError, CapsuleDescriptor, _digest, _text

_OCI_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")


class SupplyChainError(CapsuleContractError):
    pass


class SignatureVerificationError(SupplyChainError):
    pass


def _canonical_json(value: object) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf-8")


@dataclass(frozen=True)
class WheelRecord:
    filename: str
    sha256: str
    size: int

    def __post_init__(self) -> None:
        _text(self.filename, "wheel filename")
        if Path(self.filename).name != self.filename or not self.filename.endswith(
            ".whl"
        ):
            raise SupplyChainError("wheel filename must be a basename ending in .whl")
        _digest(self.sha256, "wheel sha256")
        if (
            isinstance(self.size, bool)
            or not isinstance(self.size, int)
            or self.size < 1
        ):
            raise SupplyChainError("wheel size must be an integer >= 1")

    def to_dict(self) -> dict[str, Any]:
        return {"filename": self.filename, "sha256": self.sha256, "size": self.size}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> WheelRecord:
        if not isinstance(value, Mapping) or set(value) != {
            "filename",
            "sha256",
            "size",
        }:
            raise SupplyChainError("wheel record has an invalid schema")
        return cls(value["filename"], value["sha256"], value["size"])


@dataclass(frozen=True)
class WheelhouseLock:
    records: tuple[WheelRecord, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.records, tuple) or any(
            not isinstance(record, WheelRecord) for record in self.records
        ):
            raise SupplyChainError("wheelhouse records must be a tuple")
        filenames = tuple(record.filename for record in self.records)
        if filenames != tuple(sorted(set(filenames))):
            raise SupplyChainError("wheelhouse records must be sorted and unique")

    @classmethod
    def from_directory(cls, root: str | Path) -> WheelhouseLock:
        path = Path(root)
        if not path.is_absolute() or not path.is_dir():
            raise SupplyChainError("wheelhouse root must be an absolute directory")
        records = []
        for wheel in sorted(path.iterdir(), key=lambda item: item.name):
            if (
                wheel.is_symlink()
                or not wheel.is_file()
                or not wheel.name.endswith(".whl")
            ):
                raise SupplyChainError("wheelhouse entries must be regular .whl files")
            data = wheel.read_bytes()
            records.append(
                WheelRecord(
                    filename=wheel.name,
                    sha256=hashlib.sha256(data).hexdigest(),
                    size=len(data),
                )
            )
        return cls(tuple(records))

    def verify(self, root: str | Path) -> None:
        observed = WheelhouseLock.from_directory(root)
        if observed != self:
            raise SupplyChainError("wheelhouse differs from its hash lock")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "kind": "enginetailor.wheelhouse-lock",
            "records": [record.to_dict() for record in self.records],
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> WheelhouseLock:
        if not isinstance(value, Mapping) or set(value) != {
            "schema_version",
            "kind",
            "records",
        }:
            raise SupplyChainError("wheelhouse lock has an invalid schema")
        if (
            value["schema_version"] != 1
            or value["kind"] != "enginetailor.wheelhouse-lock"
            or not isinstance(value["records"], list)
        ):
            raise SupplyChainError("unsupported wheelhouse lock")
        return cls(tuple(WheelRecord.from_dict(item) for item in value["records"]))


@dataclass(frozen=True)
class SupplyChainProvenance:
    package_index_url: str
    base_image: str
    image_reference: str
    platform: str

    def __post_init__(self) -> None:
        parsed = urlsplit(self.package_index_url)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise SupplyChainError("package_index_url must be credential-free HTTPS")
        for name in ("base_image", "image_reference", "platform"):
            _text(getattr(self, name), name)
        base_name, separator, base_digest = self.base_image.rpartition("@")
        if (
            not separator
            or not base_name
            or not _OCI_DIGEST.fullmatch(base_digest)
            or "://" in base_name
            or "@" in base_name
            or any(character in base_name for character in "?#")
            or any(character.isspace() for character in base_name)
        ):
            raise SupplyChainError(
                "base_image must be a credential-free image reference pinned by digest"
            )
        if (
            "://" in self.image_reference
            or "@" in self.image_reference
            or any(character.isspace() for character in self.image_reference)
            or any(character in self.image_reference for character in "?#")
        ):
            raise SupplyChainError("image_reference is not a canonical push reference")
        if re.fullmatch(r"linux/[a-z0-9][a-z0-9_.-]*", self.platform) is None:
            raise SupplyChainError("platform must be a canonical linux OCI platform")

    def to_dict(self) -> dict[str, str]:
        return {
            "package_index_url": self.package_index_url,
            "base_image": self.base_image,
            "image_reference": self.image_reference,
            "platform": self.platform,
        }

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> SupplyChainProvenance:
        expected = {
            "package_index_url",
            "base_image",
            "image_reference",
            "platform",
        }
        if not isinstance(value, Mapping) or set(value) != expected:
            raise SupplyChainError("supply-chain provenance has an invalid schema")
        return cls(**{name: value[name] for name in expected})


@dataclass(frozen=True)
class SupplyChainStatement:
    descriptor: CapsuleDescriptor
    wheelhouse: WheelhouseLock
    oci_digest: str
    provenance: SupplyChainProvenance | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.descriptor, CapsuleDescriptor):
            raise SupplyChainError("descriptor must be a CapsuleDescriptor")
        if not isinstance(self.wheelhouse, WheelhouseLock):
            raise SupplyChainError("wheelhouse must be a WheelhouseLock")
        if not isinstance(self.oci_digest, str) or not _OCI_DIGEST.fullmatch(
            self.oci_digest
        ):
            raise SupplyChainError("oci_digest must be a sha256 OCI digest")
        if self.provenance is not None and not isinstance(
            self.provenance, SupplyChainProvenance
        ):
            raise SupplyChainError("provenance must be a SupplyChainProvenance or null")

    def to_dict(self) -> dict[str, Any]:
        value = {
            "schema_version": 2 if self.provenance is not None else 1,
            "kind": "enginetailor.engine-supply-chain-statement",
            "descriptor": self.descriptor.to_dict(),
            "wheelhouse": self.wheelhouse.to_dict(),
            "oci_digest": self.oci_digest,
        }
        if self.provenance is not None:
            value["provenance"] = self.provenance.to_dict()
        return value

    def canonical_bytes(self) -> bytes:
        return _canonical_json(self.to_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> SupplyChainStatement:
        if not isinstance(value, Mapping):
            raise SupplyChainError("supply-chain statement has an invalid schema")
        schema_version = value.get("schema_version")
        expected = {
            "schema_version",
            "kind",
            "descriptor",
            "wheelhouse",
            "oci_digest",
        }
        if schema_version == 2:
            expected.add("provenance")
        if set(value) != expected:
            raise SupplyChainError("supply-chain statement has an invalid schema")
        if (
            schema_version not in {1, 2}
            or value["kind"] != "enginetailor.engine-supply-chain-statement"
        ):
            raise SupplyChainError("unsupported supply-chain statement")
        return cls(
            CapsuleDescriptor.from_dict(value["descriptor"]),
            WheelhouseLock.from_dict(value["wheelhouse"]),
            value["oci_digest"],
            (
                SupplyChainProvenance.from_dict(value["provenance"])
                if schema_version == 2
                else None
            ),
        )


@dataclass(frozen=True)
class SignedSupplyChainStatement:
    statement: SupplyChainStatement
    key_id: str
    signature: str

    def __post_init__(self) -> None:
        if not isinstance(self.statement, SupplyChainStatement):
            raise SupplyChainError("statement must be a SupplyChainStatement")
        _text(self.key_id, "signature key_id")
        if not isinstance(self.signature, str):
            raise SupplyChainError("signature must be base64 text")
        try:
            decoded = base64.b64decode(self.signature, validate=True)
        except ValueError as exc:
            raise SupplyChainError("signature must be canonical base64") from exc
        if len(decoded) != 64 or base64.b64encode(decoded).decode() != self.signature:
            raise SupplyChainError("signature must be a canonical Ed25519 signature")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 1,
            "kind": "enginetailor.signed-engine-supply-chain-statement",
            "algorithm": "ed25519",
            "key_id": self.key_id,
            "statement": self.statement.to_dict(),
            "signature": self.signature,
        }

    def to_json_bytes(self) -> bytes:
        return _canonical_json(self.to_dict())

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> SignedSupplyChainStatement:
        expected = {
            "schema_version",
            "kind",
            "algorithm",
            "key_id",
            "statement",
            "signature",
        }
        if not isinstance(value, Mapping) or set(value) != expected:
            raise SupplyChainError("signed statement has an invalid schema")
        if (
            value["schema_version"] != 1
            or value["kind"] != "enginetailor.signed-engine-supply-chain-statement"
            or value["algorithm"] != "ed25519"
        ):
            raise SupplyChainError("unsupported signed statement")
        return cls(
            SupplyChainStatement.from_dict(value["statement"]),
            value["key_id"],
            value["signature"],
        )

    @classmethod
    def from_json_bytes(cls, value: bytes) -> SignedSupplyChainStatement:
        if not isinstance(value, bytes):
            raise TypeError("signed statement JSON must be bytes")
        try:
            parsed = json.loads(value)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SupplyChainError("signed statement JSON is invalid") from exc
        signed = cls.from_dict(parsed)
        if value != signed.to_json_bytes():
            raise SupplyChainError("signed statement JSON is not canonical")
        return signed


def sign_supply_chain_statement(
    statement: SupplyChainStatement,
    *,
    key_id: str,
    private_key: Ed25519PrivateKey,
) -> SignedSupplyChainStatement:
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PrivateKey as PrivateKeyType,
        )
    except ImportError as exc:
        raise SupplyChainError(
            "Ed25519 signing requires the optional cryptography package"
        ) from exc
    if not isinstance(statement, SupplyChainStatement):
        raise TypeError("statement must be a SupplyChainStatement")
    if not isinstance(private_key, PrivateKeyType):
        raise TypeError("private_key must be an Ed25519PrivateKey")
    signature = private_key.sign(statement.canonical_bytes())
    return SignedSupplyChainStatement(
        statement,
        key_id,
        base64.b64encode(signature).decode("ascii"),
    )


def verify_supply_chain_statement(
    signed: SignedSupplyChainStatement,
    trust_store: Mapping[str, Ed25519PublicKey],
) -> SupplyChainStatement:
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PublicKey as PublicKeyType,
        )
    except ImportError as exc:
        raise SignatureVerificationError(
            "Ed25519 verification requires the optional cryptography package"
        ) from exc
    if not isinstance(signed, SignedSupplyChainStatement):
        raise TypeError("signed must be a SignedSupplyChainStatement")
    if not isinstance(trust_store, Mapping):
        raise TypeError("trust_store must be a mapping")
    key = trust_store.get(signed.key_id)
    if not isinstance(key, PublicKeyType):
        raise SignatureVerificationError("signature key is not trusted")
    try:
        key.verify(
            base64.b64decode(signed.signature),
            signed.statement.canonical_bytes(),
        )
    except InvalidSignature as exc:
        raise SignatureVerificationError("supply-chain signature is invalid") from exc
    return signed.statement
