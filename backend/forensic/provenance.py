"""
TRUEPIXEL V2 — Cryptographic Provenance & Watermark Verification.

Uses the official `c2pa-python` library (built on Rust `c2pa-rs`) to perform
real Content Credentials manifest parsing and cryptographic validation when
installed. Falls back honestly to byte-marker scanning (clearly marked
unverified) if `c2pa-python` is unavailable.

SynthID: Explicitly reports unavailability because no official open offline
verification SDK/checkpoint exists for arbitrary third-party images.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

try:
    import c2pa
    HAS_C2PA = True
    C2PA_VERSION = getattr(c2pa, "__version__", "installed")
    C2PA_IMPORT_ERROR: str | None = None
except Exception as _c2pa_exc:
    c2pa = None  # type: ignore
    HAS_C2PA = False
    C2PA_VERSION = None
    C2PA_IMPORT_ERROR = f"{type(_c2pa_exc).__name__}: {str(_c2pa_exc)[:200]}"


def verify_synthid_availability() -> dict[str, Any]:
    """Honest SynthID verification status — never fabricated."""
    return {
        "provider": "Google DeepMind SynthID",
        "supported": False,
        "status": "unavailable",
        "message": "Verification unavailable for this content or provider.",
        "detail": (
            "Google DeepMind SynthID image/audio/video watermark verification is not publicly "
            "available as an open offline Python detector for arbitrary third-party uploads. "
            "TRUEPIXEL never simulates or fabricates SynthID results."
        ),
    }


def verify_c2pa_bytes(raw_bytes: bytes, file_suffix: str = ".jpg") -> dict[str, Any]:
    """
    Verify C2PA Content Credentials using official `c2pa-python` Reader.
    Returns truthful status:
      - 'valid_signed'       (manifest present & validation_status shows no errors)
      - 'invalid_signature'  (manifest present & validation errors detected)
      - 'manifest_untrusted' (manifest present, signature valid/present, signer not in trust list)
      - 'absent'             (no C2PA manifest found)
      - 'marker_present_unverified' (c2pa-python unavailable, raw byte marker found)
      - 'error'              (unexpected reader error)
    """
    lower_head = raw_bytes[:600_000].lower()
    has_marker = (b"c2pa" in lower_head) or (b"jumb" in lower_head and b"c2pa" in lower_head)

    if not HAS_C2PA:
        reason = C2PA_IMPORT_ERROR or "c2pa-python not installed"
        return {
            "library_available": False,
            "library_version": None,
            "c2pa_marker_detected": bool(has_marker),
            "c2pa_cryptographic_verification": f"unavailable ({reason[:120]})",
            "status": "marker_present_unverified" if has_marker else "absent",
            "active_manifest": None,
            "claim_generator": None,
            "signer": None,
            "validation_status": [],
            "validation_errors": [],
            "ingredients_count": 0,
            "assertions_labels": [],
            "explanation": (
                f"A C2PA/JUMBF byte marker was detected, but cryptographic signature validation is unavailable in this runtime ({reason})."
                if has_marker
                else "No C2PA Content Credentials marker detected. Missing provenance is normal on web, "
                     f"messaging, and screenshot images and does NOT prove manipulation or AI generation. (Note: c2pa-python runtime unavailable here: {reason}.)"
            ),
            "synthid": verify_synthid_availability(),
        }

    suffix = file_suffix if file_suffix.startswith(".") else f".{file_suffix}"
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = Path(tmp.name)

        # c2pa-python API (v0.6+ / v0.20+): Reader(path) or Reader.from_file(...)
        store_json: str | None = None
        if hasattr(c2pa, "Reader"):
            with c2pa.Reader(str(tmp_path)) as reader:
                store_json = reader.json()
        elif hasattr(c2pa, "read_file"):
            store_json = c2pa.read_file(str(tmp_path))

        if not store_json:
            return {
                "library_available": True,
                "library_version": C2PA_VERSION,
                "c2pa_marker_detected": bool(has_marker),
                "c2pa_cryptographic_verification": "checked_no_manifest",
                "status": "absent",
                "active_manifest": None,
                "claim_generator": None,
                "signer": None,
                "validation_status": [],
                "validation_errors": [],
                "ingredients_count": 0,
                "assertions_labels": [],
                "explanation": (
                    "C2PA cryptographic reader inspected the file and found no valid manifest store. "
                    "Absence of Content Credentials does NOT establish manipulation or AI origin."
                ),
                "synthid": verify_synthid_availability(),
            }

        store = json.loads(store_json) if isinstance(store_json, str) else store_json
        active_id = store.get("active_manifest")
        manifests = store.get("manifests") or {}
        active = manifests.get(active_id, {}) if active_id else {}
        val_status = store.get("validation_status") or active.get("validation_status") or []
        val_state = str(store.get("validation_state") or "").lower()

        error_codes = []
        trust_warnings = []
        for entry in val_status:
            code = str(entry.get("code", ""))
            explanation = str(entry.get("explanation", ""))
            cl = code.lower()
            if any(k in cl for k in ("mismatch", "invalid", "corrupt", "tamper", "expired", "revoked")):
                error_codes.append({"code": code, "explanation": explanation})
            elif "untrusted" in cl or "trust" in cl:
                trust_warnings.append({"code": code, "explanation": explanation})

        sig_info = active.get("signature_info") or {}
        signer = sig_info.get("issuer") or sig_info.get("common_name") or None
        claim_gen = active.get("claim_generator") or None
        if not claim_gen and isinstance(active.get("claim_generator_info"), list) and active["claim_generator_info"]:
            claim_gen = active["claim_generator_info"][0].get("name")
        assertions = [a.get("label") for a in (active.get("assertions") or []) if a.get("label")]
        ingredients = active.get("ingredients") or []

        if error_codes:
            status = "invalid_signature"
            explanation = (
                f"C2PA manifest found ({claim_gen or 'unknown generator'}), but cryptographic "
                f"validation FAILED ({len(error_codes)} error(s): {error_codes[0]['code']}). "
                "The file or manifest may have been modified after signing."
            )
        elif trust_warnings or val_state == "valid":
            if trust_warnings and val_state != "trusted":
                status = "manifest_untrusted"
                explanation = (
                    f"C2PA manifest signature parsed ({claim_gen or 'unknown generator'}), "
                    "but the signing certificate is NOT in the default trusted CA list. "
                    "Verify the signer identity independently."
                )
            else:
                status = "valid_signed"
                explanation = (
                    f"C2PA Content Credentials cryptographically verified via c2pa-python. "
                    f"Claim generator: {claim_gen or 'unspecified'}; Signer: {signer or 'unspecified'}."
                )
        elif active_id:
            status = "manifest_untrusted" if not signer else "valid_signed"
            explanation = (
                f"C2PA manifest extracted ({claim_gen or 'unknown generator'}). "
                "No validation errors were returned by c2pa-python."
            )
        else:
            status = "absent"
            explanation = "C2PA container parsed with no active manifest."

        return {
            "library_available": True,
            "library_version": C2PA_VERSION,
            "c2pa_marker_detected": True,
            "c2pa_cryptographic_verification": f"c2pa_python_{C2PA_VERSION}",
            "validation_state": val_state or None,
            "status": status,
            "active_manifest": active_id,
            "claim_generator": claim_gen,
            "signer": signer,
            "validation_status": val_status[:20],
            "validation_errors": error_codes,
            "trust_warnings": trust_warnings,
            "ingredients_count": len(ingredients),
            "assertions_labels": assertions[:20],
            "explanation": explanation,
            "synthid": verify_synthid_availability(),
        }
    except Exception as exc:
        msg = str(exc)
        low = msg.lower()
        if "no jumbf" in low or "manifest not found" in low or "c2pa data" in low or "no claim" in low or "not found" in low:
            return {
                "library_available": True,
                "library_version": C2PA_VERSION,
                "c2pa_marker_detected": bool(has_marker),
                "c2pa_cryptographic_verification": f"c2pa_python_{C2PA_VERSION}",
                "status": "absent",
                "active_manifest": None,
                "claim_generator": None,
                "signer": None,
                "validation_status": [],
                "validation_errors": [],
                "ingredients_count": 0,
                "assertions_labels": [],
                "explanation": (
                    "Official c2pa-python reader checked the file and confirmed no C2PA Content Credentials "
                    "manifest is embedded. Missing credentials are common and do NOT establish manipulation."
                ),
                "synthid": verify_synthid_availability(),
            }
        return {
            "library_available": True,
            "library_version": C2PA_VERSION,
            "c2pa_marker_detected": bool(has_marker),
            "c2pa_cryptographic_verification": f"c2pa_python_{C2PA_VERSION}",
            "status": "error",
            "active_manifest": None,
            "claim_generator": None,
            "signer": None,
            "validation_status": [],
            "validation_errors": [{"code": "reader_error", "explanation": msg[:240]}],
            "ingredients_count": 0,
            "assertions_labels": [],
            "explanation": f"c2pa-python encountered an error while inspecting this file: {msg[:200]}",
            "synthid": verify_synthid_availability(),
        }
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass
