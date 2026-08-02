"""Incremental FHIR R4 REST client.

Polls a FHIR server for Patient, Encounter, and Observation resources using
_lastUpdated watermarks, validates payloads with fhir.resources, and yields
raw resource dicts for downstream normalization.
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

import requests

try:
    from fhir.resources.patient import Patient
    from fhir.resources.encounter import Encounter
    from fhir.resources.observation import Observation
    HAVE_FHIR = True
except ImportError:  # allow running without fhir.resources installed
    HAVE_FHIR = False

logger = logging.getLogger(__name__)

RESOURCE_MODELS = {"Patient": "Patient", "Encounter": "Encounter", "Observation": "Observation"}


class FHIRClient:
    """Paginated, watermark-based FHIR R4 poller."""

    def __init__(self, base_url: str, token: Optional[str] = None,
                 state_dir: str = ".fhir_state", page_size: int = 100,
                 timeout: int = 30, max_retries: int = 3):
        self.base_url = base_url.rstrip("/")
        self.page_size = page_size
        self.timeout = timeout
        self.max_retries = max_retries
        self.state_dir = Path(state_dir)
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.session = requests.Session()
        self.session.headers["Accept"] = "application/fhir+json"
        if token:
            self.session.headers["Authorization"] = f"Bearer {token}"

    # -- watermark persistence -------------------------------------------
    def _watermark_path(self, resource_type: str) -> Path:
        return self.state_dir / f"{resource_type}.watermark"

    def get_watermark(self, resource_type: str) -> Optional[str]:
        p = self._watermark_path(resource_type)
        return p.read_text().strip() if p.exists() else None

    def set_watermark(self, resource_type: str, ts: str) -> None:
        self._watermark_path(resource_type).write_text(ts)

    # -- fetching ---------------------------------------------------------
    def _get(self, url: str, params: Optional[dict] = None) -> dict:
        for attempt in range(1, self.max_retries + 1):
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout)
                if resp.status_code == 429:
                    wait = int(resp.headers.get("Retry-After", 5))
                    logger.warning("Rate limited, sleeping %ss", wait)
                    time.sleep(wait)
                    continue
                resp.raise_for_status()
                return resp.json()
            except requests.RequestException as exc:
                if attempt == self.max_retries:
                    raise
                backoff = 2 ** attempt
                logger.warning("Request failed (%s), retry in %ss", exc, backoff)
                time.sleep(backoff)
        raise RuntimeError("unreachable")

    def poll(self, resource_type: str) -> Iterator[dict]:
        """Yield resources of `resource_type` updated since the last watermark."""
        if resource_type not in RESOURCE_MODELS:
            raise ValueError(f"Unsupported resource type: {resource_type}")

        params = {"_count": self.page_size, "_sort": "_lastUpdated"}
        watermark = self.get_watermark(resource_type)
        if watermark:
            params["_lastUpdated"] = f"gt{watermark}"

        url = f"{self.base_url}/{resource_type}"
        newest = watermark
        while url:
            bundle = self._get(url, params=params)
            params = None  # next-links already carry query params
            for entry in bundle.get("entry", []):
                resource = entry.get("resource", {})
                if not self._validate(resource_type, resource):
                    continue
                updated = resource.get("meta", {}).get("lastUpdated")
                if updated and (newest is None or updated > newest):
                    newest = updated
                yield resource
            url = next((l["url"] for l in bundle.get("link", [])
                        if l.get("relation") == "next"), None)

        if newest and newest != watermark:
            self.set_watermark(resource_type, newest)

    @staticmethod
    def _validate(resource_type: str, resource: dict) -> bool:
        """Structural validation via fhir.resources; quarantine failures."""
        if resource.get("resourceType") != resource_type:
            logger.error("Unexpected resourceType in bundle entry: %s", resource.get("resourceType"))
            return False
        if not HAVE_FHIR:
            return True
        model = {"Patient": Patient, "Encounter": Encounter, "Observation": Observation}[resource_type]
        try:
            model.model_validate(resource)
            return True
        except Exception as exc:
            logger.error("FHIR validation failed for %s/%s: %s",
                         resource_type, resource.get("id"), exc)
            return False


def poll_to_ndjson(base_url: str, resource_type: str, out_path: str, token: str = None) -> int:
    """CLI-friendly entrypoint: poll and append NDJSON to a landing file."""
    client = FHIRClient(base_url, token=token)
    count = 0
    with open(out_path, "a", encoding="utf-8") as fh:
        for resource in client.poll(resource_type):
            fh.write(json.dumps(resource) + "\n")
            count += 1
    logger.info("Wrote %d %s resources to %s at %s",
                count, resource_type, out_path, datetime.now(timezone.utc).isoformat())
    return count


if __name__ == "__main__":
    import argparse
    logging.basicConfig(level=logging.INFO)
    ap = argparse.ArgumentParser()
    ap.add_argument("base_url", help="e.g. https://hapi.fhir.org/baseR4")
    ap.add_argument("resource_type", choices=list(RESOURCE_MODELS))
    ap.add_argument("out_path")
    ap.add_argument("--token")
    args = ap.parse_args()
    poll_to_ndjson(args.base_url, args.resource_type, args.out_path, args.token)
