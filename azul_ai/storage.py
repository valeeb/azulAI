"""Private Supabase REST storage for web-played Azul games."""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen


class StorageError(RuntimeError):
    """A database request failed; the message never includes credentials."""


class SupabaseGameStore:
    """Store game records through the Supabase PostgREST API."""

    table_name = "azul_games"

    def __init__(self, project_url: str, service_key: str, timeout: float = 12.0) -> None:
        parts = urlsplit(project_url)
        if (
            parts.scheme != "https"
            or not parts.hostname
            or not parts.hostname.endswith(".supabase.co")
            or parts.username
            or parts.password
            or parts.query
            or parts.fragment
        ):
            raise ValueError("SUPABASE_URL must be an HTTPS Supabase project URL.")
        if not service_key:
            raise ValueError("SUPABASE_SERVICE_ROLE_KEY is required when Supabase storage is enabled.")
        self.project_url = project_url.rstrip("/")
        self.service_key = service_key
        self.timeout = timeout

    @classmethod
    def from_env(cls) -> Optional["SupabaseGameStore"]:
        project_url = os.environ.get("SUPABASE_URL", "").strip()
        service_key = os.environ.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
        if not project_url and not service_key:
            return None
        if not project_url or not service_key:
            raise ValueError(
                "Set both SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY to enable game recording."
            )
        return cls(project_url, service_key)

    def _request(self, method: str, query: Dict[str, str], payload=None):
        url = "{}/rest/v1/{}".format(self.project_url, self.table_name)
        if query:
            url = "{}?{}".format(url, urlencode(query))
        body = None
        if payload is not None:
            body = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
        request = Request(url, data=body, method=method)
        request.add_header("apikey", self.service_key)
        request.add_header("Authorization", "Bearer {}".format(self.service_key))
        request.add_header("Accept", "application/json")
        if body is not None:
            request.add_header("Content-Type", "application/json")
        if method == "POST":
            request.add_header("Prefer", "resolution=merge-duplicates,return=minimal")

        try:
            with urlopen(request, timeout=self.timeout) as response:
                content = response.read()
        except HTTPError as error:
            raise StorageError(
                "Supabase returned HTTP {} while saving or loading game data.".format(
                    error.code
                )
            ) from None
        except (URLError, TimeoutError, OSError) as error:
            raise StorageError(
                "Could not reach Supabase to save or load game data."
            ) from None

        if not content:
            return None
        try:
            return json.loads(content.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise StorageError("Supabase returned an invalid response.") from None

    def upsert_game(self, record: Dict[str, object]) -> None:
        self._request("POST", {"on_conflict": "game_id"}, record)

    def get_game(self, game_id: str) -> Optional[Dict[str, object]]:
        result = self._request(
            "GET",
            {"game_id": "eq.{}".format(game_id), "select": "*", "limit": "1"},
        )
        if not isinstance(result, list):
            raise StorageError("Supabase returned an invalid game record.")
        if not result:
            return None
        if not isinstance(result[0], dict):
            raise StorageError("Supabase returned an invalid game record.")
        return result[0]

    def list_completed_games(self, offset: int, limit: int) -> List[Dict[str, object]]:
        result = self._request(
            "GET",
            {
                "select": "*",
                "status": "eq.completed",
                "order": "created_at.asc",
                "limit": str(limit),
                "offset": str(offset),
            },
        )
        if not isinstance(result, list) or any(not isinstance(row, dict) for row in result):
            raise StorageError("Supabase returned an invalid game list.")
        return result
