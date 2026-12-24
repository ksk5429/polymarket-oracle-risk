"""UMA subgraph client via Goldsky (blueprint §2.2).

Endpoint IDs rotate. The defaults below come from the list UMA maintains at
https://github.com/UMAprotocol/subgraphs (checked 2026-12-25); override them with
``GOLDSKY_POLYGON_OOV2_URL`` and ``GOLDSKY_POLYGON_MOOV2_URL``.
"""

from __future__ import annotations

import os
from typing import Any

from gql import Client, GraphQLRequest, gql
from gql.transport.httpx import HTTPXTransport


def _url(name: str, fallback: str) -> str:
    return os.environ.get(name, fallback)


DEFAULT_POLYGON_OOV2 = (
    "https://api.goldsky.com/api/public/project_clus2fndawbcc01w31192938i/"
    "subgraphs/polygon-optimistic-oracle-v2/1.1.0/gn"
)
DEFAULT_POLYGON_MOOV2 = (
    "https://api.goldsky.com/api/public/project_clus2fndawbcc01w31192938i/"
    "subgraphs/polygon-managed-optimistic-oracle-v2/1.0.5/gn"
)

REQUESTS_QUERY = gql(
    """
    query OracleRequests($first: Int!, $skip: Int!) {
      requests: optimisticPriceRequests(
        first: $first, skip: $skip, orderBy: time, orderDirection: desc
      ) {
        id
        identifier
        ancillaryData
        time
        requester
        proposer
        disputer
        bond
        proposedPrice
        settlementPrice
        state
      }
    }
    """
)


def goldsky_client(url: str | None = None, *, managed: bool = False) -> Client:
    if url is None:
        url = _url(
            "GOLDSKY_POLYGON_MOOV2_URL" if managed else "GOLDSKY_POLYGON_OOV2_URL",
            DEFAULT_POLYGON_MOOV2 if managed else DEFAULT_POLYGON_OOV2,
        )
    return Client(transport=HTTPXTransport(url=url), fetch_schema_from_transport=False)


def fetch_requests(client: Client, first: int = 100, skip: int = 0) -> list[dict[str, Any]]:
    request = GraphQLRequest(REQUESTS_QUERY, variable_values={"first": first, "skip": skip})
    return list(client.execute(request).get("requests", []))
