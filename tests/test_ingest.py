"""Ingest clients: offline checks, plus live checks marked ``network``."""

from __future__ import annotations

import pytest
from graphql import build_schema, validate

from polymarket_oracle_risk.ingest.goldsky import REQUESTS_QUERY, fetch_requests, goldsky_client
from polymarket_oracle_risk.ingest.polymarket import GammaClient

# The part of the published UMA schema that the query uses, read by introspection
# from both Polygon subgraphs on 2026-12-25.
UMA_SCHEMA = """
scalar BigInt
scalar Bytes
enum OptimisticPriceRequestState { Requested Proposed Expired Disputed Resolved Settled }
enum OptimisticPriceRequest_orderBy { time requestTimestamp }
enum OrderDirection { asc desc }

type OptimisticPriceRequest {
  id: ID!
  identifier: String!
  ancillaryData: String!
  time: BigInt!
  requester: Bytes!
  proposer: Bytes
  disputer: Bytes
  bond: BigInt
  proposedPrice: BigInt
  settlementPrice: BigInt
  state: OptimisticPriceRequestState
}

type Query {
  optimisticPriceRequests(
    first: Int, skip: Int,
    orderBy: OptimisticPriceRequest_orderBy, orderDirection: OrderDirection
  ): [OptimisticPriceRequest!]!
}
"""


def test_requests_query_fits_the_published_schema() -> None:
    assert validate(build_schema(UMA_SCHEMA), REQUESTS_QUERY.document) == []


def test_gamma_client_can_be_built() -> None:
    # The client asks for HTTP/2, which raises ImportError without the h2 package.
    GammaClient().close()


@pytest.mark.network
@pytest.mark.parametrize("managed", [False, True])
def test_uma_subgraph_answers(managed: bool) -> None:
    rows = fetch_requests(goldsky_client(managed=managed), first=2)
    assert len(rows) == 2
    assert {"id", "time", "bond", "state"} <= rows[0].keys()


@pytest.mark.network
def test_gamma_lists_markets() -> None:
    client = GammaClient()
    try:
        markets = client.list_markets(limit=1)
        assert client.get_market(markets[0]["id"])["question"] == markets[0]["question"]
    finally:
        client.close()
