from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Callable, Coroutine
from contextlib import asynccontextmanager

import httpx
import pytest

from models.domain import RankedChunk
from providers.cohere import CohereReranker
from tests.fakes import make_chunk
from utils.errors import ProviderResponseError
from utils.settings import RerankerConfig


def _candidates(*texts: str) -> list[RankedChunk]:
    return [
        RankedChunk(chunk=make_chunk(str(rank), text=text), fusion_score=1 / rank, fusion_rank=rank)
        for rank, text in enumerate(texts, start=1)
    ]


@asynccontextmanager
async def _reranker(
    config: RerankerConfig,
    handler: Callable[[httpx.Request], httpx.Response]
    | Callable[[httpx.Request], Coroutine[None, None, httpx.Response]],
) -> AsyncIterator[CohereReranker]:
    reranker = CohereReranker(
        api_key="test-key", config=config, base_url="http://cohere.test", timeout_seconds=1
    )
    await reranker.close()
    reranker._client = httpx.AsyncClient(
        base_url="http://cohere.test", transport=httpx.MockTransport(handler)
    )
    try:
        yield reranker
    finally:
        await reranker.close()


@pytest.mark.parametrize(("top_n", "expected_ranks"), [(4, [3, 1, 2, 4]), (3, [3, 1, 2]), (1, [3])])
async def test_cap_uses_utf8_prefixes_and_provider_indexes_point_to_submitted_items(
    top_n: int, expected_ranks: list[int]
) -> None:
    candidates = _candidates("é🙂é full first", "🙂 can't fit", "é full third", "last")
    config = RerankerConfig(
        model="rerank-test", max_passage_utf8_bytes=7, max_total_passage_utf8_bytes=8
    )

    def reply(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v2/rerank"
        body = json.loads(request.content)
        assert body == {
            "model": "rerank-test",
            "query": "unchanged query 🙂",
            "documents": ["é🙂", "é"],
            "top_n": min(top_n, 2),
        }
        sizes = [len(text.encode("utf-8")) for text in body["documents"]]
        assert max(sizes) <= config.max_passage_utf8_bytes
        assert sum(sizes) == config.max_total_passage_utf8_bytes
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 1, "relevance_score": 0.9},
                    {"index": 0, "relevance_score": 0.2},
                ][:top_n],
                "id": "cohere-test-request",
                "meta": {"billed_units": {"search_units": 1}},
            },
        )

    async with _reranker(config, reply) as reranker:
        result = await reranker.rerank("unchanged query 🙂", candidates, top_n=top_n)

    assert [item.fusion_rank for item in result] == expected_ranks
    assert all(item.chunk is candidates[item.fusion_rank - 1].chunk for item in result)
    assert [item.reranker_rank for item in result] == [1, 2, None, None][:top_n]
    assert [item.reranker_score for item in result] == [0.9, 0.2, None, None][:top_n]
    assert result.request_id == "cohere-test-request"
    assert result.metering is not None and result.metering.billed_units == {"search_units": 1}


async def test_short_passages_keep_exact_text_and_provider_order() -> None:
    candidates = _candidates('"first"\n😃', "second", "")

    def reply(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content) == {
            "model": "rerank-test",
            "query": "query",
            "documents": [item.chunk.text for item in candidates],
            "top_n": 2,
        }
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 1, "relevance_score": 1},
                    {"index": 0, "relevance_score": 0.6},
                ]
            },
        )

    async with _reranker(RerankerConfig(model="rerank-test"), reply) as reranker:
        result = await reranker.rerank("query", candidates, top_n=2)
    assert [item.chunk.id for item in result] == ["2", "1"]
    assert [item.reranker_rank for item in result] == [1, 2]


async def test_nothing_fits_returns_fusion_order_without_calling_cohere() -> None:
    first, second = _candidates("🙂 heavy first character", "漢字")
    first = first.model_copy(update={"reranker_rank": 1, "reranker_score": 0.8})

    def no_request(request: httpx.Request) -> httpx.Response:
        pytest.fail("Cohere was called without a passage fitting the cap")

    config = RerankerConfig(max_passage_utf8_bytes=2, max_total_passage_utf8_bytes=2)
    async with _reranker(config, no_request) as reranker:
        result = await reranker.rerank("query", [first, second], top_n=1)
    (item,) = result
    assert item.chunk is first.chunk
    assert item.reranker_rank is None and item.reranker_score is None
    assert result.request_id is None and result.metering is None


@pytest.mark.parametrize("positions", [(2,), (1, 1)], ids=["unsent-index", "duplicate-index"])
async def test_result_indexes_are_validated_against_the_submitted_batch(
    positions: tuple[int, ...],
) -> None:
    config = RerankerConfig(max_passage_utf8_bytes=2, max_total_passage_utf8_bytes=4)

    def reply(request: httpx.Request) -> httpx.Response:
        assert json.loads(request.content)["documents"] == ["aa", "bb"]
        return httpx.Response(
            200,
            json={"results": [{"index": index, "relevance_score": 0.9} for index in positions]},
        )

    async with _reranker(config, reply) as reranker:
        with pytest.raises(ProviderResponseError, match="invalid or duplicate document index"):
            await reranker.rerank("query", _candidates("aaa", "bbb", "ccc"), top_n=3)


async def test_concurrent_reranks_do_not_share_passages_or_remaining_budget() -> None:
    first_received = asyncio.Event()
    second_received = asyncio.Event()

    async def reply(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body["query"] == "first":
            assert body["documents"] == ["aa", "aa"]
            first_received.set()
            await second_received.wait()
        else:
            assert body["documents"] == ["bb", "b"]
            second_received.set()
        return httpx.Response(200, json={"results": [{"index": 1, "relevance_score": 0.8}]})

    config = RerankerConfig(max_passage_utf8_bytes=2, max_total_passage_utf8_bytes=4)
    first, second = _candidates("aaa", "aaaa", "aaaaa"), _candidates("bbb", "b")
    async with _reranker(config, reply) as reranker, asyncio.TaskGroup() as tasks:
        first_result = tasks.create_task(reranker.rerank("first", first, top_n=1))
        await asyncio.wait_for(first_received.wait(), timeout=1)
        second_result = tasks.create_task(reranker.rerank("second", second, top_n=1))
    assert first_result.result()[0].chunk is first[1].chunk
    assert second_result.result()[0].chunk is second[1].chunk
