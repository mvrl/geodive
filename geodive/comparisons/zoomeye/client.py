"""Call the OpenAI chat completions protocol with exact Yes/No scoring."""

from __future__ import annotations

import asyncio
import math
import re
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from geodive.comparisons.zoomeye.images import (
    EncodedImage,
    ImageRepository,
    prompt_messages,
    root_of,
)
from geodive.tree import PyramidTree

YES_TOKEN_ID = 9454
NO_TOKEN_ID = 2753
TOP_LOGPROBS = 20
CAPTION_PROMPT = (
    "Describe only the principal object in this reference crop as a concise noun phrase. "
    "Do not mention the background, location, image, crop, or uncertainty. Output only the noun phrase."
)
PROBE_PROMPTS = {
    "global": {
        "existence": "Is there a {} in the image? Answer Yes or No.",
        "latent": (
            "According to your common sense knowledge and the content of image, is it possible "
            "to find a {} by further zooming in the image? Answer Yes or No and tell the reason."
        ),
        "answering": (
            "Question: {}\nCould you answer the question based on the the available visual "
            "information? Answer Yes or No."
        ),
    },
    "zoom": {
        "existence": "Is there a {} in the zoomed-in view? Answer Yes or No.",
        "latent": (
            "According to your common sense knowledge and the content of the zoomed-in view, "
            "along with its location in the image, is it possible to find a {} by further zooming "
            "in the current view? Answer Yes or No and tell the reason."
        ),
        "answering": (
            "Question: {}\nCould you answer the question based on the the available visual "
            "information? Answer Yes or No."
        ),
    },
}


@dataclass(frozen=True)
class Confidence:
    """Hold an exact signed Yes/No score and its source logits."""

    value: float
    logprob_yes: float
    logprob_no: float


def signed_confidence(logprob_yes: float, logprob_no: float) -> float:
    """Return the stable two-label probability difference."""
    maximum = max(logprob_yes, logprob_no)
    yes = math.exp(logprob_yes - maximum)
    no = math.exp(logprob_no - maximum)
    return (yes - no) / (yes + no)


def validate_caption(raw: str) -> str:
    """Reject empty, refusal, multiline, and multi-sentence captions."""
    caption = raw.rstrip()
    if not caption.strip():
        raise ValueError("caption: expected non-empty noun phrase, got empty")
    refusal = ("i cannot", "i can't", "i am unable", "i'm unable", "sorry", "unable to")
    if caption.lstrip().lower().startswith(refusal):
        raise ValueError(f"caption: expected noun phrase, got refusal {caption!r}")
    if len([line for line in caption.splitlines() if line.strip()]) > 1:
        raise ValueError(f"caption: expected one line, got {caption!r}")
    if re.search(r"[.!?]\s+\S", caption):
        raise ValueError(f"caption: expected one sentence, got {caption!r}")
    return caption


class OpenAIClient:
    """Own one bounded HTTP session for a ready vLLM endpoint."""

    def __init__(self, endpoint: str, model: str, api_key: str, *, concurrency: int, timeout: float):
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.semaphore = asyncio.Semaphore(concurrency)
        self.timeout = timeout
        self.session: Any = None

    async def __aenter__(self) -> OpenAIClient:
        import aiohttp

        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        self.session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.timeout), headers=headers)
        return self

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if self.session is not None:
            await self.session.close()

    async def _request(self, path: str, body: Mapping[str, Any] | None = None) -> dict[str, Any]:
        if self.session is None:
            raise RuntimeError("client: expected active async context, got closed client")
        async with self.semaphore:
            method = self.session.get if body is None else self.session.post
            kwargs = {} if body is None else {"json": dict(body)}
            async with method(self.endpoint + path, **kwargs) as response:
                payload = await response.json(content_type=None)
                if response.status >= 400:
                    raise RuntimeError(f"endpoint: expected successful response, got HTTP {response.status}: {payload}")
                return payload

    async def ready(self) -> dict[str, Any]:
        """Verify that the endpoint serves the configured model."""
        version, models = await asyncio.gather(self._request("/version"), self._request("/v1/models"))
        served = [str(item.get("id")) for item in models.get("data", [])]
        if self.model not in served:
            raise RuntimeError(f"endpoint.model: expected {self.model!r}, got {served}")
        return {"version": version, "models": served}

    async def generate(self, messages: Sequence[Mapping[str, Any]], *, max_tokens: int = 32) -> str:
        """Generate a deterministic caption."""
        body = {
            "model": self.model,
            "messages": list(messages),
            "temperature": 0,
            "max_completion_tokens": max_tokens,
            "return_token_ids": True,
        }
        payload = await self._request("/v1/chat/completions", body)
        try:
            content = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"response: expected generated message, got {payload}") from exc
        if not isinstance(content, str):
            raise RuntimeError(f"response.content: expected string, got {type(content).__name__}")
        return content

    async def confidence(self, messages: Sequence[Mapping[str, Any]]) -> Confidence:
        """Request and decode the exact two-label next-token distribution."""
        body = confidence_request(self.model, messages)
        payload = await self._request("/v1/chat/completions", body)
        yes, no = parse_logprobs(payload)
        return Confidence(signed_confidence(yes, no), yes, no)


def confidence_request(model: str, messages: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Build the fixed exact-token scoring request."""
    return {
        "model": model,
        "messages": list(messages),
        "temperature": 0,
        "max_completion_tokens": 1,
        "logprobs": True,
        "top_logprobs": TOP_LOGPROBS,
        "allowed_token_ids": [YES_TOKEN_ID, NO_TOKEN_ID],
        "logprob_token_ids": [YES_TOKEN_ID, NO_TOKEN_ID],
        "return_tokens_as_token_ids": True,
        "return_token_ids": True,
    }


def parse_logprobs(payload: Mapping[str, Any]) -> tuple[float, float]:
    """Extract exact token-id logits from one completion response."""
    try:
        alternatives = payload["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"response.logprobs: expected next-token alternatives, got {payload}") from exc
    by_id: dict[int, float] = {}
    for item in alternatives:
        token_id = item.get("token_id")
        token = str(item.get("token", ""))
        if token_id is None and token.startswith("token_id:"):
            token_id = token.split(":", 1)[1]
        if token_id is not None:
            by_id[int(token_id)] = float(item["logprob"])
    missing = [token for token in (YES_TOKEN_ID, NO_TOKEN_ID) if token not in by_id]
    if missing:
        raise RuntimeError(f"response.logprobs: expected exact Yes/No token ids, got missing {missing}")
    return by_id[YES_TOKEN_ID], by_id[NO_TOKEN_ID]


class QueryScorer:
    """Bind one query crop and caption to tile-level probes."""

    def __init__(self, tree: PyramidTree, images: ImageRepository, query: EncodedImage, client: OpenAIClient):
        self.tree = tree
        self.images = images
        self.query = query
        self.client = client
        self.caption: str | None = None

    async def generate_caption(self) -> str:
        """Generate and validate the query object phrase once."""
        raw = await self.client.generate(prompt_messages([self.query], CAPTION_PROMPT))
        self.caption = validate_caption(raw)
        return self.caption

    async def score(self, node: str, probe_type: str) -> float:
        """Score one existence, latent, or answering probe."""
        if self.caption is None:
            raise RuntimeError("caption: expected generated caption, got missing")
        root = root_of(self.tree, node)
        family = "global" if node == root else "zoom"
        argument = f"What is the appearance of the {self.caption}?" if probe_type == "answering" else self.caption
        text = PROBE_PROMPTS[family][probe_type].format(argument)
        if family == "global":
            messages = prompt_messages([self.images.tile(node)], text)
        else:
            context = self.images.root_context(self.tree, node)
            messages = prompt_messages([context, self.images.tile(node)], text, zoom=True)
        return (await self.client.confidence(messages)).value


__all__ = [
    "CAPTION_PROMPT",
    "Confidence",
    "NO_TOKEN_ID",
    "OpenAIClient",
    "PROBE_PROMPTS",
    "QueryScorer",
    "TOP_LOGPROBS",
    "YES_TOKEN_ID",
    "confidence_request",
    "parse_logprobs",
    "signed_confidence",
    "validate_caption",
]
