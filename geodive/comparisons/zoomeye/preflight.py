"""Probe endpoint readiness, query identity, captioning, and exact-token scoring."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from geodive.comparisons.zoomeye.client import OpenAIClient, QueryScorer
from geodive.comparisons.zoomeye.images import ImageRepository, root_of
from geodive.tree import PyramidTree


async def run_preflight(
    client: OpenAIClient,
    images: ImageRepository,
    tree: PyramidTree,
    query_row: Mapping[str, Any],
) -> dict[str, Any]:
    """Run one complete semantic transport probe against a ready endpoint."""
    server = await client.ready()
    query_image = images.query_crop(query_row)
    scorer = QueryScorer(tree, images, query_image, client)
    caption = await scorer.generate_caption()
    root = root_of(tree, str(query_row["target_tile"]))
    confidence = await scorer.score(root, "existence")
    return {
        "server": server,
        "query": int(query_row["subset_index"]),
        "query_image_sha256": query_image.sha256,
        "caption": caption,
        "root": root,
        "existence": confidence,
    }


__all__ = ["run_preflight"]
