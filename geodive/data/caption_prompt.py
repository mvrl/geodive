"""Build the fixed retrieval-caption prompt used by the text lane."""

from __future__ import annotations

_RULES = """Requirements:
- Put the single most distinguishing detail in the FIRST sentence. Later text may be cut off.
- Describe only what is visible from above. Do not infer history, names, or interior use.
- If you cannot identify what something IS, describe what it LOOKS LIKE: shape, colour, material,
  size relative to its neighbours, and how it is arranged. Never write "possibly", "likely", or
  "appears to be".
- Include at least one concrete discriminator that would separate this place from a visually
  similar one a few hundred metres away: a count, an unusual colour or material, a distinctive
  outline, a junction or boundary shape, or a specific arrangement of objects.
- Avoid generic filler. Do not write "surrounded by greenery", "surrounded by trees", "adjacent
  to", "multiple buildings", or "urban area" unless nothing more specific is available.
- Vary sentence structure between captions.
"""

# Prompt bytes are artifact provenance for caption reproduction.
_EXAMPLES = """Examples:
  - 'house in a forested cul-de-sac'
  - 'industrial warehouse, possibly next to a railway'
  - 'building, possibly a museum, surrounded by greenery and parking'
  - 'small park with adjacent parking lot'
"""


def caption_prompt(settlement: str, landcover: str, tags: str) -> str:
    """Return the deterministic caption prompt for one image crop."""
    context = (
        f"Hidden context: area = {settlement}, land cover \u2248 {landcover}, "
        f"tags \u2248 {tags}.\n"
    )
    return (
        "Describe what is visible in this satellite-image crop in 35-50 words, as a detailed "
        "caption for image retrieval.\n\n"
        + _RULES
        + "\n"
        + _EXAMPLES
        + "\n"
        + context
    )
