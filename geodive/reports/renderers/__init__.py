"""Register generated paper renderers by stable asset identifier."""

from geodive.reports.renderers import corpus_map, money_traversal, order_stats, pareto_pair
from geodive.reports.renderers import qualitative_traversal, rerank_frontier

GENERATED_RENDERERS = {
    "m_f3": pareto_pair.render,
    "m_f4": qualitative_traversal.render,
    "m_f5": rerank_frontier.render,
    "s_f1": corpus_map.render,
    "s_f3": order_stats.render,
    "s_f4": money_traversal.render,
}

__all__ = ["GENERATED_RENDERERS"]
