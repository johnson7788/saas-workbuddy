"""SAG2: embedding-free multi-hop retrieval for local document corpora.

The public surface is intentionally small:

* :class:`Sag2Config` - paths, decision-model endpoint and retrieval budgets.
* :class:`Sag2Index` - build/update a SQLite FTS5 index from a workspace.
* :class:`Sag2Retriever` - BM25 + decision-model evidence scoring + term expansion.
* :class:`JevScorer` - OpenAI-compatible ``/systemone`` decision endpoint client.

The implementation follows the SAG2 paper's query-time loop (BM25 candidates,
evidence scoring, term activation, per-term expansion, final rescoring) but does
not vendor the paper's C ranking extension.  It is designed to run inside the
``saas-workbuddy`` plugin host with no GPU and no embedding model.
"""

from .config import Sag2Config
from .index import IndexStats, Sag2Index
from .retrieval import JevScorer, Sag2Retriever, SearchResult

__all__ = [
    "IndexStats",
    "JevScorer",
    "Sag2Config",
    "Sag2Index",
    "Sag2Retriever",
    "SearchResult",
]
