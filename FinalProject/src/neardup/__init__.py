"""neardup: near-duplicate document detection with MinHash, LSH banding and exact verification.

The CSC 5300 capstone prototype. A cheap stage (MinHash signatures and LSH
banding) proposes candidate pairs, and an exact stage (Jaccard similarity of
the shingle sets) keeps only the pairs that really meet the threshold.

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

__version__ = "0.1.0"

from neardup.clusters import UnionFind  # noqa: E402
from neardup.ingest import Document, load_tsv, normalize  # noqa: E402
from neardup.logging_setup import get_logger  # noqa: E402
from neardup.lsh import LSHIndex, collision_probability, threshold  # noqa: E402
from neardup.metrics import precision_recall, reduction_ratio  # noqa: E402
from neardup.minhash import MinHasher  # noqa: E402
from neardup.pipeline import NearDupPipeline, PipelineResult  # noqa: E402
from neardup.shingling import shingle_hash, shingles  # noqa: E402
from neardup.synthetic import generate_corpus, write_tsv  # noqa: E402
from neardup.verify import brute_force_pairs, jaccard, verify_pairs  # noqa: E402

# bench, figures and cli are not re-exported, so importing neardup never imports matplotlib.
__all__ = [
    "Document", "LSHIndex", "MinHasher", "NearDupPipeline", "PipelineResult", "UnionFind", "brute_force_pairs",
    "collision_probability", "generate_corpus", "get_logger", "jaccard", "load_tsv", "normalize", "precision_recall",
    "reduction_ratio", "shingle_hash", "shingles", "threshold", "verify_pairs", "write_tsv",
]
