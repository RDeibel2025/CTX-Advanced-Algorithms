"""neardup: near-duplicate document detection with MinHash, LSH banding and exact verification.

The CSC 5300 capstone prototype. A cheap stage (MinHash signatures and LSH
banding) proposes candidate pairs, and an exact stage (Jaccard similarity of
the shingle sets) keeps only the pairs that really meet the threshold.

Author:
    Robert Deibel - CSC 5300 Advanced Algorithms, Concordia University Texas.
"""

__version__ = "0.1.0"
