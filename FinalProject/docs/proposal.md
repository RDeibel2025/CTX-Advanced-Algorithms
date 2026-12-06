# Finding Near-Duplicate Documents Without Comparing Every Pair: MinHash Signatures, LSH Banding and Exact Verification

## 1. Title & Abstract

**Robert Deibel** · CSC 5300 Advanced Algorithms · Dr. Moody Amakobe · Concordia University Texas · November 29, 2026

Repository: <https://github.com/RDeibel2025/CTX-Advanced-Algorithms/tree/main/FinalProject>

**Abstract.** Finding every pair of near-duplicate documents in a corpus of n documents by comparing all n(n-1)/2 pairs is quadratic, and it cannot run at web or training-corpus scale. This project builds and measures a pipeline that avoids most of those comparisons: documents become sets of hashed word shingles, each set is compressed to a 128-value MinHash signature, LSH banding groups signatures into buckets, and only pairs that share a bucket are checked with exact Jaccard similarity before union-find groups them into duplicate clusters. The organizing idea is that a cheap stage decides where an exact stage spends its time. The cheap stage may propose pairs that are not duplicates, because exact verification removes them, but it should rarely miss a real one, and the banding parameters (b, r) set that miss rate. In the first prototype, on a synthetic corpus of 1,196 documents, LSH with (b, r) = (32, 4) verified 375 of 714,610 possible pairs, found all 77 true pairs at threshold 0.7, and ran 3.64 times faster than the exact all-pairs baseline. The proposal treats the choice of (b, r) as the central design decision and plans experiments that measure verification work against recall.

## 2. Problem Background

**Problem statement.** Given a corpus of text documents, report every pair whose word-shingle Jaccard similarity is at least a threshold t (default t = 0.7), and group the reported pairs into duplicate clusters.

**Formal definition.** Let the corpus be D = {d_1, ..., d_n}. Each document is normalized to a token sequence and turned into its set of k-word shingles, S_i = shingles_k(d_i), with k = 5 and each shingle hashed to a 64-bit integer. The Jaccard similarity of two sets is J(A, B) = |A ∩ B| / |A ∪ B|, with J of two empty sets defined as 1. The required output is the pair set P = {(i, j) : i < j, J(S_i, S_j) >= t} and the clusters, which are the connected components of size at least 2 of the graph with vertices 1..n and edges P. The exact method computes J for all n(n-1)/2 pairs: about 5 * 10^11 pairs for a million documents, each costing time proportional to the set size.

**Why it matters.** Search engines remove near-duplicate pages before indexing, because mirrored, templated and lightly edited copies waste crawl and index capacity and repeat content in results (Broder et al., 1997; Manku et al., 2007). Training sets for large language models are deduplicated because repeated text is memorized and emitted verbatim, and because overlap between training and evaluation data inflates evaluation scores (Lee et al., 2022). The same problem appears in plagiarism detection, in clustering news articles that report one story, and in storage systems that keep one copy of near-identical files.

**Stakeholders.** Crawl and index teams, who pay for every duplicate page they process; machine-learning data teams, who need clean and decontaminated training sets; and the end users of search and generative systems, who see fewer repeated results and less regurgitated text.

**Constraints.**

- **Performance:** runtime has to grow close to linearly in n; a quadratic method is only a ground-truth baseline.
- **Memory:** each document is matched through a fixed-size signature (128 values of 8 bytes) instead of its full shingle set.
- **Correctness:** no false positives in the output. Every candidate is verified exactly, so precision is 1 by construction and recall is what is measured.
- **Reliability:** a fixed seed reproduces every corpus, candidate count and recall exactly; hashing uses `blake2b` and seeded generators, never Python's salted `hash()`.
- **Real time:** a streaming insert-and-query mode is a Week 3 stretch goal, not a promise of this proposal.

## 3. Related Work / Industry Practices

**Shingling and resemblance.** Broder (1997) defined the resemblance of two documents as the Jaccard similarity of their shingle sets and showed that it can be estimated from small sketches: for a random permutation of the shingle universe, the probability that two sets have the same minimum element equals their resemblance. Broder et al. (1997) used shingles and min-wise sketches to cluster syntactically similar documents across the web, the pipeline this project follows.

**Locality-sensitive hashing.** Indyk and Motwani (1998) introduced locality-sensitive hash families, in which similar items collide with higher probability than dissimilar ones, and used them to answer approximate nearest-neighbor queries in sublinear time. Leskovec et al. (2020, Chapter 3) give the standard textbook treatment for documents: shingling, MinHash signatures, and the banding technique that splits a signature into b bands of r rows so that two documents become candidates when any band agrees completely. Their analysis of the s-curve 1 - (1 - s^r)^b is the basis of Section 5.3.

**SimHash and web crawling.** Charikar (2002) built similarity-estimating hash functions from rounding algorithms, including the random-hyperplane sketch now called SimHash, which approximates cosine similarity with a short bit string. Manku et al. (2007) showed that 64-bit SimHash fingerprints are practical for detecting near-duplicates in a multi-billion-page web crawl, with near-duplicates defined as fingerprints that differ in only a few bits.

**Comparing the two at web scale.** Henzinger (2006) evaluated Broder's and Charikar's algorithms on a very large set of web pages: Charikar's had the better overall precision, neither worked well on pairs from the same site, and a combination reached higher precision than either at lower recall. Each method's error depends on the data, which is why this project measures recall against an exact baseline.

**Training data.** Lee et al. (2022) deduplicated language model training sets with MinHash over documents and suffix-array matching of repeated substrings; models trained on the deduplicated data emitted memorized text less often, and train-test overlap was shown to affect evaluation.

**Industry tooling.** Apache Spark's machine-learning library implements MinHash for Jaccard distance with approximate similarity joins and nearest-neighbor search, and its join output includes the true distance of each returned pair (Apache Software Foundation, n.d.). The datasketch library provides MinHash and a MinHash LSH index whose constructor searches all (b, r) combinations for a given threshold, minimizing weighted false-positive and false-negative areas (Zhu, n.d.). Its `query` returns every key that collided in some band, and the documentation advises applications that need the threshold enforced exactly to verify the candidates themselves.

**Exact duplicates and Bloom filters.** Exact duplicates are cheaper to remove: hash each document's normalized text into a hash table and keep the first document per value (Cormen et al., 2022, Chapter 11). A Bloom filter (Bloom, 1970) answers membership in a fixed bit array with no false negatives and a tunable false-positive rate, which makes it a memory-light pre-filter for exact copies before any near-duplicate stage runs.

| Method | What it stores per document | Query cost | Error type | Where it is used |
|---|---|---|---|---|
| Exact all-pairs Jaccard | full shingle set | O(n) set comparisons per document, O(n^2) overall | none | small corpora; ground truth here |
| Exact-text hash table or Bloom filter | one hash, or bits in a shared filter | O(1) per document | finds exact copies only; a Bloom filter adds false positives | crawl and storage pre-filters |
| MinHash + LSH banding | k signature values and b bucket keys | O(b) bucket lookups plus candidate checks | misses (false negatives) set by (b, r); false candidates unless verified | Spark ML (r = 1 only), datasketch, LLM data deduplication |
| SimHash fingerprints | one 64-bit fingerprint | lookups for fingerprints within a few bits | approximates cosine similarity; both error types | web crawl deduplication |

### What works and what is missing

**What works.** Banding gives tunable recall: the s-curve is a closed formula, so a target threshold can be translated into (b, r) before any data is seen. Signatures are small and fixed in size, independent of document length, and they can be computed in one pass and merged across machines.

**What is missing.** Writeups usually report one (b, r) setting and its recall, without the verification cost it implies; the textbook analysis treats false positives and negatives as probabilities, not as work. Results on synthetic and real data are rarely separated, so it is hard to tell how much of a reported recall comes from easy, artificially edited copies. Some tools return the LSH candidates themselves, as datasketch's `query` does, so unless the application verifies them, false positives reach the output. This project measures verification work and recall together, will keep synthetic and real results apart, and verifies every candidate exactly.

## 4. Proposed Solution

The pipeline normalizes each document, turns it into a set of hashed 5-word shingles, compresses the set to a 128-value MinHash signature, and inserts the signature into an LSH index of b bands of r rows. Pairs that share any bucket become candidates; each candidate is checked by exact Jaccard similarity, pairs at or above t are kept, and union-find merges them into clusters. A brute-force baseline computes the exact answer on samples small enough to afford it, and every recall number is measured against it.

The organizing idea is that a cheap stage decides where an exact stage spends its time. MinHash and LSH banding are allowed to be wrong in one direction only: they may propose a pair that is not a duplicate, because exact verification removes it, but they should rarely miss a real one, and (b, r) sets that miss rate. More bands with fewer rows lower the s-curve's threshold, which means more candidates, more exact work and fewer misses; fewer, longer bands do the opposite. The proposal therefore treats (b, r) as the central design decision and measures the trade directly, as candidates verified against recall.

The design fits the constraints in Section 2. Shingling, signing and indexing cost the same per document whatever n is, so they are linear; only the candidate and verification stages depend on how many pairs collide, and banding keeps that number small for dissimilar documents. Exact verification gives precision 1, and every random choice is seeded. The prototype extends the Week 7 MinHash module (`src/randomized/minhash_similarity.py`; Amakobe, 2026, Chapter 6) from estimating one pair's similarity to indexing a whole corpus, and was written fresh for the project in `FinalProject/src/neardup/`.

## 5. Algorithms & Data Structures

### 5.1 Shingling

Normalization lowercases the text, replaces every character outside [a-z0-9] with a space and splits on whitespace. The k-shingles of L tokens are the L - k + 1 contiguous windows of k tokens; a document shorter than k gives the single shingle of all its tokens. Each window is hashed with `blake2b` to an unsigned 64-bit integer, so the same window has the same value in every process and on every machine; collisions are negligible at 2^64 values. The set ignores repeats, so J compares which phrases occur, not how often.

### 5.2 MinHash signatures

For a hash function h that behaves like a random permutation, P[min h(A) = min h(B)] = J(A, B) (Broder, 1997). The MinHasher uses k = 128 functions from the universal family h_i(x) = (a_i x + b_i) mod p with the Mersenne prime p = 2^61 - 1, a_i drawn from [1, p - 1] and b_i from [0, p - 1] by a seeded generator. The estimate of J is the fraction of the 128 positions where two signatures agree; it is unbiased, with standard error sqrt(J(1 - J)/k), which is 0.0442 at J = 0.5. The product a_i x needs up to 122 bits, so the vectorized NumPy code splits both factors into 31-bit halves and folds the partial products with 2^61 = 1 and 2^62 = 2 (mod p), keeping every intermediate value below 2^64; tests compare it with a pure-Python big-integer reference. An empty set gets the sentinel p in every position, so two empty documents estimate J = 1, matching the exact definition.

### 5.3 LSH banding

The signature is cut into b bands of r rows (b r = 128). For each band, the r values and the band number are hashed with `blake2b` into a key, and the document is appended to that band's bucket dictionary. Two documents with similarity s agree on one whole band with probability s^r, so they share at least one bucket with probability 1 - (1 - s^r)^b. This s-curve rises most steeply near the threshold (1/b)^(1/r) (Leskovec et al., 2020, Chapter 3). For (32, 4) the threshold is 0.420 and a pair at s = 0.7 collides with probability 0.999847, so it is missed fewer than 2 times in 10,000. For (16, 8) the threshold is 0.707, almost exactly t, and a pair at s = 0.7 collides with probability 0.613268: about 39% of pairs at exactly the threshold would be missed. Because false candidates cost only verification time while missed pairs are lost, the prototype's default is (32, 4). The price is more candidates: dissimilar pairs at s = 0.3 still collide with probability 0.229145.

### 5.4 Exact verification

Each candidate (i, j) is checked by J = |S_i ∩ S_j| / (|S_i| + |S_j| - |S_i ∩ S_j|) with Python set intersection, and pairs with J >= t are kept with their exact J. Verification is what makes the output exact; it also needs every shingle set to be available, which Section 5.6 returns to. The brute-force baseline is the same computation over all n(n-1)/2 pairs.

### 5.5 Union-find

A disjoint-set forest over the n documents merges the endpoints of each verified pair (Cormen et al., 2022, Chapter 19). Path halving and union by size keep each operation at amortized O(α(n)). The clusters are the components with at least two members, each sorted, ordered by their smallest member. Clustering is transitive: A near B and B near C puts all three in one cluster even when J(A, C) < t.

| Stage | Time | Space |
|---|---|---|
| Shingling | O(L) per document of L tokens (k-word windows) | O(L) per document |
| Signatures | O(k \|S\|) per document | 8k bytes per document |
| Indexing | O(b) bucket insertions per document | O(b n) bucket entries |
| Candidates | O(Σ over buckets of bucket size squared), worst case | O(C) pairs |
| Verification | O(C \|S\|) for C candidates | the shingle sets, O(n \|S\|) |
| Union-find | O(C α(n)), near linear | O(n) |
| Brute force (baseline) | O(n^2 \|S\|) | O(n \|S\|) |

### 5.6 Memory and scalability challenges

A signature takes 128 x 8 bytes = 1 KiB per document regardless of length. The shingle sets are much larger in Python: on the 581-document sample corpus, measured with `tracemalloc`, the sets took 16.0 KiB per document for a mean of 222 shingles, about 73.9 bytes per shingle against 8 bytes of payload, or 16.0 times the signature. In the prototype this saving does not show in the peak memory yet: at 1,196 documents the LSH pipeline peaked at 26,419 KiB against 19,192 KiB for brute force, because, like brute force, it keeps every shingle set for verification, and it also builds the signatures and the bucket dictionaries.

The expected scalability challenges are:

- **Skewed buckets.** Boilerplate (navigation text, licenses, templates) puts many documents in the same buckets, and candidates grow with the square of a bucket's size; bucket-size capping is planned for Week 2.
- **The Python constant factor.** Every stage except the vectorized signatures runs in interpreted Python, so absolute times overstate a compiled implementation.
- **Holding all shingle sets for verification.** The fix is to verify from disk or re-shingle a candidate's two documents on demand, so only signatures stay in memory.
- **Choosing t per application.** Plagiarism detection, crawl deduplication and training-set cleaning want different thresholds, and (b, r) has to move with t.

## 6. Architecture Diagram

![Pipeline architecture](https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/docs/architecture_week14.png)

Each box names the module that implements it: cheap, approximate stages in blue, exact stages in green, and input, output and exact preprocessing in gray. The brute-force baseline reads the same shingle sets and feeds the metrics module, which compares found pairs with true pairs.

| Module | Main class or function | Inputs | Outputs |
|---|---|---|---|
| `ingest.py` | `load_tsv`, `normalize` | TSV path; text | `Document(doc_id, text)` list; tokens |
| `shingling.py` | `shingles(tokens, k=5)` | tokens | set of 64-bit ints |
| `minhash.py` | `MinHasher(num_perm=128, seed=42)` | shingle set | uint64 signature; J estimate |
| `lsh.py` | `LSHIndex(num_perm, bands, rows)` | signatures | candidate pairs; `query` matches |
| `verify.py` | `verify_pairs`, `brute_force_pairs` | pairs, shingle sets, t | (i, j, J) pairs with J >= t |
| `clusters.py` | `UnionFind(n)` | verified pairs | clusters of size >= 2 |
| `pipeline.py` | `NearDupPipeline.run(documents)` | documents | `PipelineResult` (pairs, clusters, stage times, peak memory) |
| `synthetic.py`, `metrics.py`, `cli.py` | `generate_corpus`, `precision_recall`, `main` | seed, sizes; pair sets; arguments | corpora; quality metrics; exit code |

The command-line interface is the prototype's API. From `FinalProject/` with `PYTHONPATH=src`, `python -m neardup.cli generate` writes a seeded synthetic corpus, `run --corpus ... --bands 32 --rows 4 --threshold 0.7` prints a summary and the first clusters, and `bench` writes the early benchmark CSVs and figures. Each pipeline stage logs one line with its count and time through the standard `logging` module.

## 7. Experimental Plan

**Datasets.** This week's data is synthetic and contains no real text: a seeded generator draws Zipf-distributed pseudo-words into base documents of 150 to 300 words and adds 1 to 3 edited variants (2% to 15% of words substituted, inserted or deleted) for a quarter of them. In the 581-document sample corpus, the 222 pairs with J >= 0.3 range from 0.301 to 0.934 (median 0.497), and 36 of them reach t = 0.7, so some planted variants fall below the threshold, as intended. Ground truth is always the brute-force pair set at the same threshold, never the planted labels. In Week 2 a real corpus will be added: a sample of public-domain Project Gutenberg books split into fixed-size passages, or a sample of a public web-text corpus, chosen by licensing and size.

**Metrics.** Runtime is end-to-end seconds from the documents (shingling included) to the verified pairs (LSH runs also include union-find); throughput is documents per second. Precision, recall and F1 are computed on unordered pairs against brute force. The reduction ratio is 1 - C / (n(n-1)/2), the share of all pairs never verified. Peak memory is the `tracemalloc` peak in KiB, and scalability is the log-log slope of runtime against n.

**Hardware assumptions.** A single laptop CPU, Python 3.12, no GPU, everything in memory and single-threaded. The early results come from an Apple M2 Max laptop with NumPy 2.5.2; the notebook records the platform with each run.

**Benchmarking approach.** Every corpus and MinHash coefficient comes from seed 42. Each method gets at least one untimed warm-up and the median of 3 timed runs per size; memory is measured in a separate `tracemalloc` run, because tracing slows execution. Brute force is capped if a single run passes 30 seconds; in the early benchmark the cap never fired. The s-curve check builds 200 set pairs at each Jaccard value 0.1 to 0.9 by construction (two sets of 200 values sharing round(400J/(1 + J)) of them) and records how often they collide.

**Planned visualizations.** The figures listed in the table below, in the style of the three early-result figures; the notebook `analysis/experiments.ipynb` holds the plan and the early results.

| Experiment | Question | Variable | Fixed settings | Output figure | Week |
|---|---|---|---|---|---|
| E1 Scaling | How close to linear is runtime? | n from 20,000 to 50,000 documents | (32, 4), k = 5, t = 0.7 | runtime and throughput against n | 2 |
| E2 Banding sweep | What recall at what verification cost? | (b, r) with b r = 128, plus other signature lengths | k = 5, t = 0.7 | candidates against recall | 2 |
| E3 Shingle size | How does k change recall and work? | k = 3, 5 or 8 | (32, 4), t = 0.7 | recall and candidates against k | 2 |
| E4 MinHash vs SimHash | Which finds more true pairs per unit of work? | method | same corpus and t | precision-recall and runtime bars | 2 |
| E5 Real corpus | Do synthetic results transfer? | synthetic or real | (32, 4), k = 5 | recall and candidates per corpus | 2 to 3 |
| E6 Signature memory | Does uint32 lose recall? | uint64 or uint32 signatures | 128 hash functions | memory per document and recall | 2 |

### Early Results

The first benchmark (`python -m neardup.cli bench`, `results/early_benchmark.csv`) ran brute force and LSH on generated corpora of 145, 300, 581 and 1,196 documents.

| Documents | All pairs | Brute force (s) | LSH (32, 4) (s) | (32, 4) candidates | True pairs | (32, 4) recall | (16, 8) candidates | (16, 8) recall |
|---|---|---|---|---|---|---|---|---|
| 145 | 10,440 | 0.0558 | 0.0773 | 43 | 11 | 1.00 | 11 | 0.636 |
| 300 | 44,850 | 0.191 | 0.159 | 109 | 14 | 1.00 | 22 | 0.786 |
| 581 | 168,490 | 0.632 | 0.319 | 168 | 36 | 1.00 | 49 | 0.861 |
| 1,196 | 714,610 | 2.47 | 0.678 | 375 | 77 | 1.00 | 116 | 0.896 |

![Runtime against corpus size](https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/results/week14_snapshot/runtime_scaling.png)

LSH precision was 1.00 for every setting and size, as verification guarantees. Runtime grew with a log-log slope of 1.03 for LSH (32, 4) and 1.05 for (16, 8), against 1.80 for brute force over the same sizes. At 1,196 documents LSH (32, 4) verified 375 candidates, 0.0525% of all pairs (reduction ratio 0.999475), and ran 3.64 times faster than brute force, processing 1,764 documents per second against 484. At 145 documents brute force was still faster; LSH took 1.39 times as long there.

![Candidates verified against recall](https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/results/week14_snapshot/candidates_vs_recall.png)

The banding sweep at 1,196 documents shows the trade the proposal is built on. (64, 2) verified 644 candidates and (32, 4) verified 375, and both found all 77 true pairs. (16, 8), whose threshold of 0.707 sits on t, verified 116 candidates and found 69 of 77 (recall 0.896); (8, 16) verified 14 and found 13 (recall 0.169). Across the four sizes, (32, 4) kept recall at 1.00 while (16, 8) ranged from 0.636 to 0.896. Of the 375 candidates at (32, 4), 77 (a share of 0.205) were true pairs; the rest were removed by verification.

![LSH s-curve](https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/results/week14_snapshot/s_curve.png)

The measured collision rates followed the formula: the largest difference was 0.046 for (32, 4), at J = 0.498 (measured 0.915, formula 0.869), and 0.019 for (16, 8), also at J = 0.498 (measured 0.040, formula 0.059), with 200 pairs per point. These are early results on synthetic data with 11 to 77 true pairs per corpus, so one missed pair moves recall by 1 to 9 percentage points; they support the design, not a final claim.

## 8. Implementation Roadmap (Week 1-2-3 plan)

| Week | Course week | Work | Deliverable | Status |
|---|---|---|---|---|
| Week 1 | Week 14 (this week) | prototype pipeline, tests, synthetic data, early benchmark, notebook, proposal | `FinalProject/` with passing tests and `results/` | done |
| Week 2 | Week 15 | real corpus; full (b, r) and k sweeps; tens of thousands of documents; uint32 signatures; SimHash baseline; bucket-size capping | experiment CSVs and figures for E1-E6 | planned |
| Week 3 | Week 16 | final experiments, final report, presentation and demo; streaming `query` mode as a stretch goal | final report and demo | planned |

Week 1 is done: the prototype runs end to end from the command line, every module has tests, and the early benchmark is committed. Week 2 will turn the plan in Section 7 into measurements on real and larger data, and Week 3 will be for the final experiments, the report and the demo, with a streaming mode (insert each new document and query it on arrival) only if time allows.

**Risks and mitigations.**

- **The real dataset is too large.** Sample it to a fixed number of passages or documents before indexing, and report the sample size with every result.
- **Brute-force ground truth becomes infeasible at scale.** Estimate recall on a random sample of pairs checked exactly, stratified by similarity so that rare high-J pairs are included.
- **Time.** The prototype already runs end to end, so Weeks 2 and 3 will add experiments to a working system; if time runs short, E4 (SimHash) and the streaming mode will be dropped first, and E1, E2 and E5 kept.

## References

Amakobe, M. (2026). *Advanced computational algorithms: Concepts, complexity, and applied projects* (2nd ed.). Global Data Science Institute. https://proff-amakobe.github.io/oer-books/advanced-algorithms-book/

Apache Software Foundation. (n.d.). *Extracting, transforming and selecting features: Locality sensitive hashing* (Version 4.3.0) [Software documentation]. Apache Spark. Retrieved November 29, 2026, from https://spark.apache.org/docs/latest/ml-features.html#locality-sensitive-hashing

Bloom, B. H. (1970). Space/time trade-offs in hash coding with allowable errors. *Communications of the ACM*, *13*(7), 422-426. https://doi.org/10.1145/362686.362692

Broder, A. Z. (1997). On the resemblance and containment of documents. In *Proceedings: Compression and Complexity of SEQUENCES 1997* (pp. 21-29). IEEE Computer Society. https://doi.org/10.1109/SEQUEN.1997.666900

Broder, A. Z., Glassman, S. C., Manasse, M. S., & Zweig, G. (1997). Syntactic clustering of the Web. *Computer Networks and ISDN Systems*, *29*(8-13), 1157-1166. https://doi.org/10.1016/S0169-7552(97)00031-7

Charikar, M. S. (2002). Similarity estimation techniques from rounding algorithms. In *Proceedings of the 34th Annual ACM Symposium on Theory of Computing* (pp. 380-388). Association for Computing Machinery. https://doi.org/10.1145/509907.509965

Cormen, T. H., Leiserson, C. E., Rivest, R. L., & Stein, C. (2022). *Introduction to algorithms* (4th ed.). MIT Press.

Henzinger, M. (2006). Finding near-duplicate web pages: A large-scale evaluation of algorithms. In *Proceedings of the 29th Annual International ACM SIGIR Conference on Research and Development in Information Retrieval* (pp. 284-291). Association for Computing Machinery. https://doi.org/10.1145/1148170.1148222

Indyk, P., & Motwani, R. (1998). Approximate nearest neighbors: Towards removing the curse of dimensionality. In *Proceedings of the 30th Annual ACM Symposium on Theory of Computing* (pp. 604-613). Association for Computing Machinery. https://doi.org/10.1145/276698.276876

Lee, K., Ippolito, D., Nystrom, A., Zhang, C., Eck, D., Callison-Burch, C., & Carlini, N. (2022). Deduplicating training data makes language models better. In *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)* (pp. 8424-8445). Association for Computational Linguistics. https://doi.org/10.18653/v1/2022.acl-long.577

Leskovec, J., Rajaraman, A., & Ullman, J. D. (2020). *Mining of massive datasets* (3rd ed.). Cambridge University Press. https://doi.org/10.1017/9781108684163

Manku, G. S., Jain, A., & Das Sarma, A. (2007). Detecting near-duplicates for web crawling. In *Proceedings of the 16th International Conference on World Wide Web* (pp. 141-150). Association for Computing Machinery. https://doi.org/10.1145/1242572.1242592

Zhu, E. (n.d.). *MinHash LSH* (Version 2.0.0) [Software documentation]. datasketch. Retrieved November 29, 2026, from https://ekzhu.github.io/datasketch/lsh.html

The same 13 sources are in BibTeX form in `docs/references.bib`.

## AI Use Statement

I used Anthropic's Claude in two ways. Claude (Cowork) helped me choose the project topic and wrote the build specification for this week's work. Claude Code then wrote the prototype code, the tests, the notebook and the draft text of this proposal from that specification, and checked the references against the publishers' records. I reviewed the work. Every benchmark number in this proposal comes from running the benchmark on my machine, and it is printed from the result files by `FinalProject/tools/proposal_facts.py`.
