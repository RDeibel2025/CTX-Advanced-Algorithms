# Finding Near-Duplicate Documents Without Comparing Every Pair: MinHash-LSH, Exact Similarity Joins and Verification

<div class="title-page">
<p><strong>Final Technical Report</strong></p>
<p>Robert Deibel</p>
<p>CSC 5300 Advanced Algorithms</p>
<p>Dr. Moody Amakobe</p>
<p>Concordia University Texas</p>
<p>December 13, 2026</p>
<p>Repository: https://github.com/RDeibel2025/CTX-Advanced-Algorithms/tree/main/FinalProject</p>
</div>

<div class="page-break"></div>

## 1. Abstract

Near-duplicate detection must report every document pair whose shingle sets reach a Jaccard threshold, and comparing all pairs is quadratic. The thesis is that a cheap stage decides where an exact stage spends its time. Here, 128-value MinHash signatures of hashed 5-word shingles, banded with (b, r) = (32, 4), propose candidate pairs, exact Jaccard verification keeps pairs with J >= 0.7, and union-find forms clusters; brute force, a prefix-filter exact join and SimHash are the baselines. From 1,000 to 50,000 synthetic documents, log-log runtime slopes were 1.06 for LSH, 1.11 for the prefix filter and 1.04 for SimHash, against 1.96 for brute force (run to 5,000 documents). LSH missed no pair (lowest recall 1.0000), yet the exact prefix filter was faster at every size: 18.9 s against 36.9 s at 50,000 documents, where signing took 69% of LSH's time. On all 18,846 posts of 20 Newsgroups, LSH found all 235 pairs (recall 1.0000) and SimHash with a 3-bit radius found 0.0894 of them. The two-stage design held, because the prefix filter is also a filter followed by verification, but the hypothesis was partly wrong: LSH was not the cheaper filter. LSH likely pays when signing is cheap relative to the work it saves or when common tokens defeat the prefix filter, as character shingles did; lowering t to 0.5 left the prefix filter faster.

## 2. Introduction & Motivation

Near-duplicate documents add crawling, storage and indexing cost to web search without adding content (Broder et al., 1997; Manku et al., 2007), and Lee et al. (2022) reported that language models trained on deduplicated corpora reproduce training text verbatim far less often. Whole-document hashes find only identical copies, and comparing all n(n - 1)/2 pairs means 1,249,975,000 set intersections at E1's 50,000 documents.

The thesis is that a cheap stage decides where an exact stage spends its time: a first stage names candidate pairs from compact summaries and a second keeps those with true Jaccard similarity of at least t. A false candidate costs one comparison; a missed pair is lost. The planned first stage was MinHash (Broder, 1997) with locality-sensitive hashing (Indyk & Motwani, 1998), banded as in Leskovec et al. (2020, Chapter 3), expected to reach the exact answer at t = 0.7 fastest once brute force is too slow.

The results only partly support that hypothesis. The prefix-filter join (Chaudhuri et al., 2006; Bayardo et al., 2007) was faster than MinHash-LSH at every E1 size and on 20 Newsgroups, as Bayardo et al. (2007) also found. In E1, signing alone outlasted the whole prefix-filter run, whose rarest-shingle prefixes also yielded fewer candidates. Because the prefix filter is itself a filter followed by verification, the thesis holds; the assumption that MinHash-LSH is the cheaper filter failed. The balance can shift: with character 5-shingles (E3), common 5-grams made prefixes unselective and LSH was faster at 2,000 documents, but lowering t to 0.5 still left the prefix filter faster (Appendix C.1). Cheaper signing, streaming data and distributed processing may also favor LSH; none was measured.

**Contributions.**

- A typed Python pipeline with an optional bucket cap and Bloom stage, YAML configuration, 138 pytest tests and tools/reproduce.sh.
- Baselines: brute force, a prefix-filter join with a length filter (Xiao et al., 2008) and 64-bit SimHash with pigeonhole tables (Charikar, 2002; Manku et al., 2007).
- Stage timing of zero-miss LSH against the exact join (E1) and five (b, r) settings checked against the s-curve (E2).
- Experiments on shingles (E3), SimHash (E4), 20 Newsgroups (Lang, 1995; E5), memory (E6), the threshold (E7), and the Bloom stage and bucket cap (E8).
- Failure cases and a revised account of when the cheap stage pays.

**Organization.** Sections 3 to 8 give background, methods and setup; Sections 9 to 11 give results, discussion and conclusion.

## 3. Related Work

### 3.1 Resemblance and MinHash

Broder (1997) defined the resemblance of two documents as the Jaccard coefficient of their shingle sets, a shingle being a contiguous sequence of w tokens. Under a random permutation the minima of A and B coincide with probability |A ∩ B|/|A ∪ B|, so short sketches estimate resemblance; Broder et al. (1997) used them to cluster nearly identical web pages. The fraction of agreeing positions in a signature of independent minima has expected value J (Leskovec et al., 2020, Chapter 3), only approximately with the linear hash functions of Section 5.2.

### 3.2 Locality-sensitive hashing and banding

Indyk and Motwani (1998) defined locality-sensitive hash families, under which close points collide more often than distant ones; one MinHash value is such a family for Jaccard similarity. With the signature split into b bands of r rows, a pair with similarity s becomes a candidate with probability 1 - (1 - s^r)^b, an S-curve steepest near (1/b)^(1/r) (Leskovec et al., 2020, Chapter 3). The default (b, r) = (32, 4) puts this point near 0.42, well below t = 0.7. Verification removes false candidates, but a pair that never becomes a candidate is lost.

### 3.3 SimHash and web-scale near-duplicate detection

Charikar (2002) derived a fingerprint from random-hyperplane rounding whose share of differing bits estimates cosine similarity, not the Jaccard coefficient. Manku et al. (2007) treated web pages whose 64-bit fingerprints differ in at most three bits as near-duplicates and found them with block tables, since fingerprints within d bits agree exactly on at least one of d + 1 blocks. Henzinger (2006) found Charikar's method more precise than Broder's but could report recall only in relative terms; here every method is scored against an exact join.

### 3.4 Exact set-similarity joins

Chaudhuri et al. (2006) built the set-similarity join on prefix filtering: if all sets are sorted by one global token order, two sets with a large enough intersection share a token among the first few elements of each, so joining through these prefixes misses no qualifying pair. Bayardo et al. (2007) described All-Pairs, an exact method indexing only as many rare features per vector as completeness requires, and Xiao et al. (2008) added positional and suffix filters (PPJoin and PPJoin+). The join here (Section 5.5) uses the prefix filter, rarest-first ordering and the size bound J(A, B) <= min(|A|, |B|)/max(|A|, |B|). Added to supply ground truth, it became the exact baseline against which LSH is timed.

### 3.5 Bloom filters, exact duplicates, training-data deduplication and tools

Exact copies need only a hash table keyed on a digest of the normalized text (Cormen et al., 2022, Chapter 11). A Bloom filter (Bloom, 1970) has false positives but no false negatives; the optional exact-copy stage (Section 5.8) confirms each Bloom hit against the digests. Lee et al. (2022) used MinHash and suffix arrays to find many near-duplicates in widely used language-model training datasets, some shared between training and validation splits. Spark's MinHashLSH reports the exact distance of each pair it returns (Apache Software Foundation, n.d.), and datasketch leaves filtering by true similarity to the caller (Zhu, n.d.).

### 3.6 The 20 Newsgroups corpus

The real corpus is the "bydate" version of 20 Newsgroups, Usenet posts generally attributed to Lang (1995), loaded through scikit-learn (Pedregosa et al., 2011). Its loader can remove headers, signature blocks and quoted passages (scikit-learn developers, n.d.), but here all 18,846 posts are loaded in full, because cross-posts, repeated articles and quoting replies were expected to cause most near-duplicates. It is freely available, one library call reproduces it, and the exact join can compute its full ground truth.

<p class="table-caption">Table 1. Methods for finding similar document pairs and how each is used in this project.</p>
| Method (sources) | Kept per document | Pairs examined | Similarity and errors | Role here |
|---|---|---|---|---|
| All-pairs comparison | the full shingle set | all n(n - 1)/2 pairs | exact Jaccard; no errors | baseline at small n; checks the prefix filter |
| Prefix and length filters (Chaudhuri et al., 2006; Bayardo et al., 2007) | the shingle set sorted rarest first | pairs sharing a prefix token and passing the length test | exact Jaccard; no errors | ground truth; exact baseline |
| Positional and suffix filters (Xiao et al., 2008) | the sorted set with token positions | a subset of the prefix-filter candidates | exact Jaccard; no errors | not implemented |
| Digest table and Bloom filter (Cormen et al., 2022; Bloom, 1970) | one digest and a few Bloom bits | none; one lookup per document | identical normalized text only | optional exact-copy stage |
| MinHash with LSH banding (Broder, 1997; Leskovec et al., 2020) | 128 hash values and b band keys | pairs sharing a bucket in at least one band | estimates Jaccard; misses governed by (b, r) | main approximate method |
| SimHash with block tables (Charikar, 2002; Manku et al., 2007) | one 64-bit fingerprint | pairs equal on a block and within the Hamming radius | estimates cosine, not Jaccard | approximate baseline |

### 3.7 The gap this project measures

Collision probabilities (Leskovec et al., 2020; Zhu, n.d.) do not predict how many candidates a given corpus sends to verification or how long signing takes. Bayardo et al. (2007, Section 5.3) timed All-Pairs against LSH tuned to at most 5% false negatives on DBLP and found All-Pairs 1.3 to 6 times faster for Jaccard and 2 to 15 times faster for cosine; for that reason Xiao et al. (2008) did not compare with LSH. This project repeats the comparison on near-duplicate text with LSH tuned to miss nothing, timing each stage and counting the verification work.

All four methods share the shingle sets and are scored against the exact join; brute force is limited to 5,000 documents by the 60 s cap. Recall is reported with the candidates verified, each stage is timed separately, and synthetic and real-corpus results are kept apart. The default threshold is t = 0.7; E7 (Appendix C.1) sweeps t from 0.5 to 0.9.

The hypothesis that LSH would be the cheaper filter was partly wrong. With (b, r) = (32, 4) LSH missed no pair, yet the prefix filter was faster at every E1 size, because signing took 69% of LSH's time at 50,000 documents and the prefix filter verified fewer candidates (Sections 9.1 and 9.8). It also stayed faster at every E7 threshold against a banding matched to that threshold. The E1 result agrees in direction with Bayardo et al. (2007). The prefix filter lost only with character 5-shingles, where nearly every token is common (Section 9.3). Thresholds below 0.5, streaming input and distributed joins were not tested.

## 4. Problem Definition

### 4.1 Input and representation

The input is a corpus D = {d_1, ..., d_n}: a seeded synthetic corpus and all 18,846 posts of 20 Newsgroups (Lang, 1995). Text is lower-cased and split into tokens at each run of characters outside a-z and 0-9.

The shingle set S_i holds the 64-bit blake2b hash of each distinct window of k = 5 consecutive tokens. A document shorter than k tokens gets one shingle for its whole token sequence; one without tokens gets the empty set. E3 also tests k = 3 and 8 and 5-character windows.

Similarity is the Jaccard similarity J(A, B) = |A ∩ B| / |A ∪ B| (Broder, 1997), with J(∅, ∅) = 1 and J = 0 when exactly one set is empty.

### 4.2 Output

With threshold t = 0.7, the first output is

P = {(i, j) : 1 <= i < j <= n and J(S_i, S_j) >= t},

sorted by (i, j), each with its exact Jaccard value. The second is the clusters: connected components of two or more documents in the graph whose edges are P. Every method verifies each candidate exactly, so the reported set F is a subset of P and misses only pairs never proposed.

### 4.3 Constraints

Brute force evaluates all n(n - 1)/2 pairs: 1,249,975,000 at n = 50,000 and 499,999,500,000 at one million documents.

- **Time.** Near-linear in n; brute force, the quadratic baseline, ran up to n = 5,000 under the 60 s cap.
- **Exact output.** No pair with J < t may be reported; an estimate may only choose which pairs are examined.
- **Fixed-size sketches.** 128 MinHash values per document for LSH, one 64-bit fingerprint for SimHash.
- **Reproducibility.** All randomness is seeded with 42; hashes use blake2b, not Python's process-dependent `hash()`.
- **Platform.** One CPython process, standard library and NumPy only; scikit-learn (Pedregosa et al., 2011) only downloads 20 Newsgroups.

Near-linear time assumes |P| is far below n(n - 1)/2, as in every corpus here.

### 4.4 Metrics

Ground truth P comes from the prefix-filter join (Bayardo et al., 2007; Chaudhuri et al., 2006), which matched brute force in every E1 run brute force completed. F is the reported pair set, C the candidates sent to verification.

- **Recall** = |F ∩ P| / |P|, the only quality measure on which a verified method can fall short.
- **Precision** = |F ∩ P| / |F|, 1.0 by verification.
- **Candidate precision** = |C ∩ P| / |C|.
- **Candidates verified** = |C|, the number of exact Jaccard computations.
- **Time.** Median wall-clock seconds of 3 runs, per stage; in E1 each method's total includes one shingling time.
- **Throughput.** Documents per second.
- **Memory.** KiB per document from `tracemalloc`, plus the construction peak, in separate untimed runs.
- **Scaling exponent.** Least-squares slope of log(median time) against log(n); 1 is linear, 2 quadratic.

### 4.5 Performance goals

The planned pipeline, MinHash with LSH banding at (b, r) = (32, 4) plus exact verification, had four goals:

1. Near-linear time: a log-log slope near 1 over 1,000 to 50,000 documents.
2. Recall near 1 at t = 0.7: by the s-curve 1 - (1 - s^r)^b, a pair at similarity 0.7 shares a bucket with probability 0.999847.
3. Precision 1.0, guaranteed by verification.
4. A fixed-size sketch of 128 64-bit values per document.

The implicit hypothesis was that a fixed-size signature that skips most pairs would beat computing P exactly. The proposal tested this only against brute force; the prefix-filter join, added later for ground truth, is a stronger exact baseline, and Section 9 reports whether the hypothesis held against it.

## 5. Algorithms & Data Structures

The stages are implemented in `src/algorithms`, `src/data_structures` and `src/utils/ingest.py`. Notation: n documents, a shingle set S per document, L shingles in total, threshold t (0.7), shingle length k (5) and K = 128 MinHash functions.

### 5.1 Normalization and shingling

`normalize` lowercases the text, maps each run of characters outside a-z and 0-9 to one space, and splits on whitespace. Word shingles are windows of k consecutive tokens (Broder, 1997; Broder et al., 1997), hashed with 8-byte `blake2b` to 64-bit integers because Python's `hash()` is salted per process. A document with fewer than k tokens is one shingle; one without tokens has an empty set.

### 5.2 MinHash signatures

If h orders A ∪ B like a uniformly random permutation, min h(A) = min h(B) exactly when the minimum of the union lies in A ∩ B, which happens with probability J(A, B) (Broder, 1997). `MinHasher` uses K functions h_i(x) = (a_i x + b_i) mod p with p = 2^61 - 1, the universal form of Cormen et al. (2022, Chapter 11), seeded with 42. Since this family is not min-wise independent, the identity is only approximate; E2 tests its consequence, the s-curve of Section 5.3. The estimate J_hat, the share of agreeing positions, is unbiased with standard error sqrt(J(1 - J)/K), largest at J = 0.5, where K = 128 gives 0.0442.

`_mulmod` keeps the products a_i x, up to 122 bits, exact in 64-bit arithmetic (tested against an arbitrary-precision reference), and an empty document gets the sentinel p in every position, so empty sets get the estimates `jaccard` assigns (Section 5.4).

### 5.3 LSH banding and the s-curve

`LSHIndex` splits each signature into b bands of r values (b r = K) and hashes each band with its band number to a bucket key; documents sharing a bucket in any band become a candidate pair (Indyk & Motwani, 1998; Leskovec et al., 2020, Chapter 3). If rows match independently with probability s = J, a band matches with probability s^r, and

P(s) = 1 - (1 - s^r)^b,

an S-shaped curve steepest near s* = (1/b)^(1/r). The default (b, r) = (32, 4) gives s* = 0.420 and P(0.7) = 0.999847; (16, 8) puts s* = 0.707 almost on t, and P(0.7) falls to 0.613. Placing s* below t trades extra verification (P(0.5) = 0.873) for almost no misses at t, since a pair never proposed is lost for good. In E2, across five bandings, the measured candidate rate lay within two binomial standard errors of P(s) in 70 of the 75 similarity bins with at least 10 pairs (Figure 4).

`candidate_pairs` merges all bands so each pair is verified once. A bucket of m documents yields m(m - 1)/2 pairs, so with `max_bucket` (100 in E5 and E8) larger buckets propose nothing, bounding listing at O(b n max_bucket), and their pairs are counted as an upper bound on the loss. The proposal anticipated heavy skew, but on 20 Newsgroups the largest bucket held 11 posts and 0 buckets exceeded the cap (Figure 8).

### 5.4 Exact verification

`jaccard` computes |A ∩ B| / (|A| + |B| - |A ∩ B|), with J = 1 for two empty sets and J = 0 when exactly one is empty. `verify_pairs` keeps the candidates with J >= t, sorted by (i, j). LSH, SimHash and the prefix filter all verify through it, so precision is 1 by construction and recall depends only on the candidate stage. `brute_force_pairs`, which checks all n(n - 1)/2 pairs, is the test reference and runs only in E1; the prefix filter supplies the experiments' ground truth.

### 5.5 The prefix-filter exact join

Following Chaudhuri et al. (2006) and Bayardo et al. (2007), the join sorts every set in one global token order, rarest first, and takes as prefix the first |S| - ceil(t |S|) + 1 tokens, with a 10^-9 guard so that floating-point error cannot shorten the prefix. In index order, document i scans the posting lists of its prefix tokens, records each earlier document j that passes the length filter min(|S|, |T|) >= t max(|S|, |T|), then appends itself to those lists. Every candidate is verified.

Proof sketch. If J(S, T) >= t, then |S ∩ T| >= t |S ∪ T| >= t |S|, so the overlap is at least alpha_S = ceil(t |S|). The common token x earliest in the global order is followed in S by at least alpha_S - 1 other common tokens, so x lies in the first |S| - alpha_S + 1 positions, the prefix of S, and likewise in the prefix of T. The document processed second finds the other on the posting list of x, the pair passes the length filter, and verification returns exactly the brute-force output. A unit test confirms this on 200 random corpora, and in E1 the two agreed at every size brute force reached, up to 5,000 documents.

Running time depends on the token distribution: when most tokens are common, nearly every pair shares a prefix token. With E3's character 5-shingles the join generated 1,486,414 candidates on 2,000 documents, 74% of all pairs. The global order needs a full frequency count before indexing, and the positional and suffix filters of Xiao et al. (2008) are not implemented.

### 5.6 SimHash with pigeonhole block tables

SimHash builds an unweighted 64-bit fingerprint per document from the same shingle values by a per-bit majority vote (Charikar, 2002). This approximates Charikar's random-hyperplane scheme, in which a bit differs with probability theta/pi for the angle theta between the shingle vectors, so Hamming distance follows cosine rather than Jaccard similarity. For equal-size sets with J = 0.7 the cosine is 2J/(1 + J) = 0.824 and the expected distance, 64 arccos(cosine)/pi, is 12.3 bits, well beyond the radii k_bits = 3 (default) and 6; E4 tests the resulting hypothesis that a small radius misses most pairs near t.

Candidates come from the pigeonhole construction of Manku et al. (2007): `block_bounds` cuts the 64 bits into k_bits + 1 blocks, so fingerprints within k_bits bits agree on at least one block and meet in that block's hash table. Bucket-mates within k_bits bits (popcount of their XOR) are verified.

### 5.7 Union-find

A disjoint-set forest with union by size and path halving turns the verified pairs into clusters (Cormen et al., 2022, Chapter 19); these variants keep the amortized O(alpha(n)) bound the textbook proves for union by rank with full path compression. Membership is transitive: pairs A with B and B with C put A, B and C in one cluster even if J(A, C) < t.

### 5.8 Bloom filter exact-duplicate stage

With `exact_prefilter` enabled, a 16-byte `blake2b` digest of each document's normalized tokens is inserted into a Bloom filter (Bloom, 1970) of m_B bits and k_B hash functions by double hashing, sized for n items at false-positive rate f = 0.01. A hit is checked against a dictionary of the digests seen so far, which confirms a copy or rejects a false positive; since that dictionary holds every digest, the filter saves no memory in this design.

Copies skip shingling, signing, indexing and verification. `_expand` restores them, pairing the members of two representatives' groups at the representatives' J and the members within a group at J = 1 when t <= 1, so the sorted output equals that of a run without the stage (tested for all four methods, confirmed in E5 for LSH). E5's Bloom timing omits the normalization and Bloom stage itself, whose cost comes from the E8 ablation (Appendix C.2).

### 5.9 Pseudocode

The first listing condenses `MinHasher`, `LSHIndex`, `BucketTable.pairs`, `verify_pairs` and the clustering step; the second condenses `prefix_candidates` and `prefix_filter_pairs`. Both omit the optional Bloom stage.

```text
MINHASH-LSH-JOIN(docs[0..n-1], k, K, b, r, t, seed, max_bucket)
    p <- 2^61 - 1
    draw A[1..K] from [1, p-1] and B[1..K] from [0, p-1] using seed
    for i <- 0 to n-1
        S[i] <- { BLAKE2B64(w) : w a space-joined window of k tokens of NORMALIZE(docs[i]) }
                                       // one window if fewer than k tokens
        if S[i] is empty: sig[i][1..K] <- p                     // sentinel
        else for h <- 1 to K
            sig[i][h] <- min over x in S[i] of (A[h] * (x mod p) + B[h]) mod p
        for band <- 0 to b-1
            key <- BLAKE2B64(band, sig[i][band*r+1 .. band*r+r])
            append i to table[band][key]
    cand <- empty set; skipped <- 0
    for band <- 0 to b-1
        for each bucket M in table[band] with |M| >= 2
            if max_bucket is set and |M| > max_bucket
                skipped <- skipped + |M|(|M|-1)/2; continue
            add every pair (i, j) of M with i < j to cand
    pairs <- VERIFY(cand, S, t)
    for each (i, j, J) in pairs: UNION(i, j)                    // union-find over 0..n-1
    return pairs, components with at least 2 members

VERIFY(cand, S, t)
    out <- empty list
    for each (i, j) in cand                                     // i < j
        if S[i] and S[j] are both empty: J <- 1
        else q <- |S[i] intersect S[j]|; J <- q / (|S[i]| + |S[j]| - q)
        if J >= t: append (i, j, J) to out
    return out sorted by (i, j)
```

```text
PREFIX-FILTER-JOIN(S[0..n-1], t)
    if t <= 0: return VERIFY(all pairs i < j, S, t)
    if t > 1: return empty list
    cand <- { (i, j) : i < j, S[i] and S[j] both empty }
    df[x] <- number of sets containing token x; index <- empty map
    for i <- 0 to n-1
        if S[i] is empty: continue
        O <- S[i] sorted by (df[x], x)                           // rarest first
        len <- max(1, min(|S[i]|, |S[i]| - ceil(t*|S[i]| - 10^-9) + 1))
        for each token x in O[1..len]
            for each j in index[x]                               // earlier documents
                if min(|S[i]|, |S[j]|) >= t * max(|S[i]|, |S[j]|) - 10^-9
                    add (j, i) to cand                           // length filter passed
        for each token x in O[1..len]: append i to index[x]
    return VERIFY(cand, S, t)
```

### 5.10 Complexity

<p class="table-caption">Table 2. Time and space per stage for n documents, set size |S| (L shingles in total), K hash functions, b bands, C candidates and P verified pairs; every method also keeps the shingle sets, O(L), for verification.</p>
| Stage | Time | Space |
|---|---|---|
| Normalize and shingle | O(k \|d\|) per document of \|d\| tokens | O(\|S\|) per document |
| MinHash signing | O(K \|S\|) per document | K values of 8 bytes (4 for `uint32`) |
| LSH index and candidates | O(K + b) per insertion; O(sum of m^2 over buckets of size m), at most O(b n max_bucket) with the cap | O(b n) bucket entries, O(C) candidates |
| Prefix-filter join | O(L + sum of \|S\| log \|S\|) to count and sort, plus one step per posting entry read; O(n^2) candidates in the worst case | O(L + C) |
| SimHash | O(64 \|S\|) per fingerprint; O((k_bits + 1) n) table fill, plus one XOR and popcount per bucket-mate pair | 64 bits (0.0438 KiB per document as a Python integer in E6) |
| Verification | O(min(\|A\|, \|B\|)) expected per candidate | O(P) |
| Union-find | O((n + P) alpha(n)) amortized | O(n) |
| Bloom prefilter | O(\|d\|) hashing, then O(k_B) per document | m_B bits, about 9.59 n at f = 0.01, plus O(n) digests |
| Brute force | O(n^2 \|S\|) | O(P) |

Both LSH and the prefix filter grew almost linearly in E1, so constant factors decide between them. Signing evaluates K |S| hash values per document, whereas the prefix filter sorts each set once at a cost of order |S| log |S|, and for sets of about 221 shingles log |S| is far smaller than K = 128. Although signing is vectorized NumPy and the prefix filter interpreted Python, at 50,000 documents signing took 25.6 s, 69.4% of LSH's total time including shingling, while the prefix filter's entire index stage took 10.5 s.

## 6. Connection to Course Material (Chapters 1-14)

The course text is Amakobe (2026).

<p class="table-caption">Table 3. CSC 5300 weeks 1 to 14 and where each topic appears in the project.</p>
| Week | Topic | Where it appears in the project |
|---|---|---|
| 1 | Algorithm laboratory setup | Timing harness (`time.perf_counter`) and log-log slopes: brute force 1.96, prefix filter 1.11, LSH 1.06. |
| 2 | Divide and conquer | Not used directly; the prefix filter's merge-based sort, O(m log m). |
| 3 | Data structures | Sets for shingles; dictionaries for the inverted index and the LSH and SimHash tables. |
| 4 | Graph algorithms | Clusters are connected components, found with union-find. |
| 5-6 | Dynamic programming I and II | Not used; Jaccard compares sets, not sequences. |
| 7 | Randomized algorithms | MinHash (Broder, 1997), LSH banding (Leskovec et al., 2020, Chapter 3), SimHash (Charikar, 2002), Bloom filter (Bloom, 1970). The Week 7 module (Amakobe, 2026, Chapter 6) signed with Python integers; with NumPy, signing still took 69% of LSH time at n = 50,000. |
| 8 | Computational complexity | Character 5-shingles at n = 2,000 pushed the prefix filter near its quadratic worst case: 1,486,414 candidates, 74% of all pairs. |
| 9 | Approximation algorithms | No approximation ratio; LSH (Indyk & Motwani, 1998) gives up guaranteed recall, verification keeps precision 1.0. |
| 10 | Network flows | Not used. |
| 11 | String algorithms | Tokenization and shingling; the Week 11 detector scored one pair, the project scores every pair. |
| 12 | Fast transforms | Not used. |
| 13 | Advanced data structures | Union-find with path halving and union by size (Cormen et al., 2022, Chapter 19); the bucket cap of 100 never applied (largest bucket 11). |
| 14 | Capstone launch | The proposal defined the problem, constraints and experiments E1 to E6. |

## 7. System Architecture

<figure><img alt="Figure: Pipeline architecture: approximate candidate generators in blue, exact stages in green, baselines and experiment tooling in beige, input and output in grey." src="https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/docs/architecture.png"><figcaption><strong>Figure 1.</strong> Pipeline architecture: approximate candidate generators in blue, exact stages in green, baselines and experiment tooling in beige, input and output in grey.</figcaption></figure>
Figure 1 maps the pipeline onto the modules below. The key `pipeline.method` selects `lsh`, `simhash`, `prefix` or `brute`; all four share the shingle sets, exact verification at J >= t and the union-find step. The prefix filter, written to supply ground truth, could therefore also be timed as a candidate method; Section 9 reports that it ran faster than LSH at every E1 size.

<p class="table-caption">Table 4. Main modules in FinalProject/src.</p>
| Module | Main class or function | Role |
|---|---|---|
| `algorithms/shingling.py`, `minhash.py` | `shingle_tokens`, `MinHasher` | blake2b-hashed word or character k-shingles; MinHash signatures |
| `algorithms/lsh.py` | `LSHIndex` | banding, bucket tables, candidate pairs, s-curves |
| `algorithms/prefix_filter.py` | `prefix_filter_pairs` | exact join with rarest-first prefixes and the length filter |
| `algorithms/simhash.py` | `fingerprints`, `candidate_pairs` | 64-bit fingerprints; pairs within the Hamming radius |
| `algorithms/verify.py`, `pipeline.py` | `verify_pairs`, `NearDupPipeline` | exact verification, brute-force baseline, stage timing |
| `data_structures/` | `BloomFilter`, `BucketTable`, `UnionFind` | Bloom stage, band buckets with the `max_bucket` cap, clustering |
| `utils/` | `run_experiments`, `build_report` | configuration, datasets, E1 to E8, metrics, charts and tables |
| `main.py` | `main` | command-line interface with five subcommands |

**Data flow of one run.** `NearDupPipeline.run` lowercases each text and splits it into a-z and 0-9 tokens; the optional Bloom stage (Bloom, 1970) sets exact copies aside. The remaining documents are shingled and, for `lsh` and `simhash`, signed; the index stage lists candidate pairs, while brute force compares every pair. Verification keeps the candidates with J >= t, each set-aside copy rejoins its original at J = 1, and union-find forms the clusters (Cormen et al., 2022, Chapter 19). Every stage is timed with `time.perf_counter`; parameters come from `configs/default.yaml` (Appendix E).

**Reproducibility.** The seed (42 by default) drives the generator, the MinHash coefficients and the Bloom hash key, and shingles, band keys and Bloom positions use blake2b rather than Python's salted `hash()`; no count differed among the 3 trials of any timed setting. `tools/reproduce.sh` runs the whole chain from the tests and experiments to the report PDF and slides. A full run of E1 to E6 took 18.6 minutes, and E7 and E8 a further 100 s and 94 s.

## 8. Experimental Setup

### 8.1 Hardware and software

All experiments ran sequentially on one machine. The table shows the last record of `results/raw/environment.csv`, which apart from its timestamp matches the E1 to E6 run.

<p class="table-caption">Table 5. Hardware and software (results/raw/environment.csv).</p>
| Item | Value |
|---|---|
| Platform | macOS-27.2.1-arm64-arm-64bit |
| Machine | arm64 arm |
| Logical CPUs (os.cpu_count) | 12 |
| Memory | 64 GiB |
| Interpreter | CPython 3.12.4 |
| NumPy, pandas, matplotlib | 2.5.2, 3.0.5, 3.11.1 |
| scikit-learn | 1.9.0 |
| Seed, trials, cap | 42, 3, 60 s |

NumPy computes the signatures and fingerprints; the rest is single-threaded CPython, so the cost of signing relative to verification in Section 9 may differ in compiled code.

### 8.2 Datasets

**Synthetic corpus.** From the seed, `utils/synthetic.py` builds 5,000 pseudo-words with Zipf-like probabilities and base documents of 150 to 300 words. A quarter of the bases receive one to three variants, in which each word, at a rate drawn from [0.02, 0.15], is replaced, followed by an inserted word, or deleted. At n = 50,000 a document holds 221 distinct 5-word shingles on average. An edited copy can fall below t, so evaluation uses the exact pair set, not the planting.

**20 Newsgroups.** The "bydate" release holds 18,846 Usenet posts (Lang, 1995), fetched with scikit-learn's `fetch_20newsgroups(subset="all", remove=())` (Pedregosa et al., 2011). Headers, signatures and quoted text are kept, because cross-posting, quoting and reposting are expected to be the main sources of genuine near-duplicates, although the scikit-learn documentation advises removing them for topic classification (scikit-learn developers, n.d.).

### 8.3 Parameters and protocol

Default runs use word shingles with k = 5, 128 hash functions with uint64 signatures, (b, r) = (32, 4), t = 0.7, no bucket cap, SimHash radius 3, no Bloom stage and seed 42. Each timed setting runs 3 trials; the tables keep the median, minimum and maximum time and the first trial's counts.

Each trial shingles the documents once and passes the sets to every method, so a total is the shared shingling time plus the method's own stages. The recorded total of the E5 Bloom variant omits the Bloom stage and its normalization, a gap found after the run, so it is not evidence of a saving; the re-run E8 includes that time.

Recall is measured against the exact pairs with J >= t from the prefix-filter join (Chaudhuri et al., 2006; Bayardo et al., 2007), which matched brute force in the tests on corpora from 200 seeds and in E1 up to n = 5,000. E6 measures `tracemalloc` memory in untimed runs; the E1 slopes are least-squares fits of log median time against log n.

### 8.4 Caps

Each run is limited to 60 s. In E1 brute force is skipped where its previous median time times (n / n_prev)^2 predicts more than 60 s, and E3 records the same extrapolation for the exact join. No measured run exceeded the limit, so every entry below is a prediction.

<p class="table-caption">Table 6. Caps (results/processed/caps.csv, limit 60 s per run).</p>
| Experiment | Setting | Size not run | Predicted s | Basis |
|---|---|---:|---:|---|
| E1 | brute force | 10,000 | 164 | 40.9 s at n = 5,000 |
| E3 | exact join, character 5-shingles | 10,000 | 996 | 39.8 s at n = 2,000, 1,486,414 candidates (74% of all pairs) |
| E2, E4 to E8 | none | | | no cap needed |

The E3 entry concerns the ground-truth join, not LSH, which on the same documents took 6.15 s including shingling and found every exact pair. The pseudo-words likely share few syllables, so even rare character 5-grams occur in many documents; hence E3 compares the two shingle types at n = 2,000 only.

### 8.5 Experiments overview

E1 to E6 are the proposal's experiments, adjusted during the work; E7 and E8 were added in the final week and are reported in Appendix C.

<p class="table-caption">Table 7. The experiments.</p>
| ID | Question | Data and sizes | Varied | Measured |
|---|---|---|---|---|
| E1 | How does each method scale? | synthetic, 1,000 to 50,000 | the four methods | stage times, recall, slope |
| E2 | What does recall cost in verification work? | synthetic, 10,000 | (b, r) with b r = 128 | candidates, recall |
| E3 | Does the shingle definition matter? | synthetic, 10,000 and 2,000 | word k = 3, 5, 8; character k = 5 | exact pairs, LSH recall |
| E4 | Which approximate method finds the Jaccard pairs? | synthetic, 10,000; 20 Newsgroups | LSH; SimHash radius 3 and 6 | recall, candidate precision |
| E5 | Does the pipeline hold on real text? | 20 Newsgroups | LSH alone, `max_bucket` 100, Bloom stage | recall, bucket sizes, clusters |
| E6 | What does each structure cost in memory? | synthetic, 10,000 and 50,000 | shingle sets, signatures, fingerprints | KiB per document |
| E7 | At which threshold does LSH start to pay? | synthetic, 10,000 | t = 0.5 to 0.9 | prefix-filter and LSH time, LSH recall |
| E8 | What do the optional stages cost and save? | synthetic, 10,000 | Bloom stage, `max_bucket` 100, both | time, recall |

## 9. Results & Evaluation

A time is the median over 3 seeded trials of the summed stage times from shingling through clustering. Recall is measured against the exact prefix-filter join, whose times in E2 to E5 are single runs on prebuilt shingle sets, without shingling. Every method verifies candidates with exact Jaccard similarity, so no reported pair fell below t.

### 9.1 E1 Scaling

**Question.** How does running time grow from 1,000 to 50,000 documents, and does the prefix filter return the same pairs as brute force?

<figure><img alt="Figure: E1 median end-to-end seconds against corpus size (log-log); bars span the fastest and slowest trial, and the legend gives each fitted slope." src="https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e1_runtime_vs_n.png"><figcaption><strong>Figure 2.</strong> E1 median end-to-end seconds against corpus size (log-log); bars span the fastest and slowest trial, and the legend gives each fitted slope.</figcaption></figure>
<p class="table-caption">Table 8. E1 median end-to-end seconds on the synthetic corpus, exact pair counts and fitted log-log slopes.</p>
| n | Exact pairs | Brute force | Prefix filter | MinHash-LSH (32, 4) | SimHash (radius 3) |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 63 | 1.75 | 0.256 | 0.585 | 0.188 |
| 2,500 | 152 | 10.3 | 0.663 | 1.51 | 0.500 |
| 5,000 | 331 | 40.9 | 1.43 | 3.01 | 0.942 |
| 10,000 | 517 | not run | 3.12 | 6.34 | 2.00 |
| 20,000 | 1,226 | not run | 6.88 | 13.1 | 4.21 |
| 50,000 | 2,546 | not run | 18.9 | 36.9 | 10.9 |
| Slope | | 1.96 | 1.11 | 1.06 | 1.04 |

**Interpretation.** Brute force grew with a slope of 1.96, near quadratic, and its projected 164 s at n = 10,000 exceeded the 60 s cap (Figure 2); wherever it ran, the prefix filter returned identical pairs, supporting its use as ground truth beyond n = 5,000. LSH missed no pair (lowest recall 1.0000), while SimHash was fastest but recalled only 0.0159 to 0.0329. The central result is that the exact prefix filter beat LSH at all six sizes, by a factor of 1.95 at n = 50,000, and at every size its slowest trial finished before the fastest LSH trial.

### 9.2 E2 Recall against verification work

**Question.** With 128-value signatures, how many candidates does each banding (b, r) send to exact verification, and what recall does that work return?

<div class="fig2"><figure><img alt="Figure: E2 recall against candidate pairs verified (log scale), one point per banding; the dotted line marks the true-pair count." src="https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e2_candidates_vs_recall.png"><figcaption><strong>Figure 3.</strong> E2 recall against candidate pairs verified (log scale), one point per banding; the dotted line marks the true-pair count.</figcaption></figure><figure><img alt="Figure: E2 measured candidate share per 0.05-wide Jaccard bin (points) against 1 - (1 - s^r)^b (lines), for the five bandings." src="https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e2_s_curves.png"><figcaption><strong>Figure 4.</strong> E2 measured candidate share per 0.05-wide Jaccard bin (points) against 1 - (1 - s^r)^b (lines), for the five bandings.</figcaption></figure></div>
<p class="table-caption">Table 9. E2 banding sweep on 10,000 synthetic documents with 517 exact pairs; P(J = 0.7) is 1 - (1 - 0.7^r)^b, and all bandings share one signing time of 4.35 s.</p>
| (b, r) | (1/b)^(1/r) | P(J = 0.7) | Candidates | Recall | Candidate precision | Verify s | Total s |
|---|---:|---:|---:|---:|---:|---:|---:|
| (64, 2) | 0.125 | 1.000 | 4,520 | 1.0000 | 0.114 | 0.0420 | 7.08 |
| (32, 4) | 0.420 | 0.9998 | 2,562 | 1.0000 | 0.202 | 0.0285 | 6.63 |
| (16, 8) | 0.707 | 0.6133 | 730 | 0.8627 | 0.611 | 0.00802 | 6.28 |
| (8, 16) | 0.878 | 0.02628 | 135 | 0.2515 | 0.963 | 0.00162 | 6.21 |
| (4, 32) | 0.958 | 0.00004418 | 10 | 0.0193 | 1.000 | 0.000134 | 6.09 |

**Interpretation.** The default (32, 4) reached recall 1.0000 with 4.96 candidates per true pair; (64, 2) needed 1.76 times as many for the same recall, and (16, 8) cut them 3.51-fold but lost 71 true pairs (Figure 3). The exact join on the same documents (1.67 s) took less time than signing alone. Against the s-curve of Section 5.3 (Leskovec et al., 2020), 70 of the 75 bins with at least 10 pairs fell within two binomial standard errors (Figure 4), consistent with chance for this many bins; the largest departure, 3.7 standard errors at (b, r) = (8, 16), is unexplained.

### 9.3 E3 Shingle size

**Question.** How do word k-shingles (k = 3, 5, 8) and character 5-shingles change the exact pair set, and does MinHash-LSH still recover it?

<figure><img alt="Figure: E3 exact pairs and MinHash-LSH pairs per shingle setting, with LSH recall above each bar; word shingles at 10,000 documents, word and character shingles at 2,000." src="https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e3_shingle_size.png"><figcaption><strong>Figure 5.</strong> E3 exact pairs and MinHash-LSH pairs per shingle setting, with LSH recall above each bar; word shingles at 10,000 documents, word and character shingles at 2,000.</figcaption></figure>
<p class="table-caption">Table 10. E3 shingle settings on the synthetic corpus.</p>
| n | Shingles | k | Shingles per document | Exact pairs | LSH pairs | Recall | Exact join s | LSH s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | word | 3 | 223 | 1,224 | 1,224 | 1.0000 | 1.88 | 7.96 |
| 10,000 | word | 5 | 222 | 517 | 517 | 1.0000 | 1.55 | 8.27 |
| 10,000 | word | 8 | 219 | 195 | 195 | 1.0000 | 1.94 | 8.05 |
| 2,000 | word | 3 | 222 | 290 | 290 | 1.0000 | 0.616 | 1.64 |
| 2,000 | word | 5 | 220 | 121 | 121 | 1.0000 | 0.408 | 1.66 |
| 2,000 | word | 8 | 217 | 37 | 37 | 1.0000 | 0.622 | 1.68 |
| 2,000 | character | 5 | 1,023 | 927 | 927 | 1.0000 | 39.8 | 6.15 |

**Interpretation.** Shingle length changes the answer, not only its cost (Figure 5): one edited word changes all k windows containing it, so word 8-shingles gave far fewer exact pairs than word 3-shingles, while character 5-shingles gave more than word 5-shingles. LSH recovered every exact pair in all 7 settings. With character shingles the exact join's filters passed 74% of all pairs as candidates, so this setting ran at 2,000 documents only, where LSH was faster even with shingling included; a likely but unmeasured cause is the generator's small syllable inventory, which makes almost every character 5-gram common and defeats rarest-first prefixes (Bayardo et al., 2007).

### 9.4 E4 MinHash-LSH vs SimHash

**Question.** What share of the pairs with J >= 0.7 does SimHash recover at Hamming radius 3, the setting of Manku et al. (2007), and at radius 6, and at what cost relative to MinHash-LSH?

<div class="fig2"><figure><img alt="Figure: E4 recall and candidate precision of MinHash-LSH (32, 4) and SimHash at radius 3 and 6, on both corpora." src="https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e4_recall_precision.png"><figcaption><strong>Figure 6.</strong> E4 recall and candidate precision of MinHash-LSH (32, 4) and SimHash at radius 3 and 6, on both corpora.</figcaption></figure><figure><img alt="Figure: E4 median seconds per stage for each method, on both corpora." src="https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e4_time.png"><figcaption><strong>Figure 7.</strong> E4 median seconds per stage for each method, on both corpora.</figcaption></figure></div>
<p class="table-caption">Table 11. E4 MinHash-LSH against SimHash; the synthetic corpus contains 517 exact pairs and 20 Newsgroups 235.</p>
| Dataset | Method | Candidates | Pairs found | Recall | Candidate precision | Median s |
|---|---|---:|---:|---:|---:|---:|
| Synthetic | MinHash-LSH (32, 4) | 2,562 | 517 | 1.0000 | 0.202 | 8.36 |
| Synthetic | SimHash, radius 3 | 11 | 11 | 0.0213 | 1.000 | 2.21 |
| Synthetic | SimHash, radius 6 | 81 | 74 | 0.1431 | 0.914 | 2.55 |
| 20 Newsgroups | MinHash-LSH (32, 4) | 3,184 | 235 | 1.0000 | 0.074 | 22.4 |
| 20 Newsgroups | SimHash, radius 3 | 21 | 21 | 0.0894 | 1.000 | 6.01 |
| 20 Newsgroups | SimHash, radius 6 | 74 | 70 | 0.2979 | 0.946 | 6.59 |

**Interpretation.** Nearly all SimHash candidates were true pairs, but radius 3 recovered only 0.0213 of the synthetic pairs and 0.0894 of the 20 Newsgroups pairs, and radius 6 still missed most (Figure 6). A fingerprint bit differs with probability θ/π for vectors at angle θ (Charikar, 2002), and for two equally large sets J = 0.7 means a cosine of 2J/(1 + J) = 0.824, about 12.3 differing bits of 64, outside both radii. SimHash was faster, mostly in signing (Figure 7).

### 9.5 E5 20 Newsgroups

**Question.** On all 18,846 posts of 20 Newsgroups (Lang, 1995), with headers kept, does MinHash-LSH still find every exact pair, and does shared boilerplate produce oversized buckets?

<div class="fig2"><figure><img alt="Figure: E5 number of LSH buckets of each size across all 32 bands (log-log), with the cap max_bucket = 100 dashed." src="https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e5_bucket_sizes.png"><figcaption><strong>Figure 8.</strong> E5 number of LSH buckets of each size across all 32 bands (log-log), with the cap max_bucket = 100 dashed.</figcaption></figure><figure><img alt="Figure: E5 near-duplicate cluster sizes for uncapped MinHash-LSH and for the exact join." src="https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e5_cluster_sizes.png"><figcaption><strong>Figure 9.</strong> E5 near-duplicate cluster sizes for uncapped MinHash-LSH and for the exact join.</figcaption></figure></div>
<p class="table-caption">Table 12. E5 runs on all 18,846 posts of 20 Newsgroups, which hold 235 exact pairs at J >= 0.7.</p>
| Run | Candidates | Pairs | Recall | Clusters | Largest bucket | Skipped pairs | Median s |
|---|---:|---:|---:|---:|---:|---:|---:|
| LSH, no cap | 3,184 | 235 | 1.0000 | 185 | 11 | 0 | 23.9 |
| LSH, max_bucket = 100 | 3,184 | 235 | 1.0000 | 185 | 11 | 0 | 23.1 |
| LSH with Bloom stage | 3,178 | 235 | 1.0000 | 185 | 11 | 0 | 23.3 (a) |

(a) Excludes text normalization and the Bloom pass, a timing gap fixed for E8 (Appendix C.2), so it is not comparable with the other rows.

**Interpretation.** LSH recovered every exact pair, with clusters matching the exact join's size for size (Figure 9), but was less selective on real text (13.55 candidates per true pair against 4.96 in E2), and the exact join was again faster: 6.89 s against 19.3 s for the LSH stages after shingling. The skewed buckets the proposal expected did not appear (Figure 8): 587,059 of 594,672 buckets held a single post and the largest stayed under the cap, so the capped run gave identical output. The Bloom stage found 3 exact copies, the exact digest check caught its 23 false positives, and the final pairs were unchanged.

### 9.6 E6 Memory

**Question.** How much memory per document does each structure retain once built?

<figure><img alt="Figure: E6 retained memory per document for each structure at 10,000 and 50,000 synthetic documents (log scale)." src="https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e6_memory_per_doc.png"><figcaption><strong>Figure 10.</strong> E6 retained memory per document for each structure at 10,000 and 50,000 synthetic documents (log scale).</figcaption></figure>
<p class="table-caption">Table 13. E6 memory per document in KiB on the synthetic corpus (tracemalloc); retained stays allocated after building, and peak adds build temporaries.</p>
| Structure | Retained, n = 10,000 | Retained, n = 50,000 | Peak, n = 10,000 | Peak, n = 50,000 |
|---|---:|---:|---:|---:|
| Shingle sets (Python sets of 64-bit integers) | 16.0 | 16.0 | 16.0 | 16.0 |
| MinHash signature, uint64, 128 values | 1.00 | 1.00 | 1.22 | 1.04 |
| MinHash signature, uint32, 128 values | 0.500 | 0.500 | 0.720 | 0.544 |
| SimHash fingerprint (Python integer) | 0.0434 | 0.0438 | 0.0732 | 0.0498 |

**Interpretation.** The shingle sets dominate (Figure 10): at n = 50,000 they take 16.0 times the memory of a uint64 signature, because each 8-byte value also pays for a Python integer object and a hash-table slot; uint32 halves the signatures, and fingerprints are smaller still. Since verification needs the shingle sets, LSH's signatures and bucket tables add to that memory rather than replace it.

### 9.7 Comparison to baselines

<p class="table-caption">Table 14. MinHash-LSH (32, 4) against the three baselines; times are synthetic-corpus medians.</p>
| Method | Output | Median s, n = 5,000 | Median s, n = 50,000 | Candidates verified, n = 50,000 | Recall, synthetic | Recall, 20 Newsgroups |
|---|---|---:|---:|---:|---:|---:|
| Brute force | exact | 40.9 | not run | all 1,249,975,000 pairs (not run) | exact | not run |
| Prefix filter | exact | 1.43 | 18.9 | 7,063 | exact | exact |
| MinHash-LSH (32, 4) | approximate | 3.01 | 36.9 | 13,504 | 1.0000 at every size | 1.0000 |
| SimHash (radius 3) | approximate | 0.942 | 10.9 | 55 | 0.0159 to 0.0329 | 0.0894 |

**Interpretation.** At n = 5,000 brute force was 28.7 times slower than the prefix filter and 13.6 times slower than LSH, and both ratios grew with n. The prefix filter, added only to supply ground truth, gave the exact answer, ran faster than LSH and verified fewer candidates at every size (2.77 per true pair at n = 50,000, against 5.30 for LSH), so LSH's reduction in verification work was a gain only relative to brute force; SimHash was cheapest but found few pairs. This agrees in direction with Bayardo et al. (2007), whose exact All-Pairs join outran LSH tuned to at most 5% false negatives. The hypothesis was therefore partly wrong: a filter in front of exact verification was essential, but MinHash-LSH was not the cheapest such filter, since on both corpora at t = 0.7 the exact prefix filter did the same job in less time.

### 9.8 Performance analysis

<div class="fig2"><figure><img alt="Figure: E1 median seconds per stage at n = 50,000 for the prefix filter, MinHash-LSH and SimHash, with the sum of stage medians at each bar's end." src="https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e1_stage_breakdown.png"><figcaption><strong>Figure 11.</strong> E1 median seconds per stage at n = 50,000 for the prefix filter, MinHash-LSH and SimHash, with the sum of stage medians at each bar's end.</figcaption></figure><figure><img alt="Figure: E1 throughput in documents per second against corpus size (log-log)." src="https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e1_throughput.png"><figcaption><strong>Figure 12.</strong> E1 throughput in documents per second against corpus size (log-log).</figcaption></figure></div>
<p class="table-caption">Table 15. E1 median seconds per stage at n = 50,000; totals are in the E1 table.</p>
| Method | Shingle | Sign | Index / candidates | Verify | Cluster |
|---|---:|---:|---:|---:|---:|
| Prefix filter | 8.27 | not used | 10.5 | 0.0714 | 0.00831 |
| MinHash-LSH (32, 4) | 8.27 | 25.6 | 2.10 | 0.132 | 0.00943 |
| SimHash (radius 3) | 8.27 | 2.38 | 0.0706 | 0.000633 | 0.00774 |

<p class="table-caption">Table 16. E1 throughput in documents per second at n = 1,000 and at the largest size each method ran; slopes are in the E1 table.</p>
| Method | Largest n | Documents/s at n = 1,000 | Documents/s at largest n |
|---|---:|---:|---:|
| Brute force | 5,000 | 572 | 122 |
| Prefix filter | 50,000 | 3,904 | 2,650 |
| MinHash-LSH (32, 4) | 50,000 | 1,710 | 1,357 |
| SimHash (radius 3) | 50,000 | 5,311 | 4,593 |

**Fitted slopes and throughput.** Brute force lost throughput sharply, while the filtered methods, with least-squares log-log slopes a little above 1, lost it only gradually (Figure 12). Taken at face value, the fits imply that the prefix filter's lead shrinks as n grows, but it held at every size measured.

**Stage breakdown and the cost of signing.** At n = 50,000, shingling, shared by all methods, was 22% of LSH's total and MinHash signing (Broder, 1997) took 69% (Figure 11); the prefix filter does no signing, and its index stage took 56% of its time. Verification, the work the cheap stage is meant to reduce, took well under a second for every method, so there was little to save.

**Variation between experiments.** The default LSH run on the same 10,000 documents took 6.34 s in E1, 8.27 s in E3 and 8.36 s in E4, so stage times are compared only within one experiment.

**When the cheap stage pays.** A cheap stage saves time only when it costs less per document than the exact work it removes. With word shingles at t = 0.7, LSH's signing alone took longer than the whole prefix-filter run, shingling included, at every E1 size; the one measured exception is the character-shingle setting of E3. In E7 (Appendix C.1), with a banding matched to each t, the prefix filter stayed faster from t = 0.9 down to t = 0.5, though LSH's time over the prefix filter's after shingling fell from 3.92 to 2.49 and the matched bandings recalled only 0.7391 to 0.8958 of the pairs. Settings that should favor LSH, such as signing in compiled code, thresholds below 0.5, streaming input and distributed corpora, were not measured; Section 10 discusses them.

## 10. Discussion

The measurements support the organizing idea, that a cheap stage decides where an exact stage spends its time, but not the plan built on it: verification was minor in both LSH and the prefix filter, and the cost of producing candidates decided which was faster.

### 10.1 Strengths

**Exact ground truth.** Exact verification admits no pair below t, and recall is measured against the exact pair set. The prefix filter matched brute force pair for pair wherever both ran and cannot skip a qualifying pair (Bayardo et al., 2007; Chaudhuri et al., 2006), so it is the reference at 50,000 documents and on 20 Newsgroups (Lang, 1995).

**Checked theory.** The s-curve 1 - (1 - s^r)^b (Leskovec et al., 2020, Chapter 3) was tested rather than assumed: 70 of the 75 comparable bins fell within two binomial standard errors of it (Figure 4).

**Instrumentation and reproducibility.** Per-stage timing (Figure 11) showed which stage separated the methods. Counts were identical in all 3 trials of E1, and seed 42, one configuration file (Appendix E), 138 tests (Appendix D) and tools/reproduce.sh regenerate them exactly.

### 10.2 Weaknesses

**The central hypothesis was partly wrong.** The proposal assumed that removing exact comparisons would make the pipeline fast. That held against brute force but not against a strong exact method: with word 5-shingles at t = 0.7, LSH needed 1.95 times the prefix filter's time at 50,000 documents (Section 9.1) and was also slower after shingling on 20 Newsgroups (Section 9.5). Bayardo et al. (2007) found the same direction with LSH allowing at most 5% false negatives; here it was tuned for full recall. Signing alone outlasted the complete prefix-filter run. A further, unmeasured cause is probably the generator's Zipf-like vocabulary, under which rarest-first prefixes probe short inverted lists.

**Implementation and banding.** Neither the NumPy signer nor the dictionary-based prefix filter is tuned compiled code, so counts and slopes transfer better than seconds. No banding avoids the signing cost, since all bandings index the same signatures, and (16, 8), with its threshold near t, lost pairs (Figure 3). The exact-join times of E2 to E5 are single cached runs, so the comparison rests on E1 and E7, which use medians of 3 trials.

**Expectations that did not hold.** The prefix filter, added to supply ground truth, became the fastest full-recall method on word shingles. Skewed buckets did not occur on 20 Newsgroups (Figure 8), and in E8 (Appendix C) the synthetic corpus gave the Bloom stage and the bucket cap nothing to remove. SimHash approximates angular, not Jaccard, similarity (Charikar, 2002) and recovered at most 30% of the Jaccard pairs on 20 Newsgroups (Figure 6).

**Where LSH still makes sense.** The prefix filter needs rare tokens. On character 5-shingles (E3) the exact join verified 74% of all pairs at 2,000 documents and took longer than the complete LSH run, which found every pair (Figure 5). Lower thresholds lengthen the prefixes, but E7 (Appendix C) found the prefix filter still faster from t = 0.5 to 0.9. Streams and distributed jobs such as Spark's MinHash similarity join (Apache Software Foundation, n.d.) favor LSH by design, since it signs each document independently while the prefix filter needs a corpus-wide token order; neither was measured.

### 10.3 Limitations

All runs used one Python process on one arm64 Mac (CPython 3.12.4). Beyond 5,000 documents exactness rests on the prefix-filter proof, and the costs of brute force at 10,000 documents and of the character-shingle exact join at 10,000 documents are quadratic extrapolations. Only E7 varied t, and only E3 varied the shingles. The generator lacks the templates and quoted replies of real text, and the real corpus has only 235 qualifying pairs. Memory figures from tracemalloc include Python's per-object overhead, and the SimHash fingerprints were unweighted.

### 10.4 Future work

- **Faster signing:** a compiled kernel fusing hashing and the running minimum, and shorter signatures, since (32, 4) had recall to spare.
- **Lower thresholds:** extend E7 below t = 0.5 and to 20 Newsgroups.
- **Streaming and distributed runs,** including prefix selectivity under a token order fixed on early documents.
- **Positional filtering** (Xiao et al., 2008) for character shingles.
- **On-demand verification** keeping only signatures in memory (Figure 10).
- **A templated web corpus** (Henzinger, 2006) to test the bucket cap on real data.

## 11. Conclusion

The project built a near-duplicate detection pipeline of shingling, MinHash signing, LSH banding, exact verification and union-find clustering (Cormen et al., 2022, Chapter 19) and compared it with brute force, a prefix-filter join and SimHash on identical shingles.

With the (32, 4) banding LSH found every qualifying pair, and both LSH and the prefix filter scaled close to linearly (Figure 2). On word shingles the prefix filter was nevertheless faster because of the signing cost; on character shingles the order reversed.

The thesis held in a different form from the one planned. The prefix and length filters are themselves a cheap stage that cannot lose a pair, and when tokens are rare they select candidates more cheaply than signatures do. MinHash-LSH earned its signing cost in the one measured setting with common tokens; streaming, distributed workloads and lower thresholds remain hypotheses. The original hypothesis was wrong in assuming that the approximate stage is generally the cheaper one.

The practical lesson is to build the strongest exact baseline early and time every stage.

## 12. References

Amakobe, M. (2026). *Advanced computational algorithms: Concepts, complexity, and applied projects* (2nd ed.). Global Data Science Institute. https://proff-amakobe.github.io/oer-books/advanced-algorithms-book/

Apache Software Foundation. (n.d.). *Extracting, transforming and selecting features: Locality sensitive hashing* (Version 4.3.0) [Software documentation]. Apache Spark. Retrieved November 29, 2026, from https://spark.apache.org/docs/latest/ml-features.html#locality-sensitive-hashing

Bayardo, R. J., Ma, Y., & Srikant, R. (2007). Scaling up all pairs similarity search. In *Proceedings of the 16th International Conference on World Wide Web* (pp. 131-140). Association for Computing Machinery. https://doi.org/10.1145/1242572.1242591

Bloom, B. H. (1970). Space/time trade-offs in hash coding with allowable errors. *Communications of the ACM*, *13*(7), 422-426. https://doi.org/10.1145/362686.362692

Broder, A. Z. (1997). On the resemblance and containment of documents. In *Proceedings: Compression and Complexity of SEQUENCES 1997* (pp. 21-29). IEEE Computer Society. https://doi.org/10.1109/SEQUEN.1997.666900

Broder, A. Z., Glassman, S. C., Manasse, M. S., & Zweig, G. (1997). Syntactic clustering of the Web. *Computer Networks and ISDN Systems*, *29*(8-13), 1157-1166. https://doi.org/10.1016/S0169-7552(97)00031-7

Charikar, M. S. (2002). Similarity estimation techniques from rounding algorithms. In *Proceedings of the 34th Annual ACM Symposium on Theory of Computing* (pp. 380-388). Association for Computing Machinery. https://doi.org/10.1145/509907.509965

Chaudhuri, S., Ganti, V., & Kaushik, R. (2006). A primitive operator for similarity joins in data cleaning. In *22nd International Conference on Data Engineering (ICDE'06)* (p. 5). IEEE. https://doi.org/10.1109/ICDE.2006.9

Cormen, T. H., Leiserson, C. E., Rivest, R. L., & Stein, C. (2022). *Introduction to algorithms* (4th ed.). MIT Press.

Henzinger, M. (2006). Finding near-duplicate web pages: A large-scale evaluation of algorithms. In *Proceedings of the 29th Annual International ACM SIGIR Conference on Research and Development in Information Retrieval* (pp. 284-291). Association for Computing Machinery. https://doi.org/10.1145/1148170.1148222

Indyk, P., & Motwani, R. (1998). Approximate nearest neighbors: Towards removing the curse of dimensionality. In *Proceedings of the 30th Annual ACM Symposium on Theory of Computing* (pp. 604-613). Association for Computing Machinery. https://doi.org/10.1145/276698.276876

Lang, K. (1995). NewsWeeder: Learning to filter netnews. In A. Prieditis & S. Russell (Eds.), *Machine learning proceedings 1995: Proceedings of the Twelfth International Conference on Machine Learning* (pp. 331-339). Morgan Kaufmann. https://doi.org/10.1016/B978-1-55860-377-6.50048-7

Lee, K., Ippolito, D., Nystrom, A., Zhang, C., Eck, D., Callison-Burch, C., & Carlini, N. (2022). Deduplicating training data makes language models better. In *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)* (pp. 8424-8445). Association for Computational Linguistics. https://doi.org/10.18653/v1/2022.acl-long.577

Leskovec, J., Rajaraman, A., & Ullman, J. D. (2020). *Mining of massive datasets* (3rd ed.). Cambridge University Press. https://doi.org/10.1017/9781108684163

Manku, G. S., Jain, A., & Das Sarma, A. (2007). Detecting near-duplicates for web crawling. In *Proceedings of the 16th International Conference on World Wide Web* (pp. 141-150). Association for Computing Machinery. https://doi.org/10.1145/1242572.1242592

Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, E. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, *12*(85), 2825-2830. https://jmlr.org/papers/v12/pedregosa11a.html

scikit-learn developers. (n.d.). *The 20 newsgroups text dataset* (Version 1.9.1) [User guide section 9.2.2]. scikit-learn. Retrieved December 6, 2026, from https://scikit-learn.org/stable/datasets/real_world.html#newsgroups-dataset

Xiao, C., Wang, W., Lin, X., & Yu, J. X. (2008). Efficient similarity joins for near duplicate detection. In *Proceedings of the 17th International Conference on World Wide Web* (pp. 131-140). Association for Computing Machinery. https://doi.org/10.1145/1367497.1367516

Zhu, E. (n.d.). *MinHash LSH* (Version 2.0.0) [Software documentation]. datasketch. Retrieved November 29, 2026, from https://ekzhu.github.io/datasketch/lsh.html

## Appendix A. Derivations

A.1, A.2, A.4 and A.5 assume ideal random hashing and state where `src/` departs from it; the lemma in A.3 holds exactly.

### A.1 MinHash collision probability

For nonempty finite sets A and B and a uniformly random permutation σ,

Pr[min σ(A) = min σ(B)] = |A ∩ B| / |A ∪ B| = J(A, B).

Let x* be the element of A ∪ B with the smallest image; each element of A ∪ B is x* with probability 1 / |A ∪ B|. The minima agree exactly when x* lies in A ∩ B; if it lies in only one set, the other set's minimum is strictly larger (Broder, 1997; Leskovec et al., 2020, Chapter 3). Over K independent permutations the fraction of agreements has mean J and variance J(1 - J) / K; for K = 128 and J = 0.5 the standard error is 0.0442.

`src/algorithms/minhash.py` uses h_i(x) = (a_i x + b_i) mod p with p = 2^61 - 1 and a_i nonzero, a permutation from the linear universal family (Cormen et al., 2022, Chapter 11). That family does not make every element equally likely to be the minimum, shingles congruent modulo p collide, and uint32 signatures add rare chance agreements, so the identity is approximate; A.2 checks it against measured collision rates.

### A.2 The LSH s-curve and its threshold

With b bands of r rows and each signature position agreeing independently with probability s = J, a band agrees with probability s^r and, since bands use disjoint positions, a pair becomes a candidate with probability

f(s) = 1 - (1 - s^r)^b,

ignoring 64-bit collisions of the blake2b bucket keys in `src/algorithms/lsh.py`.

**Steepest point.** For b, r >= 2, f'(s) = b r s^(r - 1) (1 - s^r)^(b - 1) is zero at 0 and 1 and positive between. The derivative of ln f', (r - 1) / s - (b - 1) r s^(r - 1) / (1 - s^r), decreases on (0, 1), so it has one zero; multiplying by s (1 - s^r) gives s^r (r b - 1) = r - 1, so

s* = ((r - 1) / (r b - 1))^(1/r),

which lies below (1/b)^(1/r) because b (r - 1) < r b - 1. Leskovec et al. (2020, Chapter 3) instead set f(s) = 1/2, giving s^r = 1 - 2^(-1/b) ≈ (ln 2) / b. Both are (c / b)^(1/r) with c < 1, and c^(1/r) tends to 1 as r grows, so both are approximated by (1/b)^(1/r), the value `threshold(bands, rows)` returns.

For the default (32, 4) this is 0.420 and f(0.7) is 0.999847; for (16, 8) it is 0.707, almost equal to t = 0.7, and f(0.7) is only 0.613268. Every true pair has J >= t and f is increasing, so expected recall is at least f(0.7); the E2 recall of (16, 8), 0.863, exceeds it as predicted.

E2 also binned the 4,217 pairs with J >= 0.2 by similarity (width 0.05). In 70 of the 75 bins with 10 or more pairs, the candidate fraction was within two binomial standard errors of the bin's mean f (Figure 4). Variants of one base document probably collide in correlated ways, so this is a consistency check, not a significance test.

### A.3 The prefix-filter lemma

`src/algorithms/prefix_filter.py` orders tokens by ascending document frequency. For nonempty S and 0 < t <= 1, let alpha(S) = ceil(t |S|) and let the prefix P(S) be the first |S| - alpha(S) + 1 tokens of S in that order (Bayardo et al., 2007; Chaudhuri et al., 2006; Xiao et al., 2008).

**Lemma.** If S and T are nonempty and J(S, T) >= t, the earliest token of S ∩ T belongs to both P(S) and P(T).

**Proof.** Since |S ∪ T| >= |S|, |S ∩ T| = J(S, T) |S ∪ T| >= t |S|, and as an integer |S ∩ T| >= alpha(S) >= 1; likewise |S ∩ T| >= alpha(T). Let x be the earliest shared token. At least alpha(S) tokens of S lie at x or later, so at most |S| - alpha(S) precede it and x is in P(S). By symmetry x is in P(T).

Any fixed order suffices; rare-first only shortens the inverted lists. `prefix_candidates` reads the lists of P(S_i) before appending document i, so a qualifying pair with j < i is found through the list for x, and exact Jaccard verification makes the output equal to brute force. A length filter drops pairs with min(|S|, |T|) < t max(|S|, |T|) without loss, since J(S, T) <= min(|S|, |T|) / max(|S|, |T|). To keep floating-point rounding from shortening the prefix, the code subtracts 10^-9 before the ceiling and in the length test.

### A.4 SimHash: the pigeonhole tables and the expected distance

`block_bounds(k_bits)` in `src/algorithms/simhash.py` splits the 64 bits into d + 1 blocks (d = `k_bits`). Fingerprints within distance d differ in at most d blocks, so they agree on at least one and share a bucket in that block's table (Manku et al., 2007); `candidate_pairs` keeps pairs within full Hamming distance d, and the pipeline verifies them by exact Jaccard similarity.

For two sets of size n sharing c elements, J = c / (2n - c) and the cosine of their 0/1 shingle vectors is c / n = 2J / (1 + J), 0.824 at J = 0.7. Under the random-hyperplane hash of Charikar (2002) a bit differs with probability θ / π, so the expected distance is 64 arccos(2J / (1 + J)) / π, 12.3 bits at J = 0.7. The code uses plus-or-minus-one rather than Gaussian coefficients, so this is approximate, but it places a typical pair near t = 0.7 outside both E4 radii (3 and 6 bits), consistent with the low SimHash recall in Section 9.4 (Figure 6).

### A.5 Bloom filter sizing

In an m-bit filter where each item sets k independent uniform positions (Bloom, 1970; this k is not the shingle length), a bit is still 0 after n insertions with probability (1 - 1/m)^(kn) ≈ e^(-kn/m), so a non-member is reported present with probability approximately

p = (1 - e^(-kn/m))^k.

With q = e^(-kn/m), ln p = -(m/n) ln(q) ln(1 - q), so for fixed m/n, p is smallest where g(q) = ln(q) ln(1 - q) is largest. g is symmetric under q -> 1 - q, and g'(q) has the sign of h(q) = (1 - q) ln(1 - q) - q ln q, which is positive on (0, 1/2) because h tends to 0 at both ends and h'(q) = -ln(q(1 - q)) - 2 changes sign once there. So g peaks at q = 1/2, where k = (m/n) ln 2 and p = (1/2)^k, so ln p = -(m/n) (ln 2)^2 and

m = -n ln p / (ln 2)^2 and k = log2(1/p).

`src/data_structures/bloom_filter.py` sets m = ceil(-n ln p / (ln 2)^2) and k = max(1, round((m/n) ln 2)); its positions (h1 + i h2) mod m come from one blake2b digest and are not independent, so the formula is approximate. For p = 0.01 this gives 9.6 bits per item and k = 7. For the 18,846 posts of 20 Newsgroups in E5 the filter held 180,641 bits and reported 26 hits, 23 of them false, a rate of 0.00122 over posts that were not exact duplicates, likely below p because each post was tested against a partly filled filter. Every hit is confirmed against a digest of the normalized text, so a false positive never marks a duplicate.

## Appendix B. Extra Plots

All E1-E6 charts appear in Section 9 and the E7 and E8 charts in Appendix C; a PNG and a vector PDF of each are in `results/plots/`.

## Appendix C. Additional Experiments

Two experiments added in the last week test where the cheap stage starts to pay and what the optional stages change. Both use 10,000 synthetic documents and the medians of 3 trials (`python src/main.py experiments --only E7,E8`).

### C.1 E7: Threshold sweep

The exact prefix filter was run at each threshold t from 0.5 to 0.9, and MinHash-LSH was run with the banding (b, r), b r at most 128, whose s-curve threshold (1/b)^(1/r) is closest to t. Times are measured after the shingling step, which both methods share.

<figure><img alt="Figure: E7 threshold sweep. Median seconds after shingling for the exact prefix filter and for MinHash-LSH with a banding matched to each threshold; labels give (b, r) and LSH recall (10,000 synthetic documents, 3 trials)." src="https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e7_threshold_sweep.png"><figcaption><strong>Figure 13.</strong> E7 threshold sweep. Median seconds after shingling for the exact prefix filter and for MinHash-LSH with a banding matched to each threshold; labels give (b, r) and LSH recall (10,000 synthetic documents, 3 trials).</figcaption></figure>
<p class="table-caption">Table 17. E7 threshold sweep, median seconds after shingling.</p>
| t | Prefix filter (s) | Prefix candidates | LSH (b, r) | LSH (s) | LSH candidates | LSH recall |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 1.87 | 3,361 | (25, 5) | 4.66 | 1,790 | 0.8582 |
| 0.6 | 1.78 | 2,281 | (21, 6) | 4.65 | 1,282 | 0.8958 |
| 0.7 | 1.56 | 1,373 | (16, 8) | 4.25 | 730 | 0.8627 |
| 0.8 | 1.35 | 681 | (11, 11) | 4.08 | 317 | 0.8131 |
| 0.9 | 1.13 | 166 | (7, 18) | 4.42 | 89 | 0.7391 |

The prefix filter was faster at every threshold tested: LSH took 2.49 to 3.92 times as long. Its candidates grew from 166 at t = 0.9 to 3,361 at t = 0.5 as the prefixes lengthened. With a banding matched to t, LSH's recall was between 0.7391 and 0.8958, because pairs just above the threshold collide with probability near one half; reaching full recall needs a banding whose threshold sits well below t, as (32, 4) does at t = 0.7. This agrees with Bayardo et al. (2007), who note that signature methods prune less well at lower thresholds. On this corpus the cheap stage did not pay anywhere in the range tested; with common tokens (the character shingles of E3) it did.

### C.2 E8: Stage ablation

MinHash-LSH with (32, 4) was run alone, with the Bloom exact-duplicate stage, with the bucket cap max_bucket = 100, and with both.

<figure><img alt="Figure: E8 stage ablation. Median seconds per stage for MinHash-LSH alone, with the Bloom exact-duplicate stage, with the bucket cap of 100 and with both, with the recall of each (10,000 synthetic documents, 3 trials)." src="https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e8_stage_ablation.png"><figcaption><strong>Figure 14.</strong> E8 stage ablation. Median seconds per stage for MinHash-LSH alone, with the Bloom exact-duplicate stage, with the bucket cap of 100 and with both, with the recall of each (10,000 synthetic documents, 3 trials).</figcaption></figure>
<p class="table-caption">Table 18. E8 stage ablation.</p>
| Variant | Median s | Candidates | Recall | Largest bucket | Pairs skipped | Exact copies |
|---|---:|---:|---:|---:|---:|---:|
| LSH alone | 7.02 | 2,562 | 1.0000 | 4 | 0 | - |
| Bloom stage | 7.05 | 2,562 | 1.0000 | 4 | 0 | 0 |
| Bucket cap 100 | 6.94 | 2,562 | 1.0000 | 4 | 0 | - |
| Bloom stage and cap | 7.01 | 2,562 | 1.0000 | 4 | 0 | 0 |

The four variants returned the same pairs, and their times differed by a factor of at most 1.02. The synthetic corpus contains no exact copies and its largest bucket holds 4 documents, so neither stage had work to remove. Their effect shows on inputs built for it: in the stress tests, 5,000 identical documents are reduced to one representative by the Bloom stage, and with the cap alone every one of the 32 bands skips its single bucket of 5,000 documents (Appendix D).

## Appendix D. Test Suite

The tests in `tests/` run with `pytest -v` from `FinalProject/` (step 2 of `tools/reproduce.sh`). A plain run includes the registered `performance` and `stress` markers; `pytest -m "not performance and not stress"` skips them. One full `pytest -q` run on the development laptop passed 138 tests and skipped 0 in 96 s.

<p class="table-caption">Table 19. Tests per file from pytest --collect-only, each parametrized case counted separately.</p>
| File | Marker | Tests | Coverage |
|---|---|---|---|
| `tests/test_correctness.py` | none | 91 | Unit tests by module; cross-checks against brute force and pure-Python references |
| `tests/test_edge_cases.py` | none | 38 | Malformed and degenerate inputs, extreme thresholds, an adversarial bucket |
| `tests/test_performance.py` | `performance` | 3 | Runtime, scaling and memory sanity checks |
| `tests/test_stress.py` | `stress` | 6 | Large, randomized and pathological inputs |
| Total | | 138 | |

**`test_correctness.py`** checks MinHash against a big-integer reference, the LSH formulas (A.2), the prefix filter against brute force on 200 seeded corpora, SimHash and its tables against exhaustive references (A.4), and the Bloom filter (A.5: no false negatives, false-positive rate at most 2p), plus the pipeline, seed determinism, configuration, loaders and command line. The 20 Newsgroups loader test is skipped without a cached corpus.

**`test_edge_cases.py`** compares every method with brute force on six degenerate corpora and at thresholds 1.0 and 0.01, expects specific errors for malformed TSV and configuration files, and requires a bucket cap of 20 on a shared-boilerplate corpus to cut candidates below a fifth of the uncapped count with precision 1 and recall at least one half.

**`test_performance.py`** holds three loose sanity checks, not the reported measurements: LSH must beat brute force on 2,000 documents, LSH time must grow less than 6 times from 1,000 to 4,000 documents, and uint32 signatures must use under 60 percent of the uint64 memory.

**`test_stress.py`** runs 20,000 and 30,000 synthetic documents, 50 seeded corpora where the prefix filter must equal brute force, 100 where every LSH pair must be a prefix-filter pair, and 5,000 identical documents. With the Bloom stage these form one cluster; without it, every band puts all 5,000 in one bucket, a cap of 100 skips it, and no candidate remains, so the cap bounds the work but can cost all of the recall.

## Appendix E. Configuration File

The `generate`, `run`, `experiments` and `report` commands of `src/main.py` load and validate `configs/default.yaml` unless `--config` names another file; options such as `--seed`, `--method` or `--threshold` override single values. The `early-bench` command does not read it.

```yaml
# Configuration for the near-duplicate detection system (CSC 5300 Final Project).
# Paths are relative to FinalProject/. Every random choice comes from `seed`.

seed: 42

data:
  synthetic_tsv: data/synthetic_corpus.tsv     # committed sample (n_base 400, under 1 MB)
  cache_dir: data/cache                        # 20 Newsgroups download; git-ignored, never committed
  default_dataset: synthetic                   # synthetic | tsv | newsgroups

synthetic:                                     # the seeded generator (no real text)
  n_base: 400
  dup_fraction: 0.25
  max_variants: 3
  vocab_size: 5000
  doc_len: [150, 300]

pipeline:
  method: lsh                                  # lsh | simhash | brute | prefix
  shingle_mode: word                           # word | char
  k: 5                                         # shingle length (words, or characters for char)
  num_perm: 128                                # MinHash signature length
  bands: 32                                    # LSH bands b (bands * rows == num_perm)
  rows: 4                                      # rows per band r
  threshold: 0.7                               # Jaccard threshold t
  dtype: uint64                                # uint64 | uint32 signatures
  max_bucket: null                             # LSH bucket cap; null = no cap
  k_bits: 3                                    # SimHash Hamming radius
  exact_prefilter: false                       # Bloom-filter exact-duplicate stage
  bloom_fp_rate: 0.01

experiments:
  trials: 3                                    # timed runs per setting (median, min, max)
  cap_seconds: 60                              # a method is capped at a size where one run passes this
  E1:                                          # scaling (synthetic)
    sizes: [1000, 2500, 5000, 10000, 20000, 50000]
    methods: [brute, prefix, lsh, simhash]
  E2:                                          # banding sweep at one size, truth from the prefix filter
    size: 10000
    bandings: [[64, 2], [32, 4], [16, 8], [8, 16], [4, 32]]
    s_curve_min_j: 0.2                         # pairs with J >= this are binned for the empirical s-curves
  E3:                                          # shingle size
    size: 10000
    word_k: [3, 5, 8]
    char_k: [5]
    char_size: 2000                            # character shingles defeat the prefix filter on this corpus (every
                                               # 5-gram is common), so its exact join is capped near 2,000 documents
  E4:                                          # MinHash-LSH vs SimHash
    size: 10000
    k_bits: [3, 6]
    newsgroups: true
  E5:                                          # real corpus: 20 Newsgroups, all 18,846 posts
    max_bucket: 100
  E6:                                          # memory per document
    sizes: [10000, 50000]
  E7:                                          # threshold sweep (Week 16): prefix filter vs LSH with a
    size: 10000                                # banding whose s-curve threshold is closest to each t
    thresholds: [0.5, 0.6, 0.7, 0.8, 0.9]
  E8:                                          # stage ablation (Week 16): Bloom stage and bucket cap
    size: 10000
    max_bucket: 100
  quick:                                       # --quick shrinks every size (for tests and smoke runs)
    sizes: [200, 400]
    size: 300
    trials: 1
    newsgroups_limit: 400

outputs:
  raw: results/raw
  processed: results/processed
  summary: results/summary.md
  charts: analysis/charts
  tables: analysis/tables
  plots: results/plots                         # PNG and PDF copy of every chart

hardware:                                      # "auto" values are filled at run time and written to
  platform: auto                               # results/raw/environment.csv
  machine: auto
  python: auto
  cpu_count: auto
  ram_gb: auto
```

## AI Use Statement

I used Anthropic's Claude for the final project. Claude (Cowork) helped me choose the topic and wrote the build specification for each week, including this one. Claude Code wrote the code, the tests, the experiments and the text of this report and of the slides and speaker script from those specifications, ran the experiments on my machine, and checked the references against the publishers' records. I reviewed the work. Every measured number in this report is read from the result files and filled into the text by `FinalProject/tools/report_facts.py` when the PDF is built, and the build stops if a worded claim no longer matches the data.
