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

Near-duplicate detection must report every document pair whose shingle sets reach a Jaccard threshold, and comparing all pairs is quadratic. The thesis is that a cheap stage decides where an exact stage spends its time. Here, 128-value MinHash signatures of hashed 5-word shingles, banded with (b, r) = (32, 4), propose candidate pairs, exact Jaccard verification keeps pairs with J >= 0.7, and union-find forms clusters; brute force, a prefix-filter exact join and SimHash are the baselines. From 1,000 to 50,000 synthetic documents, log-log runtime slopes were {{E1_slope_lsh|r2}} for LSH, {{E1_slope_prefix|r2}} for the prefix filter and {{E1_slope_simhash|r2}} for SimHash, against {{E1_slope_brute|r2}} for brute force (run to {{E1_largest_brute|int}} documents). LSH missed no pair (lowest recall {{E1_lsh_recall_min|ratio}}), yet the exact prefix filter was faster at every size: {{E1_prefix_50000_s|sig}} s against {{E1_lsh_50000_s|sig}} s at 50,000 documents, where signing took {{E1_lsh_sign_share|pct0}} of LSH's time. On all {{E5_lsh_n|int}} posts of 20 Newsgroups, LSH found all {{E5_lsh_true_pairs|int}} pairs (recall {{E5_lsh_recall|ratio}}) and SimHash with a 3-bit radius found {{E4_newsgroups_simhash_k3_recall|ratio}} of them. The two-stage design held, because the prefix filter is also a filter followed by verification, but the hypothesis was partly wrong: LSH was not the cheaper filter. LSH likely pays when signing is cheap relative to the work it saves or when common tokens defeat the prefix filter, as character shingles did; lowering t to {{E7_t_min|text}} left the prefix filter faster.

## 2. Introduction & Motivation

Near-duplicate documents add crawling, storage and indexing cost to web search without adding content (Broder et al., 1997; Manku et al., 2007), and Lee et al. (2022) reported that language models trained on deduplicated corpora reproduce training text verbatim far less often. Whole-document hashes find only identical copies, and comparing all n(n - 1)/2 pairs means {{all_pairs_nmax|int}} set intersections at E1's 50,000 documents.

The thesis is that a cheap stage decides where an exact stage spends its time: a first stage names candidate pairs from compact summaries and a second keeps those with true Jaccard similarity of at least t. A false candidate costs one comparison; a missed pair is lost. The planned first stage was MinHash (Broder, 1997) with locality-sensitive hashing (Indyk & Motwani, 1998), banded as in Leskovec et al. (2020, Chapter 3), expected to reach the exact answer at t = 0.7 fastest once brute force is too slow.

The results only partly support that hypothesis. The prefix-filter join (Chaudhuri et al., 2006; Bayardo et al., 2007) was faster than MinHash-LSH at every E1 size and on 20 Newsgroups, as Bayardo et al. (2007) also found. In E1, signing alone outlasted the whole prefix-filter run, whose rarest-shingle prefixes also yielded fewer candidates. Because the prefix filter is itself a filter followed by verification, the thesis holds; the assumption that MinHash-LSH is the cheaper filter failed. The balance can shift: with character 5-shingles (E3), common 5-grams made prefixes unselective and LSH was faster at 2,000 documents, but lowering t to {{E7_t_min|text}} still left the prefix filter faster (Appendix C.1). Cheaper signing, streaming data and distributed processing may also favor LSH; none was measured.

**Contributions.**

- A typed Python pipeline with an optional bucket cap and Bloom stage, YAML configuration, {{tests_total|int}} pytest tests and tools/reproduce.sh.
- Baselines: brute force, a prefix-filter join with a length filter (Xiao et al., 2008) and 64-bit SimHash with pigeonhole tables (Charikar, 2002; Manku et al., 2007).
- Stage timing of zero-miss LSH against the exact join (E1) and five (b, r) settings checked against the s-curve (E2).
- Experiments on shingles (E3), SimHash (E4), 20 Newsgroups (Lang, 1995; E5), memory (E6), the threshold (E7), and the Bloom stage and bucket cap (E8).
- Failure cases and a revised account of when the cheap stage pays.

**Organization.** Sections 3 to 8 give background, methods and setup; Sections 9 to 11 give results, discussion and conclusion.

## 3. Related Work

### 3.1 Resemblance and MinHash

Broder (1997) defined the resemblance of two documents as the Jaccard coefficient of their shingle sets, a shingle being a contiguous sequence of w tokens. Under a random permutation the minima of A and B coincide with probability |A ∩ B|/|A ∪ B|, so short sketches estimate resemblance; Broder et al. (1997) used them to cluster nearly identical web pages. The fraction of agreeing positions in a signature of independent minima has expected value J (Leskovec et al., 2020, Chapter 3), only approximately with the linear hash functions of Section 5.2.

### 3.2 Locality-sensitive hashing and banding

Indyk and Motwani (1998) defined locality-sensitive hash families, under which close points collide more often than distant ones; one MinHash value is such a family for Jaccard similarity. With the signature split into b bands of r rows, a pair with similarity s becomes a candidate with probability 1 - (1 - s^r)^b, an S-curve steepest near (1/b)^(1/r) (Leskovec et al., 2020, Chapter 3). The default (b, r) = (32, 4) puts this point near {{formula_32x4_thr|r2}}, well below t = 0.7. Verification removes false candidates, but a pair that never becomes a candidate is lost.

### 3.3 SimHash and web-scale near-duplicate detection

Charikar (2002) derived a fingerprint from random-hyperplane rounding whose share of differing bits estimates cosine similarity, not the Jaccard coefficient. Manku et al. (2007) treated web pages whose 64-bit fingerprints differ in at most three bits as near-duplicates and found them with block tables, since fingerprints within d bits agree exactly on at least one of d + 1 blocks. Henzinger (2006) found Charikar's method more precise than Broder's but could report recall only in relative terms; here every method is scored against an exact join.

### 3.4 Exact set-similarity joins

Chaudhuri et al. (2006) built the set-similarity join on prefix filtering: if all sets are sorted by one global token order, two sets with a large enough intersection share a token among the first few elements of each, so joining through these prefixes misses no qualifying pair. Bayardo et al. (2007) described All-Pairs, an exact method indexing only as many rare features per vector as completeness requires, and Xiao et al. (2008) added positional and suffix filters (PPJoin and PPJoin+). The join here (Section 5.5) uses the prefix filter, rarest-first ordering and the size bound J(A, B) <= min(|A|, |B|)/max(|A|, |B|). Added to supply ground truth, it became the exact baseline against which LSH is timed.

### 3.5 Bloom filters, exact duplicates, training-data deduplication and tools

Exact copies need only a hash table keyed on a digest of the normalized text (Cormen et al., 2022, Chapter 11). A Bloom filter (Bloom, 1970) has false positives but no false negatives; the optional exact-copy stage (Section 5.8) confirms each Bloom hit against the digests. Lee et al. (2022) used MinHash and suffix arrays to find many near-duplicates in widely used language-model training datasets, some shared between training and validation splits. Spark's MinHashLSH reports the exact distance of each pair it returns (Apache Software Foundation, n.d.), and datasketch leaves filtering by true similarity to the caller (Zhu, n.d.).

### 3.6 The 20 Newsgroups corpus

The real corpus is the "bydate" version of 20 Newsgroups, Usenet posts generally attributed to Lang (1995), loaded through scikit-learn (Pedregosa et al., 2011). Its loader can remove headers, signature blocks and quoted passages (scikit-learn developers, n.d.), but here all {{E5_lsh_n|int}} posts are loaded in full, because cross-posts, repeated articles and quoting replies were expected to cause most near-duplicates. It is freely available, one library call reproduces it, and the exact join can compute its full ground truth.

Table: Methods for finding similar document pairs and how each is used in this project.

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

All four methods share the shingle sets and are scored against the exact join; brute force is limited to {{E1_brute_n|int}} documents by the 60 s cap. Recall is reported with the candidates verified, each stage is timed separately, and synthetic and real-corpus results are kept apart. The default threshold is t = 0.7; E7 (Appendix C.1) sweeps t from {{E7_t_min|text}} to {{E7_t_max|text}}.

The hypothesis that LSH would be the cheaper filter was partly wrong. With (b, r) = (32, 4) LSH missed no pair, yet the prefix filter was faster at every E1 size, because signing took {{E1_lsh_sign_share|pct0}} of LSH's time at {{E1_nmax|int}} documents and the prefix filter verified fewer candidates (Sections 9.1 and 9.8). It also stayed faster at every E7 threshold against a banding matched to that threshold. The E1 result agrees in direction with Bayardo et al. (2007). The prefix filter lost only with character 5-shingles, where nearly every token is common (Section 9.3). Thresholds below {{E7_t_min|text}}, streaming input and distributed joins were not tested.

## 4. Problem Definition

### 4.1 Input and representation

The input is a corpus D = {d_1, ..., d_n}: a seeded synthetic corpus and all {{E5_lsh_n|int}} posts of 20 Newsgroups (Lang, 1995). Text is lower-cased and split into tokens at each run of characters outside a-z and 0-9.

The shingle set S_i holds the 64-bit blake2b hash of each distinct window of k = 5 consecutive tokens. A document shorter than k tokens gets one shingle for its whole token sequence; one without tokens gets the empty set. E3 also tests k = 3 and 8 and 5-character windows.

Similarity is the Jaccard similarity J(A, B) = |A ∩ B| / |A ∪ B| (Broder, 1997), with J(∅, ∅) = 1 and J = 0 when exactly one set is empty.

### 4.2 Output

With threshold t = 0.7, the first output is

P = {(i, j) : 1 <= i < j <= n and J(S_i, S_j) >= t},

sorted by (i, j), each with its exact Jaccard value. The second is the clusters: connected components of two or more documents in the graph whose edges are P. Every method verifies each candidate exactly, so the reported set F is a subset of P and misses only pairs never proposed.

### 4.3 Constraints

Brute force evaluates all n(n - 1)/2 pairs: {{all_pairs_nmax|int}} at n = 50,000 and {{all_pairs_1m|int}} at one million documents.

- **Time.** Near-linear in n; brute force, the quadratic baseline, ran up to n = {{E1_largest_brute|int}} under the 60 s cap.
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
2. Recall near 1 at t = 0.7: by the s-curve 1 - (1 - s^r)^b, a pair at similarity 0.7 shares a bucket with probability {{formula_32x4_p07|sig6}}.
3. Precision 1.0, guaranteed by verification.
4. A fixed-size sketch of 128 64-bit values per document.

The implicit hypothesis was that a fixed-size signature that skips most pairs would beat computing P exactly. The proposal tested this only against brute force; the prefix-filter join, added later for ground truth, is a stronger exact baseline, and Section 9 reports whether the hypothesis held against it.

## 5. Algorithms & Data Structures

The stages are implemented in `src/algorithms`, `src/data_structures` and `src/utils/ingest.py`. Notation: n documents, a shingle set S per document, L shingles in total, threshold t (0.7), shingle length k (5) and K = 128 MinHash functions.

### 5.1 Normalization and shingling

`normalize` lowercases the text, maps each run of characters outside a-z and 0-9 to one space, and splits on whitespace. Word shingles are windows of k consecutive tokens (Broder, 1997; Broder et al., 1997), hashed with 8-byte `blake2b` to 64-bit integers because Python's `hash()` is salted per process. A document with fewer than k tokens is one shingle; one without tokens has an empty set.

### 5.2 MinHash signatures

If h orders A ∪ B like a uniformly random permutation, min h(A) = min h(B) exactly when the minimum of the union lies in A ∩ B, which happens with probability J(A, B) (Broder, 1997). `MinHasher` uses K functions h_i(x) = (a_i x + b_i) mod p with p = 2^61 - 1, the universal form of Cormen et al. (2022, Chapter 11), seeded with 42. Since this family is not min-wise independent, the identity is only approximate; E2 tests its consequence, the s-curve of Section 5.3. The estimate J_hat, the share of agreeing positions, is unbiased with standard error sqrt(J(1 - J)/K), largest at J = 0.5, where K = 128 gives {{minhash_se_05|sig}}.

`_mulmod` keeps the products a_i x, up to 122 bits, exact in 64-bit arithmetic (tested against an arbitrary-precision reference), and an empty document gets the sentinel p in every position, so empty sets get the estimates `jaccard` assigns (Section 5.4).

### 5.3 LSH banding and the s-curve

`LSHIndex` splits each signature into b bands of r values (b r = K) and hashes each band with its band number to a bucket key; documents sharing a bucket in any band become a candidate pair (Indyk & Motwani, 1998; Leskovec et al., 2020, Chapter 3). If rows match independently with probability s = J, a band matches with probability s^r, and

P(s) = 1 - (1 - s^r)^b,

an S-shaped curve steepest near s* = (1/b)^(1/r). The default (b, r) = (32, 4) gives s* = {{formula_32x4_thr|sig}} and P(0.7) = {{formula_32x4_p07|sig6}}; (16, 8) puts s* = {{formula_16x8_thr|sig}} almost on t, and P(0.7) falls to {{formula_16x8_p07|sig}}. Placing s* below t trades extra verification (P(0.5) = {{formula_32x4_p05|sig}}) for almost no misses at t, since a pair never proposed is lost for good. In E2, across five bandings, the measured candidate rate lay within two binomial standard errors of P(s) in {{E2_scurve_within_2se|int}} of the {{E2_scurve_bins|int}} similarity bins with at least 10 pairs (Figure @e2_s_curves).

`candidate_pairs` merges all bands so each pair is verified once. A bucket of m documents yields m(m - 1)/2 pairs, so with `max_bucket` (100 in E5 and E8) larger buckets propose nothing, bounding listing at O(b n max_bucket), and their pairs are counted as an upper bound on the loss. The proposal anticipated heavy skew, but on 20 Newsgroups the largest bucket held {{E5_lsh_largest_bucket|int}} posts and {{E5_buckets_over_cap|int}} buckets exceeded the cap (Figure @e5_bucket_sizes).

### 5.4 Exact verification

`jaccard` computes |A ∩ B| / (|A| + |B| - |A ∩ B|), with J = 1 for two empty sets and J = 0 when exactly one is empty. `verify_pairs` keeps the candidates with J >= t, sorted by (i, j). LSH, SimHash and the prefix filter all verify through it, so precision is 1 by construction and recall depends only on the candidate stage. `brute_force_pairs`, which checks all n(n - 1)/2 pairs, is the test reference and runs only in E1; the prefix filter supplies the experiments' ground truth.

### 5.5 The prefix-filter exact join

Following Chaudhuri et al. (2006) and Bayardo et al. (2007), the join sorts every set in one global token order, rarest first, and takes as prefix the first |S| - ceil(t |S|) + 1 tokens, with a 10^-9 guard so that floating-point error cannot shorten the prefix. In index order, document i scans the posting lists of its prefix tokens, records each earlier document j that passes the length filter min(|S|, |T|) >= t max(|S|, |T|), then appends itself to those lists. Every candidate is verified.

Proof sketch. If J(S, T) >= t, then |S ∩ T| >= t |S ∪ T| >= t |S|, so the overlap is at least alpha_S = ceil(t |S|). The common token x earliest in the global order is followed in S by at least alpha_S - 1 other common tokens, so x lies in the first |S| - alpha_S + 1 positions, the prefix of S, and likewise in the prefix of T. The document processed second finds the other on the posting list of x, the pair passes the length filter, and verification returns exactly the brute-force output. A unit test confirms this on 200 random corpora, and in E1 the two agreed at every size brute force reached, up to {{E1_largest_brute|int}} documents.

Running time depends on the token distribution: when most tokens are common, nearly every pair shares a prefix token. With E3's character 5-shingles the join generated {{E3_char_truth_candidates|int}} candidates on 2,000 documents, {{E3_char_truth_share|pct0}} of all pairs. The global order needs a full frequency count before indexing, and the positional and suffix filters of Xiao et al. (2008) are not implemented.

### 5.6 SimHash with pigeonhole block tables

SimHash builds an unweighted 64-bit fingerprint per document from the same shingle values by a per-bit majority vote (Charikar, 2002). This approximates Charikar's random-hyperplane scheme, in which a bit differs with probability theta/pi for the angle theta between the shingle vectors, so Hamming distance follows cosine rather than Jaccard similarity. For equal-size sets with J = 0.7 the cosine is 2J/(1 + J) = {{simhash_cosine_07|sig}} and the expected distance, 64 arccos(cosine)/pi, is {{simhash_expected_bits_07|sig}} bits, well beyond the radii k_bits = 3 (default) and 6; E4 tests the resulting hypothesis that a small radius misses most pairs near t.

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

Table: Time and space per stage for n documents, set size |S| (L shingles in total), K hash functions, b bands, C candidates and P verified pairs; every method also keeps the shingle sets, O(L), for verification.

| Stage | Time | Space |
|---|---|---|
| Normalize and shingle | O(k \|d\|) per document of \|d\| tokens | O(\|S\|) per document |
| MinHash signing | O(K \|S\|) per document | K values of 8 bytes (4 for `uint32`) |
| LSH index and candidates | O(K + b) per insertion; O(sum of m^2 over buckets of size m), at most O(b n max_bucket) with the cap | O(b n) bucket entries, O(C) candidates |
| Prefix-filter join | O(L + sum of \|S\| log \|S\|) to count and sort, plus one step per posting entry read; O(n^2) candidates in the worst case | O(L + C) |
| SimHash | O(64 \|S\|) per fingerprint; O((k_bits + 1) n) table fill, plus one XOR and popcount per bucket-mate pair | 64 bits ({{E6_simhash_50000_kib|sig}} KiB per document as a Python integer in E6) |
| Verification | O(min(\|A\|, \|B\|)) expected per candidate | O(P) |
| Union-find | O((n + P) alpha(n)) amortized | O(n) |
| Bloom prefilter | O(\|d\|) hashing, then O(k_B) per document | m_B bits, about {{bloom_bits_per_doc|sig}} n at f = 0.01, plus O(n) digests |
| Brute force | O(n^2 \|S\|) | O(P) |

Both LSH and the prefix filter grew almost linearly in E1, so constant factors decide between them. Signing evaluates K |S| hash values per document, whereas the prefix filter sorts each set once at a cost of order |S| log |S|, and for sets of about {{E6_mean_shingles_50000|s0}} shingles log |S| is far smaller than K = 128. Although signing is vectorized NumPy and the prefix filter interpreted Python, at 50,000 documents signing took {{E1_lsh_50000_sign_s|sig}} s, {{E1_lsh_sign_share|pct}} of LSH's total time including shingling, while the prefix filter's entire index stage took {{E1_prefix_50000_index_s|sig}} s.

## 6. Connection to Course Material (Chapters 1-14)

The course text is Amakobe (2026).

Table: CSC 5300 weeks 1 to 14 and where each topic appears in the project.

| Week | Topic | Where it appears in the project |
|---|---|---|
| 1 | Algorithm laboratory setup | Timing harness (`time.perf_counter`) and log-log slopes: brute force {{E1_slope_brute|r2}}, prefix filter {{E1_slope_prefix|r2}}, LSH {{E1_slope_lsh|r2}}. |
| 2 | Divide and conquer | Not used directly; the prefix filter's merge-based sort, O(m log m). |
| 3 | Data structures | Sets for shingles; dictionaries for the inverted index and the LSH and SimHash tables. |
| 4 | Graph algorithms | Clusters are connected components, found with union-find. |
| 5-6 | Dynamic programming I and II | Not used; Jaccard compares sets, not sequences. |
| 7 | Randomized algorithms | MinHash (Broder, 1997), LSH banding (Leskovec et al., 2020, Chapter 3), SimHash (Charikar, 2002), Bloom filter (Bloom, 1970). The Week 7 module (Amakobe, 2026, Chapter 6) signed with Python integers; with NumPy, signing still took {{E1_lsh_sign_share|pct0}} of LSH time at n = 50,000. |
| 8 | Computational complexity | Character 5-shingles at n = 2,000 pushed the prefix filter near its quadratic worst case: {{E3_char_truth_candidates|int}} candidates, {{E3_char_truth_share|pct0}} of all pairs. |
| 9 | Approximation algorithms | No approximation ratio; LSH (Indyk & Motwani, 1998) gives up guaranteed recall, verification keeps precision 1.0. |
| 10 | Network flows | Not used. |
| 11 | String algorithms | Tokenization and shingling; the Week 11 detector scored one pair, the project scores every pair. |
| 12 | Fast transforms | Not used. |
| 13 | Advanced data structures | Union-find with path halving and union by size (Cormen et al., 2022, Chapter 19); the bucket cap of 100 never applied (largest bucket {{E5_lsh_largest_bucket|int}}). |
| 14 | Capstone launch | The proposal defined the problem, constraints and experiments E1 to E6. |

## 7. System Architecture

![Figure: Pipeline architecture: approximate candidate generators in blue, exact stages in green, baselines and experiment tooling in beige, input and output in grey.](https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/docs/architecture.png)

Figure @architecture maps the pipeline onto the modules below. The key `pipeline.method` selects `lsh`, `simhash`, `prefix` or `brute`; all four share the shingle sets, exact verification at J >= t and the union-find step. The prefix filter, written to supply ground truth, could therefore also be timed as a candidate method; Section 9 reports that it ran faster than LSH at every E1 size.

Table: Main modules in FinalProject/src.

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

**Reproducibility.** The seed (42 by default) drives the generator, the MinHash coefficients and the Bloom hash key, and shingles, band keys and Bloom positions use blake2b rather than Python's salted `hash()`; no count differed among the 3 trials of any timed setting. `tools/reproduce.sh` runs the whole chain from the tests and experiments to the report PDF and slides. A full run of E1 to E6 took {{total_minutes|s1}} minutes, and E7 and E8 a further {{E7_wall_seconds|s0}} s and {{E8_wall_seconds|s0}} s.

## 8. Experimental Setup

### 8.1 Hardware and software

All experiments ran sequentially on one machine. The table shows the last record of `results/raw/environment.csv`, which apart from its timestamp matches the E1 to E6 run.

Table: Hardware and software (results/raw/environment.csv).

| Item | Value |
|---|---|
| Platform | {{env_platform|text}} |
| Machine | {{env_machine|text}} |
| Logical CPUs (os.cpu_count) | {{env_cpu_count|text}} |
| Memory | {{env_ram_gb|text}} GiB |
| Interpreter | {{env_implementation|text}} {{env_python|text}} |
| NumPy, pandas, matplotlib | {{env_numpy|text}}, {{env_pandas|text}}, {{env_matplotlib|text}} |
| scikit-learn | {{env_sklearn|text}} |
| Seed, trials, cap | {{env_seed|text}}, {{env_trials|text}}, {{env_cap_seconds|text}} s |

NumPy computes the signatures and fingerprints; the rest is single-threaded CPython, so the cost of signing relative to verification in Section 9 may differ in compiled code.

### 8.2 Datasets

**Synthetic corpus.** From the seed, `utils/synthetic.py` builds 5,000 pseudo-words with Zipf-like probabilities and base documents of 150 to 300 words. A quarter of the bases receive one to three variants, in which each word, at a rate drawn from [0.02, 0.15], is replaced, followed by an inserted word, or deleted. At n = 50,000 a document holds {{E6_mean_shingles_50000|s0}} distinct 5-word shingles on average. An edited copy can fall below t, so evaluation uses the exact pair set, not the planting.

**20 Newsgroups.** The "bydate" release holds {{E5_lsh_n|int}} Usenet posts (Lang, 1995), fetched with scikit-learn's `fetch_20newsgroups(subset="all", remove=())` (Pedregosa et al., 2011). Headers, signatures and quoted text are kept, because cross-posting, quoting and reposting are expected to be the main sources of genuine near-duplicates, although the scikit-learn documentation advises removing them for topic classification (scikit-learn developers, n.d.).

### 8.3 Parameters and protocol

Default runs use word shingles with k = 5, 128 hash functions with uint64 signatures, (b, r) = (32, 4), t = 0.7, no bucket cap, SimHash radius 3, no Bloom stage and seed 42. Each timed setting runs 3 trials; the tables keep the median, minimum and maximum time and the first trial's counts.

Each trial shingles the documents once and passes the sets to every method, so a total is the shared shingling time plus the method's own stages. The recorded total of the E5 Bloom variant omits the Bloom stage and its normalization, a gap found after the run, so it is not evidence of a saving; the re-run E8 includes that time.

Recall is measured against the exact pairs with J >= t from the prefix-filter join (Chaudhuri et al., 2006; Bayardo et al., 2007), which matched brute force in the tests on corpora from 200 seeds and in E1 up to n = {{E1_brute_n|int}}. E6 measures `tracemalloc` memory in untimed runs; the E1 slopes are least-squares fits of log median time against log n.

### 8.4 Caps

Each run is limited to 60 s. In E1 brute force is skipped where its previous median time times (n / n_prev)^2 predicts more than 60 s, and E3 records the same extrapolation for the exact join. No measured run exceeded the limit, so every entry below is a prediction.

Table: Caps (results/processed/caps.csv, limit 60 s per run).

| Experiment | Setting | Size not run | Predicted s | Basis |
|---|---|---:|---:|---|
| E1 | brute force | {{E1_brute_cap_n|int}} | {{E1_brute_cap_s|s0}} | {{E1_brute_5000_s|sig}} s at n = {{E1_brute_n|int}} |
| E3 | exact join, character 5-shingles | {{E3_char_cap_n|int}} | {{E3_char_cap_s|s0}} | {{E3_char5_2000_truth_s|sig}} s at n = 2,000, {{E3_char_truth_candidates|int}} candidates ({{E3_char_truth_share|pct0}} of all pairs) |
| E2, E4 to E8 | none | | | no cap needed |

The E3 entry concerns the ground-truth join, not LSH, which on the same documents took {{E3_char5_2000_s|sig}} s including shingling and found every exact pair. The pseudo-words likely share few syllables, so even rare character 5-grams occur in many documents; hence E3 compares the two shingle types at n = 2,000 only.

### 8.5 Experiments overview

E1 to E6 are the proposal's experiments, adjusted during the work; E7 and E8 were added in the final week and are reported in Appendix C.

Table: The experiments.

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

![Figure: E1 median end-to-end seconds against corpus size (log-log); bars span the fastest and slowest trial, and the legend gives each fitted slope.](https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e1_runtime_vs_n.png)

Table: E1 median end-to-end seconds on the synthetic corpus, exact pair counts and fitted log-log slopes.

| n | Exact pairs | Brute force | Prefix filter | MinHash-LSH (32, 4) | SimHash (radius 3) |
|---:|---:|---:|---:|---:|---:|
| 1,000 | {{E1_prefix_1000_pairs|int}} | {{E1_brute_1000_s|sig}} | {{E1_prefix_1000_s|sig}} | {{E1_lsh_1000_s|sig}} | {{E1_simhash_1000_s|sig}} |
| 2,500 | {{E1_prefix_2500_pairs|int}} | {{E1_brute_2500_s|sig}} | {{E1_prefix_2500_s|sig}} | {{E1_lsh_2500_s|sig}} | {{E1_simhash_2500_s|sig}} |
| 5,000 | {{E1_prefix_5000_pairs|int}} | {{E1_brute_5000_s|sig}} | {{E1_prefix_5000_s|sig}} | {{E1_lsh_5000_s|sig}} | {{E1_simhash_5000_s|sig}} |
| 10,000 | {{E1_prefix_10000_pairs|int}} | not run | {{E1_prefix_10000_s|sig}} | {{E1_lsh_10000_s|sig}} | {{E1_simhash_10000_s|sig}} |
| 20,000 | {{E1_prefix_20000_pairs|int}} | not run | {{E1_prefix_20000_s|sig}} | {{E1_lsh_20000_s|sig}} | {{E1_simhash_20000_s|sig}} |
| 50,000 | {{E1_prefix_50000_pairs|int}} | not run | {{E1_prefix_50000_s|sig}} | {{E1_lsh_50000_s|sig}} | {{E1_simhash_50000_s|sig}} |
| Slope | | {{E1_slope_brute|r2}} | {{E1_slope_prefix|r2}} | {{E1_slope_lsh|r2}} | {{E1_slope_simhash|r2}} |

**Interpretation.** Brute force grew with a slope of {{E1_slope_brute|r2}}, near quadratic, and its projected {{E1_brute_cap_s|s0}} s at n = {{E1_brute_cap_n|int}} exceeded the 60 s cap (Figure @e1_runtime_vs_n); wherever it ran, the prefix filter returned identical pairs, supporting its use as ground truth beyond n = 5,000. LSH missed no pair (lowest recall {{E1_lsh_recall_min|ratio}}), while SimHash was fastest but recalled only {{E1_simhash_recall_min|ratio}} to {{E1_simhash_recall_max|ratio}}. The central result is that the exact prefix filter beat LSH at all six sizes, by a factor of {{E1_lsh_over_prefix|r2}} at n = 50,000, and at every size its slowest trial finished before the fastest LSH trial.

### 9.2 E2 Recall against verification work

**Question.** With 128-value signatures, how many candidates does each banding (b, r) send to exact verification, and what recall does that work return?

![Figure: E2 recall against candidate pairs verified (log scale), one point per banding; the dotted line marks the true-pair count.](https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e2_candidates_vs_recall.png)

![Figure: E2 measured candidate share per 0.05-wide Jaccard bin (points) against 1 - (1 - s^r)^b (lines), for the five bandings.](https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e2_s_curves.png)

Table: E2 banding sweep on 10,000 synthetic documents with {{E2_true_pairs|int}} exact pairs; P(J = 0.7) is 1 - (1 - 0.7^r)^b, and all bandings share one signing time of {{E2_sign_s|sig}} s.

| (b, r) | (1/b)^(1/r) | P(J = 0.7) | Candidates | Recall | Candidate precision | Verify s | Total s |
|---|---:|---:|---:|---:|---:|---:|---:|
| (64, 2) | {{E2_64x2_thr|r3}} | {{formula_64x2_p07|sig4}} | {{E2_64x2_cands|int}} | {{E2_64x2_recall|ratio}} | {{E2_64x2_cprec|r3}} | {{E2_64x2_verify_s|sig}} | {{E2_64x2_s|sig}} |
| (32, 4) | {{E2_32x4_thr|r3}} | {{formula_32x4_p07|sig4}} | {{E2_32x4_cands|int}} | {{E2_32x4_recall|ratio}} | {{E2_32x4_cprec|r3}} | {{E2_32x4_verify_s|sig}} | {{E2_32x4_s|sig}} |
| (16, 8) | {{E2_16x8_thr|r3}} | {{formula_16x8_p07|sig4}} | {{E2_16x8_cands|int}} | {{E2_16x8_recall|ratio}} | {{E2_16x8_cprec|r3}} | {{E2_16x8_verify_s|sig}} | {{E2_16x8_s|sig}} |
| (8, 16) | {{E2_8x16_thr|r3}} | {{formula_8x16_p07|sig4}} | {{E2_8x16_cands|int}} | {{E2_8x16_recall|ratio}} | {{E2_8x16_cprec|r3}} | {{E2_8x16_verify_s|sig}} | {{E2_8x16_s|sig}} |
| (4, 32) | {{E2_4x32_thr|r3}} | {{formula_4x32_p07|sig4}} | {{E2_4x32_cands|int}} | {{E2_4x32_recall|ratio}} | {{E2_4x32_cprec|r3}} | {{E2_4x32_verify_s|sig}} | {{E2_4x32_s|sig}} |

**Interpretation.** The default (32, 4) reached recall {{E2_32x4_recall|ratio}} with {{E2_32x4_cands_per_true|r2}} candidates per true pair; (64, 2) needed {{E2_64x2_over_32x4|r2}} times as many for the same recall, and (16, 8) cut them {{E2_32x4_over_16x8|r2}}-fold but lost {{E2_missed_16x8|int}} true pairs (Figure @e2_candidates_vs_recall). The exact join on the same documents ({{E2_truth_seconds|sig}} s) took less time than signing alone. Against the s-curve of Section 5.3 (Leskovec et al., 2020), {{E2_scurve_within_2se|int}} of the {{E2_scurve_bins|int}} bins with at least 10 pairs fell within two binomial standard errors (Figure @e2_s_curves), consistent with chance for this many bins; the largest departure, {{E2_scurve_max_z|s1}} standard errors at (b, r) = ({{E2_scurve_max_z_b|int}}, {{E2_scurve_max_z_r|int}}), is unexplained.

### 9.3 E3 Shingle size

**Question.** How do word k-shingles (k = 3, 5, 8) and character 5-shingles change the exact pair set, and does MinHash-LSH still recover it?

![Figure: E3 exact pairs and MinHash-LSH pairs per shingle setting, with LSH recall above each bar; word shingles at 10,000 documents, word and character shingles at 2,000.](https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e3_shingle_size.png)

Table: E3 shingle settings on the synthetic corpus.

| n | Shingles | k | Shingles per document | Exact pairs | LSH pairs | Recall | Exact join s | LSH s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | word | 3 | {{E3_word3_10000_set|s0}} | {{E3_word3_10000_truth|int}} | {{E3_word3_10000_pairs|int}} | {{E3_word3_10000_recall|ratio}} | {{E3_word3_10000_truth_s|sig}} | {{E3_word3_10000_s|sig}} |
| 10,000 | word | 5 | {{E3_word5_10000_set|s0}} | {{E3_word5_10000_truth|int}} | {{E3_word5_10000_pairs|int}} | {{E3_word5_10000_recall|ratio}} | {{E3_word5_10000_truth_s|sig}} | {{E3_word5_10000_s|sig}} |
| 10,000 | word | 8 | {{E3_word8_10000_set|s0}} | {{E3_word8_10000_truth|int}} | {{E3_word8_10000_pairs|int}} | {{E3_word8_10000_recall|ratio}} | {{E3_word8_10000_truth_s|sig}} | {{E3_word8_10000_s|sig}} |
| 2,000 | word | 3 | {{E3_word3_2000_set|s0}} | {{E3_word3_2000_truth|int}} | {{E3_word3_2000_pairs|int}} | {{E3_word3_2000_recall|ratio}} | {{E3_word3_2000_truth_s|sig}} | {{E3_word3_2000_s|sig}} |
| 2,000 | word | 5 | {{E3_word5_2000_set|s0}} | {{E3_word5_2000_truth|int}} | {{E3_word5_2000_pairs|int}} | {{E3_word5_2000_recall|ratio}} | {{E3_word5_2000_truth_s|sig}} | {{E3_word5_2000_s|sig}} |
| 2,000 | word | 8 | {{E3_word8_2000_set|s0}} | {{E3_word8_2000_truth|int}} | {{E3_word8_2000_pairs|int}} | {{E3_word8_2000_recall|ratio}} | {{E3_word8_2000_truth_s|sig}} | {{E3_word8_2000_s|sig}} |
| 2,000 | character | 5 | {{E3_char5_2000_set|s0}} | {{E3_char5_2000_truth|int}} | {{E3_char5_2000_pairs|int}} | {{E3_char5_2000_recall|ratio}} | {{E3_char5_2000_truth_s|sig}} | {{E3_char5_2000_s|sig}} |

**Interpretation.** Shingle length changes the answer, not only its cost (Figure @e3_shingle_size): one edited word changes all k windows containing it, so word 8-shingles gave far fewer exact pairs than word 3-shingles, while character 5-shingles gave more than word 5-shingles. LSH recovered every exact pair in all {{E3_settings|int}} settings. With character shingles the exact join's filters passed {{E3_char_truth_share|pct0}} of all pairs as candidates, so this setting ran at 2,000 documents only, where LSH was faster even with shingling included; a likely but unmeasured cause is the generator's small syllable inventory, which makes almost every character 5-gram common and defeats rarest-first prefixes (Bayardo et al., 2007).

### 9.4 E4 MinHash-LSH vs SimHash

**Question.** What share of the pairs with J >= 0.7 does SimHash recover at Hamming radius 3, the setting of Manku et al. (2007), and at radius 6, and at what cost relative to MinHash-LSH?

![Figure: E4 recall and candidate precision of MinHash-LSH (32, 4) and SimHash at radius 3 and 6, on both corpora.](https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e4_recall_precision.png)

![Figure: E4 median seconds per stage for each method, on both corpora.](https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e4_time.png)

Table: E4 MinHash-LSH against SimHash; the synthetic corpus contains {{E4_synthetic_lsh_truth|int}} exact pairs and 20 Newsgroups {{E4_newsgroups_lsh_truth|int}}.

| Dataset | Method | Candidates | Pairs found | Recall | Candidate precision | Median s |
|---|---|---:|---:|---:|---:|---:|
| Synthetic | MinHash-LSH (32, 4) | {{E4_synthetic_lsh_cands|int}} | {{E4_synthetic_lsh_pairs|int}} | {{E4_synthetic_lsh_recall|ratio}} | {{E4_synthetic_lsh_cprec|r3}} | {{E4_synthetic_lsh_s|sig}} |
| Synthetic | SimHash, radius 3 | {{E4_synthetic_simhash_k3_cands|int}} | {{E4_synthetic_simhash_k3_pairs|int}} | {{E4_synthetic_simhash_k3_recall|ratio}} | {{E4_synthetic_simhash_k3_cprec|r3}} | {{E4_synthetic_simhash_k3_s|sig}} |
| Synthetic | SimHash, radius 6 | {{E4_synthetic_simhash_k6_cands|int}} | {{E4_synthetic_simhash_k6_pairs|int}} | {{E4_synthetic_simhash_k6_recall|ratio}} | {{E4_synthetic_simhash_k6_cprec|r3}} | {{E4_synthetic_simhash_k6_s|sig}} |
| 20 Newsgroups | MinHash-LSH (32, 4) | {{E4_newsgroups_lsh_cands|int}} | {{E4_newsgroups_lsh_pairs|int}} | {{E4_newsgroups_lsh_recall|ratio}} | {{E4_newsgroups_lsh_cprec|r3}} | {{E4_newsgroups_lsh_s|sig}} |
| 20 Newsgroups | SimHash, radius 3 | {{E4_newsgroups_simhash_k3_cands|int}} | {{E4_newsgroups_simhash_k3_pairs|int}} | {{E4_newsgroups_simhash_k3_recall|ratio}} | {{E4_newsgroups_simhash_k3_cprec|r3}} | {{E4_newsgroups_simhash_k3_s|sig}} |
| 20 Newsgroups | SimHash, radius 6 | {{E4_newsgroups_simhash_k6_cands|int}} | {{E4_newsgroups_simhash_k6_pairs|int}} | {{E4_newsgroups_simhash_k6_recall|ratio}} | {{E4_newsgroups_simhash_k6_cprec|r3}} | {{E4_newsgroups_simhash_k6_s|sig}} |

**Interpretation.** Nearly all SimHash candidates were true pairs, but radius 3 recovered only {{E4_synthetic_simhash_k3_recall|ratio}} of the synthetic pairs and {{E4_newsgroups_simhash_k3_recall|ratio}} of the 20 Newsgroups pairs, and radius 6 still missed most (Figure @e4_recall_precision). A fingerprint bit differs with probability θ/π for vectors at angle θ (Charikar, 2002), and for two equally large sets J = 0.7 means a cosine of 2J/(1 + J) = {{simhash_cosine_07|r3}}, about {{simhash_expected_bits_07|s1}} differing bits of 64, outside both radii. SimHash was faster, mostly in signing (Figure @e4_time).

### 9.5 E5 20 Newsgroups

**Question.** On all {{E5_lsh_n|int}} posts of 20 Newsgroups (Lang, 1995), with headers kept, does MinHash-LSH still find every exact pair, and does shared boilerplate produce oversized buckets?

![Figure: E5 number of LSH buckets of each size across all 32 bands (log-log), with the cap max_bucket = 100 dashed.](https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e5_bucket_sizes.png)

![Figure: E5 near-duplicate cluster sizes for uncapped MinHash-LSH and for the exact join.](https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e5_cluster_sizes.png)

Table: E5 runs on all {{E5_lsh_n|int}} posts of 20 Newsgroups, which hold {{E5_lsh_true_pairs|int}} exact pairs at J >= 0.7.

| Run | Candidates | Pairs | Recall | Clusters | Largest bucket | Skipped pairs | Median s |
|---|---:|---:|---:|---:|---:|---:|---:|
| LSH, no cap | {{E5_lsh_candidates|int}} | {{E5_lsh_pairs|int}} | {{E5_lsh_recall|ratio}} | {{E5_lsh_clusters|int}} | {{E5_lsh_largest_bucket|int}} | {{E5_lsh_skipped_pairs|int}} | {{E5_lsh_seconds_median|sig}} |
| LSH, max_bucket = 100 | {{E5_lsh_max_bucket_100_candidates|int}} | {{E5_lsh_max_bucket_100_pairs|int}} | {{E5_lsh_max_bucket_100_recall|ratio}} | {{E5_lsh_max_bucket_100_clusters|int}} | {{E5_lsh_max_bucket_100_largest_bucket|int}} | {{E5_lsh_max_bucket_100_skipped_pairs|int}} | {{E5_lsh_max_bucket_100_seconds_median|sig}} |
| LSH with Bloom stage | {{E5_lsh_bloom_candidates|int}} | {{E5_lsh_bloom_pairs|int}} | {{E5_lsh_bloom_recall|ratio}} | {{E5_lsh_bloom_clusters|int}} | {{E5_lsh_bloom_largest_bucket|int}} | {{E5_lsh_bloom_skipped_pairs|int}} | {{E5_lsh_bloom_seconds_median|sig}} (a) |

(a) Excludes text normalization and the Bloom pass, a timing gap fixed for E8 (Appendix C.2), so it is not comparable with the other rows.

**Interpretation.** LSH recovered every exact pair, with clusters matching the exact join's size for size (Figure @e5_cluster_sizes), but was less selective on real text ({{E5_lsh_cand_per_pair|r2}} candidates per true pair against {{E2_32x4_cands_per_true|r2}} in E2), and the exact join was again faster: {{E5_lsh_truth_seconds|sig}} s against {{E5_lsh_after_shingle_s|sig}} s for the LSH stages after shingling. The skewed buckets the proposal expected did not appear (Figure @e5_bucket_sizes): {{E5_buckets_singletons|int}} of {{E5_buckets_total|int}} buckets held a single post and the largest stayed under the cap, so the capped run gave identical output. The Bloom stage found {{E5_lsh_bloom_exact_duplicates|int}} exact copies, the exact digest check caught its {{E5_lsh_bloom_bloom_false_positives|int}} false positives, and the final pairs were unchanged.

### 9.6 E6 Memory

**Question.** How much memory per document does each structure retain once built?

![Figure: E6 retained memory per document for each structure at 10,000 and 50,000 synthetic documents (log scale).](https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e6_memory_per_doc.png)

Table: E6 memory per document in KiB on the synthetic corpus (tracemalloc); retained stays allocated after building, and peak adds build temporaries.

| Structure | Retained, n = 10,000 | Retained, n = 50,000 | Peak, n = 10,000 | Peak, n = 50,000 |
|---|---:|---:|---:|---:|
| Shingle sets (Python sets of 64-bit integers) | {{E6_shingles_10000_kib|sig}} | {{E6_shingles_50000_kib|sig}} | {{E6_shingles_10000_peak|sig}} | {{E6_shingles_50000_peak|sig}} |
| MinHash signature, uint64, 128 values | {{E6_u64_10000_kib|sig}} | {{E6_u64_50000_kib|sig}} | {{E6_u64_10000_peak|sig}} | {{E6_u64_50000_peak|sig}} |
| MinHash signature, uint32, 128 values | {{E6_u32_10000_kib|sig}} | {{E6_u32_50000_kib|sig}} | {{E6_u32_10000_peak|sig}} | {{E6_u32_50000_peak|sig}} |
| SimHash fingerprint (Python integer) | {{E6_simhash_10000_kib|sig}} | {{E6_simhash_50000_kib|sig}} | {{E6_simhash_10000_peak|sig}} | {{E6_simhash_50000_peak|sig}} |

**Interpretation.** The shingle sets dominate (Figure @e6_memory_per_doc): at n = 50,000 they take {{E6_sets_over_u64|s1}} times the memory of a uint64 signature, because each 8-byte value also pays for a Python integer object and a hash-table slot; uint32 halves the signatures, and fingerprints are smaller still. Since verification needs the shingle sets, LSH's signatures and bucket tables add to that memory rather than replace it.

### 9.7 Comparison to baselines

Table: MinHash-LSH (32, 4) against the three baselines; times are synthetic-corpus medians.

| Method | Output | Median s, n = 5,000 | Median s, n = 50,000 | Candidates verified, n = 50,000 | Recall, synthetic | Recall, 20 Newsgroups |
|---|---|---:|---:|---:|---:|---:|
| Brute force | exact | {{E1_brute_5000_s|sig}} | not run | all {{all_pairs_nmax|int}} pairs (not run) | exact | not run |
| Prefix filter | exact | {{E1_prefix_5000_s|sig}} | {{E1_prefix_50000_s|sig}} | {{E1_prefix_50000_cands|int}} | exact | exact |
| MinHash-LSH (32, 4) | approximate | {{E1_lsh_5000_s|sig}} | {{E1_lsh_50000_s|sig}} | {{E1_lsh_50000_cands|int}} | {{E1_lsh_recall_min|ratio}} at every size | {{E5_lsh_recall|ratio}} |
| SimHash (radius 3) | approximate | {{E1_simhash_5000_s|sig}} | {{E1_simhash_50000_s|sig}} | {{E1_simhash_50000_cands|int}} | {{E1_simhash_recall_min|ratio}} to {{E1_simhash_recall_max|ratio}} | {{E4_newsgroups_simhash_k3_recall|ratio}} |

**Interpretation.** At n = 5,000 brute force was {{E1_brute_over_prefix|s1}} times slower than the prefix filter and {{E1_brute_over_lsh|s1}} times slower than LSH, and both ratios grew with n. The prefix filter, added only to supply ground truth, gave the exact answer, ran faster than LSH and verified fewer candidates at every size ({{E1_prefix_cands_per_pair|r2}} per true pair at n = 50,000, against {{E1_lsh_cands_per_pair|r2}} for LSH), so LSH's reduction in verification work was a gain only relative to brute force; SimHash was cheapest but found few pairs. This agrees in direction with Bayardo et al. (2007), whose exact All-Pairs join outran LSH tuned to at most 5% false negatives. The hypothesis was therefore partly wrong: a filter in front of exact verification was essential, but MinHash-LSH was not the cheapest such filter, since on both corpora at t = 0.7 the exact prefix filter did the same job in less time.

### 9.8 Performance analysis

![Figure: E1 median seconds per stage at n = 50,000 for the prefix filter, MinHash-LSH and SimHash, with the sum of stage medians at each bar's end.](https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e1_stage_breakdown.png)

![Figure: E1 throughput in documents per second against corpus size (log-log).](https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e1_throughput.png)

Table: E1 median seconds per stage at n = 50,000; totals are in the E1 table.

| Method | Shingle | Sign | Index / candidates | Verify | Cluster |
|---|---:|---:|---:|---:|---:|
| Prefix filter | {{E1_prefix_50000_shingle_s|sig}} | not used | {{E1_prefix_50000_index_s|sig}} | {{E1_prefix_50000_verify_s|sig}} | {{E1_prefix_50000_cluster_s|sig}} |
| MinHash-LSH (32, 4) | {{E1_lsh_50000_shingle_s|sig}} | {{E1_lsh_50000_sign_s|sig}} | {{E1_lsh_50000_index_s|sig}} | {{E1_lsh_50000_verify_s|sig}} | {{E1_lsh_50000_cluster_s|sig}} |
| SimHash (radius 3) | {{E1_simhash_50000_shingle_s|sig}} | {{E1_simhash_50000_sign_s|sig}} | {{E1_simhash_50000_index_s|sig}} | {{E1_simhash_50000_verify_s|sig}} | {{E1_simhash_50000_cluster_s|sig}} |

Table: E1 throughput in documents per second at n = 1,000 and at the largest size each method ran; slopes are in the E1 table.

| Method | Largest n | Documents/s at n = 1,000 | Documents/s at largest n |
|---|---:|---:|---:|
| Brute force | {{E1_largest_brute|int}} | {{E1_brute_1000_tput|s0}} | {{E1_brute_5000_tput|s0}} |
| Prefix filter | {{E1_largest_prefix|int}} | {{E1_prefix_1000_tput|s0}} | {{E1_prefix_50000_tput|s0}} |
| MinHash-LSH (32, 4) | {{E1_largest_lsh|int}} | {{E1_lsh_1000_tput|s0}} | {{E1_lsh_50000_tput|s0}} |
| SimHash (radius 3) | {{E1_largest_simhash|int}} | {{E1_simhash_1000_tput|s0}} | {{E1_simhash_50000_tput|s0}} |

**Fitted slopes and throughput.** Brute force lost throughput sharply, while the filtered methods, with least-squares log-log slopes a little above 1, lost it only gradually (Figure @e1_throughput). Taken at face value, the fits imply that the prefix filter's lead shrinks as n grows, but it held at every size measured.

**Stage breakdown and the cost of signing.** At n = 50,000, shingling, shared by all methods, was {{E1_shingle_share_lsh|pct0}} of LSH's total and MinHash signing (Broder, 1997) took {{E1_lsh_sign_share|pct0}} (Figure @e1_stage_breakdown); the prefix filter does no signing, and its index stage took {{E1_prefix_index_share|pct0}} of its time. Verification, the work the cheap stage is meant to reduce, took well under a second for every method, so there was little to save.

**Variation between experiments.** The default LSH run on the same 10,000 documents took {{E1_lsh_10000_s|sig}} s in E1, {{E3_word5_10000_s|sig}} s in E3 and {{E4_synthetic_lsh_s|sig}} s in E4, so stage times are compared only within one experiment.

**When the cheap stage pays.** A cheap stage saves time only when it costs less per document than the exact work it removes. With word shingles at t = 0.7, LSH's signing alone took longer than the whole prefix-filter run, shingling included, at every E1 size; the one measured exception is the character-shingle setting of E3. In E7 (Appendix C.1), with a banding matched to each t, the prefix filter stayed faster from t = {{E7_t_max|s1}} down to t = {{E7_t_min|s1}}, though LSH's time over the prefix filter's after shingling fell from {{E7_lsh_over_prefix_max|r2}} to {{E7_lsh_over_prefix_min|r2}} and the matched bandings recalled only {{E7_lsh_recall_min|ratio}} to {{E7_lsh_recall_max|ratio}} of the pairs. Settings that should favor LSH, such as signing in compiled code, thresholds below {{E7_t_min|s1}}, streaming input and distributed corpora, were not measured; Section 10 discusses them.

## 10. Discussion

The measurements support the organizing idea, that a cheap stage decides where an exact stage spends its time, but not the plan built on it: verification was minor in both LSH and the prefix filter, and the cost of producing candidates decided which was faster.

### 10.1 Strengths

**Exact ground truth.** Exact verification admits no pair below t, and recall is measured against the exact pair set. The prefix filter matched brute force pair for pair wherever both ran and cannot skip a qualifying pair (Bayardo et al., 2007; Chaudhuri et al., 2006), so it is the reference at 50,000 documents and on 20 Newsgroups (Lang, 1995).

**Checked theory.** The s-curve 1 - (1 - s^r)^b (Leskovec et al., 2020, Chapter 3) was tested rather than assumed: {{E2_scurve_within_2se|int}} of the {{E2_scurve_bins|int}} comparable bins fell within two binomial standard errors of it (Figure @e2_s_curves).

**Instrumentation and reproducibility.** Per-stage timing (Figure @e1_stage_breakdown) showed which stage separated the methods. Counts were identical in all 3 trials of E1, and seed 42, one configuration file (Appendix E), {{tests_total|int}} tests (Appendix D) and tools/reproduce.sh regenerate them exactly.

### 10.2 Weaknesses

**The central hypothesis was partly wrong.** The proposal assumed that removing exact comparisons would make the pipeline fast. That held against brute force but not against a strong exact method: with word 5-shingles at t = 0.7, LSH needed {{E1_lsh_over_prefix|r2}} times the prefix filter's time at 50,000 documents (Section 9.1) and was also slower after shingling on 20 Newsgroups (Section 9.5). Bayardo et al. (2007) found the same direction with LSH allowing at most 5% false negatives; here it was tuned for full recall. Signing alone outlasted the complete prefix-filter run. A further, unmeasured cause is probably the generator's Zipf-like vocabulary, under which rarest-first prefixes probe short inverted lists.

**Implementation and banding.** Neither the NumPy signer nor the dictionary-based prefix filter is tuned compiled code, so counts and slopes transfer better than seconds. No banding avoids the signing cost, since all bandings index the same signatures, and (16, 8), with its threshold near t, lost pairs (Figure @e2_candidates_vs_recall). The exact-join times of E2 to E5 are single cached runs, so the comparison rests on E1 and E7, which use medians of 3 trials.

**Expectations that did not hold.** The prefix filter, added to supply ground truth, became the fastest full-recall method on word shingles. Skewed buckets did not occur on 20 Newsgroups (Figure @e5_bucket_sizes), and in E8 (Appendix C) the synthetic corpus gave the Bloom stage and the bucket cap nothing to remove. SimHash approximates angular, not Jaccard, similarity (Charikar, 2002) and recovered at most {{E4_newsgroups_simhash_k6_recall|pct0}} of the Jaccard pairs on 20 Newsgroups (Figure @e4_recall_precision).

**Where LSH still makes sense.** The prefix filter needs rare tokens. On character 5-shingles (E3) the exact join verified {{E3_char_truth_share|pct0}} of all pairs at 2,000 documents and took longer than the complete LSH run, which found every pair (Figure @e3_shingle_size). Lower thresholds lengthen the prefixes, but E7 (Appendix C) found the prefix filter still faster from t = {{E7_t_min|text}} to {{E7_t_max|text}}. Streams and distributed jobs such as Spark's MinHash similarity join (Apache Software Foundation, n.d.) favor LSH by design, since it signs each document independently while the prefix filter needs a corpus-wide token order; neither was measured.

### 10.3 Limitations

All runs used one Python process on one arm64 Mac (CPython {{env_python|text}}). Beyond {{E1_brute_n|int}} documents exactness rests on the prefix-filter proof, and the costs of brute force at {{E1_brute_cap_n|int}} documents and of the character-shingle exact join at {{E3_char_cap_n|int}} documents are quadratic extrapolations. Only E7 varied t, and only E3 varied the shingles. The generator lacks the templates and quoted replies of real text, and the real corpus has only {{E5_lsh_true_pairs|int}} qualifying pairs. Memory figures from tracemalloc include Python's per-object overhead, and the SimHash fingerprints were unweighted.

### 10.4 Future work

- **Faster signing:** a compiled kernel fusing hashing and the running minimum, and shorter signatures, since (32, 4) had recall to spare.
- **Lower thresholds:** extend E7 below t = {{E7_t_min|text}} and to 20 Newsgroups.
- **Streaming and distributed runs,** including prefix selectivity under a token order fixed on early documents.
- **Positional filtering** (Xiao et al., 2008) for character shingles.
- **On-demand verification** keeping only signatures in memory (Figure @e6_memory_per_doc).
- **A templated web corpus** (Henzinger, 2006) to test the bucket cap on real data.

## 11. Conclusion

The project built a near-duplicate detection pipeline of shingling, MinHash signing, LSH banding, exact verification and union-find clustering (Cormen et al., 2022, Chapter 19) and compared it with brute force, a prefix-filter join and SimHash on identical shingles.

With the (32, 4) banding LSH found every qualifying pair, and both LSH and the prefix filter scaled close to linearly (Figure @e1_runtime_vs_n). On word shingles the prefix filter was nevertheless faster because of the signing cost; on character shingles the order reversed.

The thesis held in a different form from the one planned. The prefix and length filters are themselves a cheap stage that cannot lose a pair, and when tokens are rare they select candidates more cheaply than signatures do. MinHash-LSH earned its signing cost in the one measured setting with common tokens; streaming, distributed workloads and lower thresholds remain hypotheses. The original hypothesis was wrong in assuming that the approximate stage is generally the cheaper one.

The practical lesson is to build the strongest exact baseline early and time every stage.

## 12. References

<!-- REFERENCES -->

## Appendix A. Derivations

A.1, A.2, A.4 and A.5 assume ideal random hashing and state where `src/` departs from it; the lemma in A.3 holds exactly.

### A.1 MinHash collision probability

For nonempty finite sets A and B and a uniformly random permutation σ,

Pr[min σ(A) = min σ(B)] = |A ∩ B| / |A ∪ B| = J(A, B).

Let x* be the element of A ∪ B with the smallest image; each element of A ∪ B is x* with probability 1 / |A ∪ B|. The minima agree exactly when x* lies in A ∩ B; if it lies in only one set, the other set's minimum is strictly larger (Broder, 1997; Leskovec et al., 2020, Chapter 3). Over K independent permutations the fraction of agreements has mean J and variance J(1 - J) / K; for K = 128 and J = 0.5 the standard error is {{minhash_se_05|sig}}.

`src/algorithms/minhash.py` uses h_i(x) = (a_i x + b_i) mod p with p = 2^61 - 1 and a_i nonzero, a permutation from the linear universal family (Cormen et al., 2022, Chapter 11). That family does not make every element equally likely to be the minimum, shingles congruent modulo p collide, and uint32 signatures add rare chance agreements, so the identity is approximate; A.2 checks it against measured collision rates.

### A.2 The LSH s-curve and its threshold

With b bands of r rows and each signature position agreeing independently with probability s = J, a band agrees with probability s^r and, since bands use disjoint positions, a pair becomes a candidate with probability

f(s) = 1 - (1 - s^r)^b,

ignoring 64-bit collisions of the blake2b bucket keys in `src/algorithms/lsh.py`.

**Steepest point.** For b, r >= 2, f'(s) = b r s^(r - 1) (1 - s^r)^(b - 1) is zero at 0 and 1 and positive between. The derivative of ln f', (r - 1) / s - (b - 1) r s^(r - 1) / (1 - s^r), decreases on (0, 1), so it has one zero; multiplying by s (1 - s^r) gives s^r (r b - 1) = r - 1, so

s* = ((r - 1) / (r b - 1))^(1/r),

which lies below (1/b)^(1/r) because b (r - 1) < r b - 1. Leskovec et al. (2020, Chapter 3) instead set f(s) = 1/2, giving s^r = 1 - 2^(-1/b) ≈ (ln 2) / b. Both are (c / b)^(1/r) with c < 1, and c^(1/r) tends to 1 as r grows, so both are approximated by (1/b)^(1/r), the value `threshold(bands, rows)` returns.

For the default (32, 4) this is {{formula_32x4_thr|sig}} and f(0.7) is {{formula_32x4_p07|sig6}}; for (16, 8) it is {{formula_16x8_thr|sig}}, almost equal to t = 0.7, and f(0.7) is only {{formula_16x8_p07|sig6}}. Every true pair has J >= t and f is increasing, so expected recall is at least f(0.7); the E2 recall of (16, 8), {{E2_16x8_recall|r3}}, exceeds it as predicted.

E2 also binned the {{E2_scurve_pairs|int}} pairs with J >= 0.2 by similarity (width 0.05). In {{E2_scurve_within_2se|int}} of the {{E2_scurve_bins|int}} bins with 10 or more pairs, the candidate fraction was within two binomial standard errors of the bin's mean f (Figure @e2_s_curves). Variants of one base document probably collide in correlated ways, so this is a consistency check, not a significance test.

### A.3 The prefix-filter lemma

`src/algorithms/prefix_filter.py` orders tokens by ascending document frequency. For nonempty S and 0 < t <= 1, let alpha(S) = ceil(t |S|) and let the prefix P(S) be the first |S| - alpha(S) + 1 tokens of S in that order (Bayardo et al., 2007; Chaudhuri et al., 2006; Xiao et al., 2008).

**Lemma.** If S and T are nonempty and J(S, T) >= t, the earliest token of S ∩ T belongs to both P(S) and P(T).

**Proof.** Since |S ∪ T| >= |S|, |S ∩ T| = J(S, T) |S ∪ T| >= t |S|, and as an integer |S ∩ T| >= alpha(S) >= 1; likewise |S ∩ T| >= alpha(T). Let x be the earliest shared token. At least alpha(S) tokens of S lie at x or later, so at most |S| - alpha(S) precede it and x is in P(S). By symmetry x is in P(T).

Any fixed order suffices; rare-first only shortens the inverted lists. `prefix_candidates` reads the lists of P(S_i) before appending document i, so a qualifying pair with j < i is found through the list for x, and exact Jaccard verification makes the output equal to brute force. A length filter drops pairs with min(|S|, |T|) < t max(|S|, |T|) without loss, since J(S, T) <= min(|S|, |T|) / max(|S|, |T|). To keep floating-point rounding from shortening the prefix, the code subtracts 10^-9 before the ceiling and in the length test.

### A.4 SimHash: the pigeonhole tables and the expected distance

`block_bounds(k_bits)` in `src/algorithms/simhash.py` splits the 64 bits into d + 1 blocks (d = `k_bits`). Fingerprints within distance d differ in at most d blocks, so they agree on at least one and share a bucket in that block's table (Manku et al., 2007); `candidate_pairs` keeps pairs within full Hamming distance d, and the pipeline verifies them by exact Jaccard similarity.

For two sets of size n sharing c elements, J = c / (2n - c) and the cosine of their 0/1 shingle vectors is c / n = 2J / (1 + J), {{simhash_cosine_07|r3}} at J = 0.7. Under the random-hyperplane hash of Charikar (2002) a bit differs with probability θ / π, so the expected distance is 64 arccos(2J / (1 + J)) / π, {{simhash_expected_bits_07|s1}} bits at J = 0.7. The code uses plus-or-minus-one rather than Gaussian coefficients, so this is approximate, but it places a typical pair near t = 0.7 outside both E4 radii (3 and 6 bits), consistent with the low SimHash recall in Section 9.4 (Figure @e4_recall_precision).

### A.5 Bloom filter sizing

In an m-bit filter where each item sets k independent uniform positions (Bloom, 1970; this k is not the shingle length), a bit is still 0 after n insertions with probability (1 - 1/m)^(kn) ≈ e^(-kn/m), so a non-member is reported present with probability approximately

p = (1 - e^(-kn/m))^k.

With q = e^(-kn/m), ln p = -(m/n) ln(q) ln(1 - q), so for fixed m/n, p is smallest where g(q) = ln(q) ln(1 - q) is largest. g is symmetric under q -> 1 - q, and g'(q) has the sign of h(q) = (1 - q) ln(1 - q) - q ln q, which is positive on (0, 1/2) because h tends to 0 at both ends and h'(q) = -ln(q(1 - q)) - 2 changes sign once there. So g peaks at q = 1/2, where k = (m/n) ln 2 and p = (1/2)^k, so ln p = -(m/n) (ln 2)^2 and

m = -n ln p / (ln 2)^2 and k = log2(1/p).

`src/data_structures/bloom_filter.py` sets m = ceil(-n ln p / (ln 2)^2) and k = max(1, round((m/n) ln 2)); its positions (h1 + i h2) mod m come from one blake2b digest and are not independent, so the formula is approximate. For p = 0.01 this gives {{bloom_bits_per_doc|s1}} bits per item and k = {{E5_lsh_bloom_bloom_k|int}}. For the {{E5_lsh_bloom_n|int}} posts of 20 Newsgroups in E5 the filter held {{E5_lsh_bloom_bloom_bits|int}} bits and reported {{E5_lsh_bloom_bloom_hits|int}} hits, {{E5_lsh_bloom_bloom_false_positives|int}} of them false, a rate of {{E5_bloom_fp_rate|sig}} over posts that were not exact duplicates, likely below p because each post was tested against a partly filled filter. Every hit is confirmed against a digest of the normalized text, so a false positive never marks a duplicate.

## Appendix B. Extra Plots

All E1-E6 charts appear in Section 9 and the E7 and E8 charts in Appendix C; a PNG and a vector PDF of each are in `results/plots/`.

## Appendix C. Additional Experiments

Two experiments added in the last week test where the cheap stage starts to pay and what the optional stages change. Both use 10,000 synthetic documents and the medians of 3 trials (`python src/main.py experiments --only E7,E8`).

### C.1 E7: Threshold sweep

The exact prefix filter was run at each threshold t from {{E7_t_min|s1}} to {{E7_t_max|s1}}, and MinHash-LSH was run with the banding (b, r), b r at most 128, whose s-curve threshold (1/b)^(1/r) is closest to t. Times are measured after the shingling step, which both methods share.

![Figure: E7 threshold sweep. Median seconds after shingling for the exact prefix filter and for MinHash-LSH with a banding matched to each threshold; labels give (b, r) and LSH recall (10,000 synthetic documents, 3 trials).](https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e7_threshold_sweep.png)

Table: E7 threshold sweep, median seconds after shingling.

| t | Prefix filter (s) | Prefix candidates | LSH (b, r) | LSH (s) | LSH candidates | LSH recall |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | {{E7_prefix_5_s|sig}} | {{E7_prefix_5_cands|int}} | ({{E7_lsh_matched_5_b|int}}, {{E7_lsh_matched_5_r|int}}) | {{E7_lsh_matched_5_s|sig}} | {{E7_lsh_matched_5_cands|int}} | {{E7_lsh_matched_5_recall|ratio}} |
| 0.6 | {{E7_prefix_6_s|sig}} | {{E7_prefix_6_cands|int}} | ({{E7_lsh_matched_6_b|int}}, {{E7_lsh_matched_6_r|int}}) | {{E7_lsh_matched_6_s|sig}} | {{E7_lsh_matched_6_cands|int}} | {{E7_lsh_matched_6_recall|ratio}} |
| 0.7 | {{E7_prefix_7_s|sig}} | {{E7_prefix_7_cands|int}} | ({{E7_lsh_matched_7_b|int}}, {{E7_lsh_matched_7_r|int}}) | {{E7_lsh_matched_7_s|sig}} | {{E7_lsh_matched_7_cands|int}} | {{E7_lsh_matched_7_recall|ratio}} |
| 0.8 | {{E7_prefix_8_s|sig}} | {{E7_prefix_8_cands|int}} | ({{E7_lsh_matched_8_b|int}}, {{E7_lsh_matched_8_r|int}}) | {{E7_lsh_matched_8_s|sig}} | {{E7_lsh_matched_8_cands|int}} | {{E7_lsh_matched_8_recall|ratio}} |
| 0.9 | {{E7_prefix_9_s|sig}} | {{E7_prefix_9_cands|int}} | ({{E7_lsh_matched_9_b|int}}, {{E7_lsh_matched_9_r|int}}) | {{E7_lsh_matched_9_s|sig}} | {{E7_lsh_matched_9_cands|int}} | {{E7_lsh_matched_9_recall|ratio}} |

The prefix filter was faster at every threshold tested: LSH took {{E7_lsh_over_prefix_min|r2}} to {{E7_lsh_over_prefix_max|r2}} times as long. Its candidates grew from {{E7_prefix_cands_high_t|int}} at t = 0.9 to {{E7_prefix_cands_low_t|int}} at t = 0.5 as the prefixes lengthened. With a banding matched to t, LSH's recall was between {{E7_lsh_recall_min|ratio}} and {{E7_lsh_recall_max|ratio}}, because pairs just above the threshold collide with probability near one half; reaching full recall needs a banding whose threshold sits well below t, as (32, 4) does at t = 0.7. This agrees with Bayardo et al. (2007), who note that signature methods prune less well at lower thresholds. On this corpus the cheap stage did not pay anywhere in the range tested; with common tokens (the character shingles of E3) it did.

### C.2 E8: Stage ablation

MinHash-LSH with (32, 4) was run alone, with the Bloom exact-duplicate stage, with the bucket cap max_bucket = 100, and with both.

![Figure: E8 stage ablation. Median seconds per stage for MinHash-LSH alone, with the Bloom exact-duplicate stage, with the bucket cap of 100 and with both, with the recall of each (10,000 synthetic documents, 3 trials).](https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e8_stage_ablation.png)

Table: E8 stage ablation.

| Variant | Median s | Candidates | Recall | Largest bucket | Pairs skipped | Exact copies |
|---|---:|---:|---:|---:|---:|---:|
| LSH alone | {{E8_lsh_s|sig}} | {{E8_lsh_cands|int}} | {{E8_lsh_recall|ratio}} | {{E8_lsh_largest_bucket|int}} | {{E8_lsh_skipped_pairs|int}} | - |
| Bloom stage | {{E8_lsh_bloom_s|sig}} | {{E8_lsh_bloom_cands|int}} | {{E8_lsh_bloom_recall|ratio}} | {{E8_lsh_bloom_largest_bucket|int}} | {{E8_lsh_bloom_skipped_pairs|int}} | {{E8_lsh_bloom_exact_duplicates|int}} |
| Bucket cap 100 | {{E8_lsh_cap_100_s|sig}} | {{E8_lsh_cap_100_cands|int}} | {{E8_lsh_cap_100_recall|ratio}} | {{E8_lsh_cap_100_largest_bucket|int}} | {{E8_lsh_cap_100_skipped_pairs|int}} | - |
| Bloom stage and cap | {{E8_lsh_bloom_cap_100_s|sig}} | {{E8_lsh_bloom_cap_100_cands|int}} | {{E8_lsh_bloom_cap_100_recall|ratio}} | {{E8_lsh_bloom_cap_100_largest_bucket|int}} | {{E8_lsh_bloom_cap_100_skipped_pairs|int}} | {{E8_lsh_bloom_cap_100_exact_duplicates|int}} |

The four variants returned the same pairs, and their times differed by a factor of at most {{E8_time_spread|r2}}. The synthetic corpus contains no exact copies and its largest bucket holds {{E8_lsh_largest_bucket|int}} documents, so neither stage had work to remove. Their effect shows on inputs built for it: in the stress tests, 5,000 identical documents are reduced to one representative by the Bloom stage, and with the cap alone every one of the 32 bands skips its single bucket of 5,000 documents (Appendix D).

## Appendix D. Test Suite

The tests in `tests/` run with `pytest -v` from `FinalProject/` (step 2 of `tools/reproduce.sh`). A plain run includes the registered `performance` and `stress` markers; `pytest -m "not performance and not stress"` skips them. One full `pytest -q` run on the development laptop passed {{tests_passed|int}} tests and skipped {{tests_skipped|int}} in {{tests_seconds|s0}} s.

Table: Tests per file from pytest --collect-only, each parametrized case counted separately.

| File | Marker | Tests | Coverage |
|---|---|---|---|
| `tests/test_correctness.py` | none | {{tests_test_correctness|int}} | Unit tests by module; cross-checks against brute force and pure-Python references |
| `tests/test_edge_cases.py` | none | {{tests_test_edge_cases|int}} | Malformed and degenerate inputs, extreme thresholds, an adversarial bucket |
| `tests/test_performance.py` | `performance` | {{tests_test_performance|int}} | Runtime, scaling and memory sanity checks |
| `tests/test_stress.py` | `stress` | {{tests_test_stress|int}} | Large, randomized and pathological inputs |
| Total | | {{tests_total|int}} | |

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
