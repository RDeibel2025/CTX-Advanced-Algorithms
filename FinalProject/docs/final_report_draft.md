# Finding Near-Duplicate Documents Without Comparing Every Pair

## Final Report - Draft (Week 15)

**Robert Deibel** · CSC 5300 Advanced Algorithms · Dr. Moody Amakobe · Concordia University Texas · December 6, 2026

<div class="status-box"><strong>Status of this draft.</strong> Complete: the package restructure, the prefix-filter exact join, the SimHash and Bloom-filter baselines, the LSH bucket cap, the YAML configuration, the 20 Newsgroups loader, 134 tests, experiments E1-E6 on synthetic and real text, and every chart and table below. Week 16 adds: the final presentation, the positional-filter and on-demand verification work in Section 8, a second real corpus if time allows, and the final edit of this report.</div>

## 1. Introduction & Motivation

A corpus of n documents has n(n-1)/2 pairs. Checking every pair for near-duplication is exact but quadratic: a million documents give about 5 * 10^11 comparisons, each proportional to the size of the documents involved. Search engines need to drop mirrored and lightly edited pages before indexing them (Broder et al., 1997; Manku et al., 2007), and teams that train language models remove repeated text because models memorize it and because overlap with evaluation data inflates scores (Lee et al., 2022). Both settings need every similar pair, at a cost close to linear in n.

This project builds and measures a pipeline for that task. Each document becomes a set of hashed word shingles. A cheap stage proposes candidate pairs: MinHash signatures with LSH banding, or, as a baseline, SimHash fingerprints. An exact stage then checks every candidate with the true Jaccard similarity, and union-find groups the verified pairs into clusters. The project's organizing idea is that **a cheap stage decides where an exact stage spends its time**. The cheap stage may propose pairs that are not duplicates, because verification removes them, but every pair it fails to propose is lost.

Week 15 tests that idea in three ways. Experiment E2 measures the price of the cheap stage as candidates verified against recall. Experiment E5 runs the pipeline on 20 Newsgroups, a public corpus of real Usenet posts, to find where the cheap stage breaks; the failure the proposal expected, boilerplate piling documents into a few large buckets, did not occur there. The third test is an exact method, the prefix-filter similarity join. It turned out to be faster than LSH on its own on both corpora at threshold 0.7, it supplies the ground truth for every recall number, and Section 7 reports the one setting where it stopped being cheap.

## 2. Literature Review

### 2.1 Resemblance and min-wise hashing

Broder (1997) defined the resemblance of two documents as the Jaccard similarity of their sets of shingles (contiguous word windows) and showed how to estimate it from small sketches: under a random permutation of the shingle universe, two sets have the same minimum element with probability equal to their resemblance. Broder et al. (1997) applied these sketches to cluster syntactically similar pages across a large web crawl. This project uses the same definition of similarity, with 5-word shingles hashed to 64-bit integers and 128 hash functions standing in for random permutations.

### 2.2 Locality-sensitive hashing and banding

Indyk and Motwani (1998) introduced locality-sensitive hash families, in which close items collide with higher probability than distant ones, and used them for approximate nearest-neighbor search in sublinear time. For documents, Leskovec et al. (2020, Chapter 3) describe the banding construction this project implements: split each MinHash signature into b bands of r rows and call two documents candidates when any band matches in full. A pair with similarity s then becomes a candidate with probability 1 - (1 - s^r)^b, an s-shaped curve whose steepest point is near (1/b)^(1/r). The textbook analysis treats false positives and false negatives as probabilities; this project measures them as verification work and recall.

### 2.3 SimHash and comparisons at web scale

Charikar (2002) derived similarity-preserving sketches from rounding algorithms; the random-hyperplane sketch, now called SimHash, maps a weighted feature vector to a short bit string whose Hamming distance tracks the angle between the vectors, that is, cosine similarity rather than Jaccard similarity. Manku et al. (2007) used 64-bit SimHash fingerprints to find near-duplicates in a crawl of several billion pages. They treated fingerprints that differ in at most k = 3 bits as duplicates and found them with permuted tables: split the fingerprint into blocks, and by the pigeonhole principle any two fingerprints within k bits agree exactly on at least one of k + 1 blocks. Henzinger (2006) compared Broder's and Charikar's methods on a large set of web pages: Charikar's method had higher precision overall, neither did well on pairs from the same site, and combining them gave higher precision than either one at lower recall. That result is one reason this project measures recall against an exact join instead of assuming either method is correct.

### 2.4 Exact set-similarity joins

A separate line of work answers the same question exactly. Chaudhuri et al. (2006) proposed a set-similarity join operator for data cleaning and built it on prefix filtering: if the elements of every set are sorted in one global order, two sets whose overlap reaches a required size must share an element within short prefixes of their sorted lists, so only pairs that meet in some prefix need to be compared. Bayardo et al. (2007) developed an exact all-pairs similarity search for sparse vectors that indexes only part of each vector, chosen so that no pair above the threshold can be missed, and reported large speedups over earlier methods without approximation or extensive parameter tuning. Xiao et al. (2008) added positional and suffix filters to prefix filtering (the PPJoin and PPJoin+ algorithms) and applied them to near-duplicate detection, reducing the number of candidate pairs further. Ordering tokens by increasing frequency makes the prefixes consist of rare tokens, so few pairs share them (Xiao et al., 2008). This project implements the prefix and length filters (Section 5.4) and uses them both as a baseline and as the source of ground truth.

### 2.5 Training data and tools

Lee et al. (2022) removed near-duplicate documents from language-model training sets with MinHash and removed long repeated substrings with suffix arrays; models trained on the cleaned data emitted memorized text less often. Apache Spark's machine-learning library offers MinHash for Jaccard distance with approximate similarity joins and returns the true distance of each joined pair (Apache Software Foundation, n.d.). The datasketch library provides a MinHash LSH index that chooses (b, r) for a target threshold by minimizing weighted false-positive and false-negative areas; its query returns every key that shared a band, so an application that needs the threshold enforced has to verify candidates itself (Zhu, n.d.). Exact copies are cheaper still: a hash table keyed on normalized text finds them in expected linear time (Cormen et al., 2022, Chapter 11), and a Bloom filter answers set membership in a fixed bit array with no false negatives and a tunable false-positive rate (Bloom, 1970).

### 2.6 The real corpus

The real-text experiments use the 20 Newsgroups collection of about 18,800 Usenet posts on 20 topics, attributed to Lang (1995) and distributed in its "bydate" version through scikit-learn (Pedregosa et al., 2011; scikit-learn developers, n.d.). The scikit-learn documentation notes that headers, signatures and quoted replies make topic classification too easy and offers to strip them. This project keeps them, because cross-posted messages, quoted replies and reposts are the near-duplicates the experiments look for. The proposal named Project Gutenberg or a web-text sample as candidates; 20 Newsgroups was chosen because it is public, a standard benchmark, small enough for an exact join to give ground truth, and full of real duplicates.

| Method | Stored per document | Work to find pairs | Errors | Used in |
|---|---|---|---|---|
| Brute-force Jaccard | shingle set | all n(n-1)/2 pairs | none | small inputs; checking |
| Prefix-filter join (Chaudhuri et al., 2006; Xiao et al., 2008) | sorted shingle set | pairs that share a prefix token | none | databases, data cleaning |
| Hash table or Bloom filter on text | one digest or a few bits | O(1) per document | exact copies only | crawl and storage pre-filters |
| MinHash + LSH banding (Broder, 1997; Leskovec et al., 2020) | 128 values, b bucket keys | pairs that share a bucket | misses set by (b, r) | Spark, datasketch, LLM data cleaning |
| SimHash + block tables (Charikar, 2002; Manku et al., 2007) | one 64-bit fingerprint | pairs that agree on a block | approximates cosine, misses and false candidates | web crawling |

**What the literature leaves open.** Papers on LSH usually report one (b, r) setting and its recall without the verification work behind it, and papers on exact joins rarely compare against LSH on the same data and the same threshold. Results on synthetic and real data are often mixed, so it is hard to tell how much recall comes from easy, artificially edited copies. This project runs all four methods on the same shingle sets, reports candidates and recall together, and keeps synthetic and real results apart.

## 3. Problem Definition

**Input and output.** The corpus is D = {d_1, ..., d_n}. Each document is normalized (lowercased, characters outside [a-z0-9] replaced by spaces) and split into tokens, and its shingle set S_i holds the blake2b 64-bit hashes of every window of k = 5 consecutive tokens (Section 5.1). The Jaccard similarity is J(A, B) = |A ∩ B| / |A ∪ B|, with J = 1 for two empty sets. The required output is the set of pairs P = {(i, j) : i < j, J(S_i, S_j) >= t} for t = 0.7, together with the clusters, which are the connected components of size two or more of the graph whose edges are P.

**Constraints.** Runtime has to grow close to linearly in n. Each document should be matched through a fixed-size summary rather than its full set. Every reported pair must truly satisfy J >= t, so the output has no false positives. A fixed seed reproduces every corpus, count and recall exactly; hashing uses blake2b and seeded generators, never Python's salted hash().

**Metrics.** Ground truth is the exact pair set P from the prefix-filter join, which equals the brute-force result on every input where both ran. Recall is |found ∩ P| / |P|. Precision is |found ∩ P| / |found|; because every candidate is verified it should be 1.0, and the experiments check this rather than assume it. Candidate precision is the share of candidates that are true pairs, a measure of wasted verification work. Time is the median of 3 trials with minimum and maximum, from shingling to clustering; throughput is documents per second; memory is the KiB per document that tracemalloc attributes to each structure.

## 4. System Architecture

![Pipeline architecture](https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/docs/architecture.png)

The code is organized in three packages under `FinalProject/src`. The method chosen in the configuration (lsh, simhash, prefix or brute) decides which candidate generator runs; all four feed the same exact verifier and union-find. The optional Bloom stage removes exact copies before shingling and adds them back to the output, so the result is identical with or without it.

| Module | Main class or function | Role |
|---|---|---|
| `algorithms/shingling.py` | `shingles`, `char_shingles`, `shingle_tokens` | word or character k-shingles as 64-bit hashes |
| `algorithms/minhash.py` | `MinHasher(num_perm, seed, dtype)` | 128-value signatures, uint64 or uint32 |
| `algorithms/lsh.py` | `LSHIndex(num_perm, bands, rows, max_bucket)` | banding, candidate pairs, bucket statistics |
| `algorithms/prefix_filter.py` | `prefix_candidates`, `prefix_filter_pairs` | exact join with prefix and length filters |
| `algorithms/simhash.py` | `fingerprints`, `candidate_pairs(prints, k_bits)` | 64-bit SimHash and pigeonhole block tables |
| `algorithms/verify.py` | `verify_pairs`, `brute_force_pairs` | exact Jaccard check; all-pairs baseline |
| `algorithms/pipeline.py` | `NearDupPipeline.run` | stages, timing, `PipelineResult` |
| `data_structures/` | `UnionFind`, `BucketTable`, `BloomFilter` | clusters; buckets with a size cap; exact-copy filter |
| `utils/` | config, datasets, experiments, report, plotting, memory | YAML config, loaders, E1-E6, charts and tables |
| `main.py` | `generate`, `run`, `experiments`, `report`, `early-bench` | command-line entry point |

Every parameter (dataset paths, seed, k, num_perm, b, r, t, the bucket cap, the SimHash radius, trials and sizes) is read from `configs/default.yaml`, which is validated on load; a command-line flag overrides it for one run. Each stage logs one line with its count and time.

## 5. Algorithms & Methods

### 5.1 Shingling

Word shingles are the windows of k consecutive tokens; a document shorter than k gives a single shingle of all its tokens. Character shingles, used in E3, are the windows of k characters over the space-joined tokens. Each window is hashed with blake2b to an unsigned 64-bit integer, so values agree across processes and machines. A set records which phrases occur, not how often.

### 5.2 MinHash signatures

For a hash function that acts as a random permutation, the probability that two sets share their minimum value equals their Jaccard similarity (Broder, 1997). The MinHasher uses 128 functions h_i(x) = (a_i x + b_i) mod p with the Mersenne prime p = 2^61 - 1 and seeded coefficients. The share of agreeing positions estimates J without bias, with standard error sqrt(J(1 - J)/128), which is 0.0442 at J = 0.5. The product a_i x needs up to 122 bits, so the NumPy code splits both factors into 31-bit halves and reduces the partial products modulo p, keeping every intermediate value below 2^64; a pure-Python big-integer reference checks it. The code grew out of the course's Week 7 module on randomized similarity estimation (Amakobe, 2026, Chapter 6), which estimated the similarity of one pair; here it signs a whole corpus. A uint32 option keeps the low 32 bits of each value, which halves the signature at the cost of rare extra collisions.

### 5.3 LSH banding, the s-curve and the bucket cap

The signature is cut into b bands of r rows with b r = 128. Each band's r values are hashed into a key, and the document joins that key's bucket in the band's table. A pair at similarity s collides in one band with probability s^r and in at least one band with probability 1 - (1 - s^r)^b. For the default (32, 4) the curve's threshold (1/b)^(1/r) is 0.420, and a pair at s = 0.7 becomes a candidate with probability 0.999847. For (16, 8) the threshold is 0.707, close to t itself, and a pair at s = 0.7 is proposed with probability only 0.613268. Because a false candidate costs one exact check while a missed pair is lost, the default is (32, 4). A bucket of m documents produces m(m - 1)/2 candidate pairs, so a few large buckets can dominate the work. The optional cap `max_bucket` skips any bucket larger than the cap and counts the pairs it skipped; it bounds the work and gives up the recall in those buckets.

### 5.4 The prefix-filter exact join

Sort every token (shingle hash) by its document frequency, rarest first, with ties broken by value, and write each set in that order. For a set S and threshold t, the prefix is its first |S| - ceil(t |S|) + 1 tokens.

**Why it is exact (proof sketch).** Suppose J(A, B) >= t. Then |A ∩ B| >= t |A ∪ B| >= t |A|, so A and B share at least c = ceil(t |A|) elements. Let x be the shared element that comes first in the global order. All c or more shared elements sit at or after x in A's sorted list, so x is at position at most |A| - c + 1, which is inside A's prefix. The same argument puts x inside B's prefix. Both prefixes contain x, so the inverted index on prefix tokens generates the pair: by this pigeonhole argument no pair with J >= t is missed.

A length filter adds a second exact test: J(A, B) >= t requires min(|A|, |B|) >= t max(|A|, |B|), so pairs of very different sizes are never verified. The implementation builds an inverted index from prefix tokens to the documents that hold them, collects pairs that pass the length filter and verifies each with exact Jaccard. Its work depends on how often prefix tokens repeat: rare tokens make it fast, common tokens make it approach all pairs. Tests compare it with brute force on 200 seeded random corpora, and E1 compares them again at every size where brute force ran.

### 5.5 SimHash with pigeonhole tables

The fingerprint follows Charikar (2002) without weights: for each of the 64 bit positions, add +1 for every shingle whose hash has that bit set and -1 otherwise, and set the fingerprint bit when the sum is positive. Similar sets give fingerprints with small Hamming distance. To find all pairs within k bits, the 64 bits are cut into k + 1 blocks; two fingerprints within k bits agree exactly on at least one block, so one hash table per block, keyed on that block's bits, generates every such pair (Manku et al., 2007). The candidates are then verified with exact Jaccard like every other method. SimHash tracks cosine similarity of the unweighted shingle vectors, which is not the same quantity as Jaccard similarity; E4 measures what that difference costs.

### 5.6 Verification, union-find and the Bloom filter

Each candidate is checked with |A ∩ B| / (|A| + |B| - |A ∩ B|), and pairs with J >= t are kept with their exact value. A disjoint-set forest with path halving and union by size merges the verified pairs into clusters in amortized O(α(n)) per operation (Cormen et al., 2022, Chapter 19); clustering is transitive, so a chain of close pairs forms one cluster. The optional exact-duplicate stage inserts a 16-byte blake2b digest of each normalized text into a Bloom filter sized by m = ceil(-n ln p / (ln 2)^2) bits and k = round((m/n) ln 2) hash functions (double hashing) for false-positive rate p = 0.01. A hit is confirmed in a dictionary of digests, so a Bloom false positive never merges two different texts. Confirmed copies skip shingling, signing and verification, and are added back to the output with J = 1.

| Stage | Time | Space |
|---|---|---|
| Shingling | O(L) per document of L tokens | O(L) per document |
| MinHash signatures | O(128 \|S\|) per document | 1 KiB (uint64) or 0.5 KiB (uint32) per document |
| LSH index and candidates | O(b) per document plus O(sum of m^2) over buckets of size m | O(b n) bucket entries |
| Prefix-filter join | O(sum of \|S\| log \|S\|) to sort, plus O(sum over prefix tokens of the squared posting-list length) | O(n \|S\|) |
| SimHash and block tables | O(64 \|S\|) per document, plus pairs per block | 8 bytes per fingerprint |
| Verification | O(\|S\|) per candidate | the shingle sets, O(n \|S\|) |
| Union-find | O(α(n)) amortized per union | O(n) |
| Bloom filter | O(k) per document | m bits, 9.59 bits per document at p = 0.01 |
| Brute force | O(n^2 \|S\|) | O(n \|S\|) |

## 6. Preliminary Results

**Setup.** Every run used one machine (macOS-27.2.1-arm64-arm-64bit, 12 cores, 64 GB of RAM, Python 3.12.4, NumPy 2.5.2), seed 42 and the defaults k = 5, 128 hashes, (b, r) = (32, 4) and t = 0.7 unless an experiment varies them. Each setting ran 3 times; times are medians, the tables in `analysis/tables/` also give the minimum and maximum, and every count was identical in all 3 trials. The six experiments took 18.6 minutes in total. The full tables are in `results/summary.md`.

### 6.1 E1: Scaling

![E1 runtime against n](https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e1_runtime_vs_n.png)

The fitted log-log slopes are 1.06 for MinHash-LSH, 1.11 for the prefix filter, 1.04 for SimHash and 1.96 for brute force, so the three filtered methods grew close to linearly from 1,000 to 50,000 documents and brute force grew quadratically. Brute force took 40.9 s at n = 5,000, 29 times as long as the prefix filter; the quadratic extrapolation to n = 10,000 predicted 164 s, above the 60 s cap, so it was not run at 10,000 documents or more. At each of the three sizes where brute force ran, the prefix filter returned exactly the same pair set. LSH found every true pair at every size (lowest recall 1.0000) and reported no pair below the threshold (lowest precision 1.0000).

The exact stage was cheap enough on its own here. At n = 50,000 the prefix filter took 18.9 s and LSH 36.9 s, 1.95 times as long, and the prefix filter was faster at every size. Signing took 69% of LSH's time (25.6 s), because every shingle is hashed 128 times. The prefix filter's index stage took 10.5 s: in the synthetic corpus most 5-word shingles occur in very few documents, so each prefix token is shared by few documents, and the filter verified fewer candidates than LSH (7,063 against 13,504). SimHash was the fastest method (10.9 s at n = 50,000) but found only 0.0159 to 0.0329 of the true pairs (Section 6.4).

| Method | Time at n = 5,000 (s) | Time at n = 50,000 (s) | Candidates at 50,000 | Recall at 50,000 | Slope |
|---|---:|---:|---:|---:|---:|
| Brute force | 40.9 | capped | all pairs | - | 1.96 |
| Prefix filter | 1.43 | 18.9 | 7,063 | 1.0000 | 1.11 |
| MinHash-LSH (32, 4) | 3.01 | 36.9 | 13,504 | 1.0000 | 1.06 |
| SimHash (k = 3) | 0.942 | 10.9 | 55 | 0.0216 | 1.04 |

### 6.2 E2: Recall against verification work

<div class="fig2"><img alt="E2 candidates against recall" src="https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e2_candidates_vs_recall.png"><img alt="E2 s-curves" src="https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e2_s_curves.png"></div>

The left-hand chart is the measurement the proposal set out to make. At 10,000 documents there are 517 true pairs. Bandings (64, 2) and (32, 4) both found all of them; (32, 4) verified 2,562 candidates, 4.96 per true pair, and (64, 2) verified 1.76 times as many for no gain. Moving to (16, 8) cut the candidates by a factor of 3.51 and lost 71 pairs (recall 0.8627); (8, 16) and (4, 32) lost most of them (recall 0.2515 and 0.0193). At these counts verification is cheap: 0.0285 s for (32, 4), against 4.35 s of signing that every banding pays. On this corpus, fewer candidates saved little time and cost a lot of recall, which supports the (32, 4) default.

The right-hand chart bins the 4,217 pairs with J >= 0.2 by similarity and plots, for each banding, the share that became candidates, against the formula 1 - (1 - s^r)^b. In 70 of the 75 bins with at least 10 pairs, the measured share was within two binomial standard errors of the formula averaged over that bin's pairs, which is about what chance allows. The largest departure was for (8, 16) between J = 0.75 and 0.80: 0.229 measured against 0.123 expected, 3.7 standard errors over 131 pairs. I have not found its cause yet; Section 8 lists the check.

### 6.3 E3: Shingle size

<div class="fig2"><img alt="E3 shingle size" src="https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e3_shingle_size.png"><img alt="E4 recall and precision" src="https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e4_recall_precision.png"></div>

The left-hand chart (E3) shows that the shingle size changes the answer more than any other parameter. At 10,000 documents, word shingles of k = 3, 5 and 8 give 1,224, 517 and 195 exact pairs at the same threshold, because a single edited word breaks k shingles and longer shingles therefore lower the similarity of an edited copy. At 2,000 documents, character 5-shingles give 927 pairs against 121 for word 5-shingles: an edit changes only the few character windows around it. MinHash-LSH found every exact pair in all 7 settings. The character setting is capped at 2,000 documents because its exact join was not cheap (Section 7).

### 6.4 E4: MinHash-LSH against SimHash

SimHash missed most of the Jaccard pairs (right-hand chart above). With Hamming radius 3, the setting used for web crawling by Manku et al. (2007), it found 0.0213 of the synthetic pairs and 0.0894 of the 20 Newsgroups pairs; radius 6 raised this to 0.1431 and 0.2979. MinHash-LSH found all of them on both corpora. SimHash wastes little work (candidate precision 1.0000 and 0.9136 on synthetic text, against 0.2018 for LSH); its problem is the pairs it never proposes. The reason is the similarity it measures. Two sets of equal size with J = 0.7 have cosine similarity 2J/(1 + J) = 0.824, and the expected Hamming distance of their unweighted 64-bit fingerprints is 64 arccos(0.824)/π, about 12.3 bits, far beyond a radius of 3 or 6. SimHash is fast (6.01 s on 20 Newsgroups against 22.4 s for LSH) but answers a different question at these radii.

### 6.5 E5: 20 Newsgroups

<div class="fig2"><img alt="E5 bucket sizes" src="https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e5_bucket_sizes.png"><img alt="E6 memory per document" src="https://raw.githubusercontent.com/RDeibel2025/CTX-Advanced-Algorithms/main/FinalProject/analysis/charts/e6_memory_per_doc.png"></div>

On all 18,846 posts, the exact join found 235 pairs with J >= 0.7, in 185 clusters of 2 to 6 posts. MinHash-LSH found all of them (recall 1.0000, precision 1.0000) from 3,184 candidates, and its clusters were identical to the exact ones. Real text makes the cheap stage less precise than synthetic text: 13.5 candidates per true pair, against 5.0 on 10,000 synthetic documents, probably because quoted replies and shared headers make many posts partly similar.

The failure the proposal expected did not happen (left-hand chart). The largest bucket held 11 posts, so the cap of 100 skipped 0 pairs and changed nothing. A likely reason is that with 5-word shingles a shared header or signature is only part of each post's shingle set, and a band key needs 4 equal minimum hashes, which a partly shared post rarely produces. Skewed buckets appeared only in the constructed test in which every document shares one long boilerplate paragraph. The Bloom stage found 3 exact copies; 23 of its 26 hits were false positives (a rate of 0.0012 per new post, below the design rate of 0.01), all rejected by the digest check, and the output was identical to the run without it. The exact join was again cheaper than LSH: 6.89 s after shingling, against 19.3 s for LSH's signing, indexing and verification.

### 6.6 E6: Memory per document

In the right-hand chart, at 50,000 documents, the Python shingle sets retained 15.99 KiB per document for a mean of 221 shingles, a uint64 signature 1.00 KiB, a uint32 signature 0.50 KiB and a SimHash fingerprint 0.044 KiB. The shingle sets cost 16.0 times the signatures, and the per-document values were the same at 10,000 documents. Exact verification needs the shingle sets, so in the current design they, not the signatures, set the memory limit.

## 7. Discussion of Challenges and Early Failure Cases

**The exact stage was cheap on its own, on these corpora.** The organizing idea assumes the exact stage is expensive enough to need a cheap stage in front of it. With word shingles that was not true here: the prefix filter was 1.95 times faster than LSH at 50,000 synthetic documents and also faster on 20 Newsgroups, with exact results. Rare tokens make the prefixes selective. LSH's cost is dominated by signing (69% of its time at 50,000 documents), which is fixed per shingle whatever the data.

**Character shingles defeat the prefix filter.** With character 5-shingles over a small pseudo-word alphabet, every token is common, so prefixes overlap everywhere. At 2,000 documents the join generated 1,486,414 candidates, 74% of all pairs, and took 39.8 s; quadratic growth predicts 996 s at 10,000 documents, so that setting was capped. LSH handled the same sets in 6.15 s with full recall. This is where the cheap stage is needed: when the data has no rare tokens.

**Skewed buckets did not appear on real text.** The bucket cap works (a test shows it bounds the work on a corpus that shares one boilerplate paragraph), but on 20 Newsgroups with 5-word shingles no bucket came close to the cap. Whether a corpus with heavy templating, such as web pages, triggers it remains untested.

**SimHash and Jaccard disagree.** SimHash approximates cosine similarity of the shingle vectors, and at radii 3 and 6 it covers only very close pairs. It is a fair baseline for speed and wasted work, not for recall at J >= 0.7.

**The Python constant factor.** Brute force checked 12,497,500 pairs in 40.9 s at 5,000 documents. Every stage except the NumPy signatures is interpreted Python, so the absolute times overstate a compiled implementation; the slopes and the counts of candidates and pairs are the portable results.

**One unexplained s-curve bin.** One bin of 75 departs from the formula by 3.7 standard errors. Pairs in a bin are not independent (variants of one base document share most shingles), so the binomial error understates the spread, but this has not been checked.

## 8. Future Work and Week 16 Plan

- **Memory.** Verify candidates by re-shingling the two documents on demand, so that only signatures, about 1 KiB per document, stay in memory; measure the time this adds.
- **A faster exact join where prefixes fail.** Add the positional filter of Xiao et al. (2008) and re-run the character-shingle setting at 10,000 documents.
- **Signing cost.** Measure LSH with fewer hash functions per document (for example (16, 4) with 64 values) against its recall, since signing dominates LSH's time.
- **The s-curve check.** Repeat E2 with more seeds to see whether the outlying bin is noise or a property of the hash family.
- **Reporting.** The final report, the final slides and the presentation; a second real corpus only if time allows.

## References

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

All 19 sources are in BibTeX form in `docs/references.bib`. The six added this week (Bayardo et al., 2007; Chaudhuri et al., 2006; Lang, 1995; Pedregosa et al., 2011; scikit-learn developers, n.d.; Xiao et al., 2008) were checked against the publishers' records on December 6, 2026.

## AI Use Statement

I used Anthropic's Claude for this week's work. Claude (Cowork) wrote the build specification. Claude Code then wrote the code, the tests, the experiments, the notebook, the slides and the draft text of this report from that specification, and checked the new references against the publishers' records. I reviewed the work. Every measured number in Section 6 comes from the experiment output on my machine and is filled into the text by `FinalProject/tools/report_facts.py` when the PDF is built.
