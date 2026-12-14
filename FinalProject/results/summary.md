# Results summary (final)

Every number below is read from `results/processed/*.csv` by `tools/report_facts.py`; `python src/main.py report` rewrites this file, the tables and the charts without re-running anything.

## Environment

| item | value |
|---|---|
| platform | macOS-27.2.1-arm64-arm-64bit |
| machine | arm64 arm |
| cpu_count | 12 |
| ram_gb | 64 |
| python | 3.12.4 |
| numpy | 2.5.2 |
| scikit-learn | 1.9.0 |
| pandas | 3.0.5 |
| matplotlib | 3.11.1 |
| seed | 42 |
| trials | 3 |
| cap_seconds | 60 |
| run_at_utc | 2026-12-14 01:20 |

Wall time of the six main experiments E1-E6: 18.6 minutes (per experiment: E1 442 s, E3 158 s, E4 119 s, E5 204 s, E6 155 s, E2 37 s, E7 100 s, E8 94 s).

## E1: scaling (synthetic)

Question: how close to linear is each method? Fitted log-log slopes over 1,000 to 50,000 documents: MinHash-LSH 1.06, prefix filter 1.11, SimHash 1.04, brute force 1.96 (up to n = 5,000). Brute force took 40.9 s at n = 5,000 and was capped above that. At every brute-force size the prefix filter returned exactly the brute-force pair set. LSH recall was at least 1.0000 and precision at least 1.0000 at every size. At n = 50,000 the prefix filter took 18.9 s and LSH 36.9 s (1.95 times as long), of which signing was 25.6 s. SimHash was fastest (10.9 s) but its recall stayed between 0.0159 and 0.0329.

| n | method | median s | min s | max s | docs/s | candidates | pairs | recall | precision |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | brute | 1.75 | 1.75 | 1.75 | 572 | 499,500 | 63 | 1.0000 | 1.0000 |
| 1,000 | prefix | 0.256 | 0.256 | 0.258 | 3,904 | 176 | 63 | 1.0000 | 1.0000 |
| 1,000 | lsh | 0.585 | 0.562 | 0.598 | 1,710 | 312 | 63 | 1.0000 | 1.0000 |
| 1,000 | simhash | 0.188 | 0.183 | 0.201 | 5,311 | 1 | 1 | 0.0159 | 1.0000 |
| 2,500 | brute | 10.3 | 10.2 | 10.3 | 244 | 3,123,750 | 152 | 1.0000 | 1.0000 |
| 2,500 | prefix | 0.663 | 0.651 | 0.664 | 3,769 | 386 | 152 | 1.0000 | 1.0000 |
| 2,500 | lsh | 1.51 | 1.49 | 1.51 | 1,660 | 790 | 152 | 1.0000 | 1.0000 |
| 2,500 | simhash | 0.500 | 0.492 | 0.501 | 5,000 | 5 | 5 | 0.0329 | 1.0000 |
| 5,000 | brute | 40.9 | 40.4 | 41.2 | 122 | 12,497,500 | 331 | 1.0000 | 1.0000 |
| 5,000 | prefix | 1.43 | 1.40 | 1.48 | 3,503 | 870 | 331 | 1.0000 | 1.0000 |
| 5,000 | lsh | 3.01 | 2.95 | 3.07 | 1,661 | 1,585 | 331 | 1.0000 | 1.0000 |
| 5,000 | simhash | 0.942 | 0.941 | 0.959 | 5,307 | 10 | 10 | 0.0302 | 1.0000 |
| 10,000 | prefix | 3.12 | 3.09 | 3.13 | 3,203 | 1,373 | 517 | 1.0000 | 1.0000 |
| 10,000 | lsh | 6.34 | 6.25 | 6.75 | 1,578 | 2,562 | 517 | 1.0000 | 1.0000 |
| 10,000 | simhash | 2.00 | 1.91 | 2.08 | 5,010 | 11 | 11 | 0.0213 | 1.0000 |
| 20,000 | prefix | 6.88 | 6.80 | 6.96 | 2,907 | 3,387 | 1,226 | 1.0000 | 1.0000 |
| 20,000 | lsh | 13.1 | 12.8 | 13.2 | 1,525 | 6,343 | 1,226 | 1.0000 | 1.0000 |
| 20,000 | simhash | 4.21 | 3.92 | 4.23 | 4,747 | 27 | 25 | 0.0204 | 1.0000 |
| 50,000 | prefix | 18.9 | 18.5 | 19.1 | 2,650 | 7,063 | 2,546 | 1.0000 | 1.0000 |
| 50,000 | lsh | 36.9 | 32.7 | 38.5 | 1,357 | 13,504 | 2,546 | 1.0000 | 1.0000 |
| 50,000 | simhash | 10.9 | 10.6 | 11.6 | 4,593 | 55 | 55 | 0.0216 | 1.0000 |

| method | sizes run | largest n | slope |
|---|---:|---:|---:|
| brute | 3 | 5,000 | 1.96 |
| prefix | 6 | 50,000 | 1.11 |
| lsh | 6 | 50,000 | 1.06 |
| simhash | 6 | 50,000 | 1.04 |

## E2: banding sweep (synthetic)

Question: what does recall cost in verification work? At n = 10,000 there are 517 true pairs. (64, 2) and (32, 4) reached recall 1.0000 and 1.0000 with 4,520 and 2,562 candidates; (16, 8) verified 730 candidates for recall 0.8627; (8, 16) and (4, 32) reached 0.2515 and 0.0193. Signing (4.35 s per trial) is shared by every banding, so the candidate savings changed the total time little. For the s-curves, the 4,217 pairs with J >= 0.2 were binned by similarity; in 70 of the 75 bins with at least 10 pairs the share that became candidates was within two binomial standard errors of the formula averaged over the bin's pairs. The largest departure in standard errors was for (8, 16) in [0.75, 0.80): 0.229 measured against 0.123 expected (3.7 standard errors, 131 pairs); its cause is not yet known.

| b | r | (1/b)^(1/r) | candidates | pairs | true pairs | recall | cand. precision | largest bucket | median s | min s | max s |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 2 | 0.125 | 4,520 | 517 | 517 | 1.0000 | 0.1144 | 4 | 7.08 | 6.86 | 7.42 |
| 32 | 4 | 0.420 | 2,562 | 517 | 517 | 1.0000 | 0.2018 | 4 | 6.63 | 6.46 | 6.90 |
| 16 | 8 | 0.707 | 730 | 446 | 517 | 0.8627 | 0.6110 | 3 | 6.28 | 6.19 | 6.51 |
| 8 | 16 | 0.878 | 135 | 130 | 517 | 0.2515 | 0.9630 | 3 | 6.21 | 6.12 | 6.44 |
| 4 | 32 | 0.958 | 10 | 10 | 517 | 0.0193 | 1.0000 | 2 | 6.09 | 6.08 | 6.41 |

## E3: shingle size (synthetic)

Question: does the shingle size change what counts as a duplicate? At 10,000 documents, word shingles of k = 3, 5 and 8 gave 1,224, 517 and 195 exact pairs. At 2,000 documents, character 5-shingles gave 927 pairs against 121 for word 5-shingles. MinHash-LSH recall was at least 1.0000 in every setting. Character shingles were capped: their exact join took 39.8 s at n = 2,000 with 1,486,414 candidates (74% of all pairs), which predicts 996 s at n = 10,000.

| n | shingles | k | shingles/doc | exact pairs | LSH pairs | candidates | recall | exact join s | median s | min s | max s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10,000 | word | 3 | 223 | 1,224 | 1,224 | 3,912 | 1.0000 | 1.88 | 7.96 | 7.28 | 8.25 |
| 10,000 | word | 5 | 222 | 517 | 517 | 2,562 | 1.0000 | 1.55 | 8.27 | 7.82 | 8.43 |
| 10,000 | word | 8 | 219 | 195 | 195 | 1,426 | 1.0000 | 1.94 | 8.05 | 8.05 | 8.24 |
| 2,000 | char | 5 | 1,023 | 927 | 927 | 5,870 | 1.0000 | 39.8 | 6.15 | 6.13 | 6.36 |
| 2,000 | word | 3 | 222 | 290 | 290 | 968 | 1.0000 | 0.616 | 1.64 | 1.43 | 1.74 |
| 2,000 | word | 5 | 220 | 121 | 121 | 636 | 1.0000 | 0.408 | 1.66 | 1.51 | 1.68 |
| 2,000 | word | 8 | 217 | 37 | 37 | 365 | 1.0000 | 0.622 | 1.68 | 1.47 | 1.72 |

## E4: MinHash-LSH vs SimHash

Question: which approximate method finds more of the Jaccard pairs? On 10,000 synthetic documents MinHash-LSH reached recall 1.0000, SimHash with radius 3 0.0213 and with radius 6 0.1431. On 20 Newsgroups the same three reached 1.0000, 0.0894 and 0.2979. Precision after verification was 1.0 for every method. SimHash proposed few candidates, almost all true (candidate precision 1.0000 and 0.9136 on synthetic text), so its problem is misses, not wasted work: for two equal-size sets at J = 0.7 the expected Hamming distance of unweighted SimHash fingerprints is about 12.3 of 64 bits, well beyond 3 or 6.

| dataset | n | method | candidates | pairs | true pairs | recall | precision | cand. precision | median s | min s | max s |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| synthetic | 10,000 | lsh | 2,562 | 517 | 517 | 1.0000 | 1.0000 | 0.2018 | 8.36 | 8.30 | 8.38 |
| synthetic | 10,000 | simhash_k3 | 11 | 11 | 517 | 0.0213 | 1.0000 | 1.0000 | 2.21 | 2.17 | 2.33 |
| synthetic | 10,000 | simhash_k6 | 81 | 74 | 517 | 0.1431 | 1.0000 | 0.9136 | 2.55 | 2.39 | 2.75 |
| newsgroups | 18,846 | lsh | 3,184 | 235 | 235 | 1.0000 | 1.0000 | 0.0738 | 22.4 | 22.3 | 23.6 |
| newsgroups | 18,846 | simhash_k3 | 21 | 21 | 235 | 0.0894 | 1.0000 | 1.0000 | 6.01 | 5.42 | 6.18 |
| newsgroups | 18,846 | simhash_k6 | 74 | 70 | 235 | 0.2979 | 1.0000 | 0.9459 | 6.59 | 6.36 | 6.65 |

## E5: 20 Newsgroups (real text)

Question: does the pipeline work on real text, and where does it break? All 18,846 posts contain 235 exact pairs at J >= 0.7, in 185 clusters (largest 6 posts). MinHash-LSH reached recall 1.0000 and precision 1.0000 with 3,184 candidates (candidate precision 0.0738). The largest bucket held 11 posts, so the cap of 100 skipped 0 pairs and recall with the cap was 1.0000: skewed buckets did not appear on this corpus with 5-word shingles. The Bloom stage found 3 exact copies; of its 26 hits, 23 were false positives, all rejected by the digest check, and the output was identical to the run without it. LSH took 23.9 s; the exact prefix-filter join took 6.89 s on the same shingle sets (one run, after shingling). The lsh_bloom time in the table leaves out the normalization and Bloom stage itself, a measurement gap found after this run and fixed for E8, so it is not a saving.

| method | n | candidates | pairs | true pairs | recall | precision | clusters | largest bucket | skipped pairs | exact dups | median s | min s | max s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lsh | 18,846 | 3,184 | 235 | 235 | 1.0000 | 1.0000 | 185 | 11 | 0 |  | 23.9 | 23.7 | 26.0 |
| lsh_max_bucket_100 | 18,846 | 3,184 | 235 | 235 | 1.0000 | 1.0000 | 185 | 11 | 0 |  | 23.1 | 22.6 | 24.1 |
| lsh_bloom | 18,846 | 3,178 | 235 | 235 | 1.0000 | 1.0000 | 185 | 11 | 0 | 3 | 23.3 | 22.7 | 23.5 |

## E6: memory (synthetic)

Question: what do the structures cost per document? At n = 50,000: Python shingle sets 15.99 KiB, uint64 signatures 1.00 KiB, uint32 signatures 0.50 KiB and SimHash fingerprints 0.044 KiB retained per document. The shingle sets, which exact verification needs, take 16.0 times the uint64 signatures. The values per document were the same at every size measured (10,000, 50,000).

| n | structure | retained KiB/doc | peak KiB/doc | retained KiB |
|---:|---|---:|---:|---:|
| 10,000 | shingle sets (Python) | 16.0 | 16.0 | 160,092 |
| 10,000 | MinHash uint64 (128 values) | 1.00 | 1.22 | 10,000 |
| 10,000 | MinHash uint32 (128 values) | 0.500 | 0.720 | 5,000 |
| 10,000 | SimHash fingerprints (64-bit int) | 0.0434 | 0.0732 | 434 |
| 50,000 | shingle sets (Python) | 16.0 | 16.0 | 799,519 |
| 50,000 | MinHash uint64 (128 values) | 1.00 | 1.04 | 50,000 |
| 50,000 | MinHash uint32 (128 values) | 0.500 | 0.544 | 25,000 |
| 50,000 | SimHash fingerprints (64-bit int) | 0.0438 | 0.0498 | 2,191 |

## E7: threshold sweep (synthetic)

Question: at which threshold does the cheap stage start to pay? At n = 10,000, for t from 0.5 to 0.9, the exact prefix filter was compared with LSH using the banding whose s-curve threshold is closest to t (at most 128 hash functions). The prefix filter was faster at every threshold: LSH took 2.49 to 3.92 times as long after shingling. The prefix filter's candidates grew from 166 at t = 0.9 to 3,361 at t = 0.5. With a banding matched to t, LSH's recall was between 0.7391 and 0.8958, because pairs near the threshold collide with probability near one half. If LSH overtakes the exact join on this corpus, it does so below the thresholds tested; with common tokens (character shingles, E3) it already does.

| t | method | b | r | (1/b)^(1/r) | candidates | pairs | true pairs | recall | median s | min s | max s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.500 | prefix |  |  |  | 3,361 | 1,551 | 1,551 | 1.0000 | 3.56 | 3.55 | 3.65 |
| 0.500 | lsh_matched | 25 | 5 | 0.525 | 1,790 | 1,331 | 1,551 | 0.8582 | 6.31 | 6.06 | 6.42 |
| 0.600 | prefix |  |  |  | 2,281 | 960 | 960 | 1.0000 | 3.49 | 3.41 | 3.71 |
| 0.600 | lsh_matched | 21 | 6 | 0.602 | 1,282 | 860 | 960 | 0.8958 | 6.33 | 5.80 | 6.33 |
| 0.700 | prefix |  |  |  | 1,373 | 517 | 517 | 1.0000 | 3.28 | 3.20 | 3.30 |
| 0.700 | lsh_matched | 16 | 8 | 0.707 | 730 | 446 | 517 | 0.8627 | 5.90 | 5.90 | 6.26 |
| 0.800 | prefix |  |  |  | 681 | 198 | 198 | 1.0000 | 3.06 | 2.97 | 3.09 |
| 0.800 | lsh_matched | 11 | 11 | 0.804 | 317 | 161 | 198 | 0.8131 | 5.80 | 5.54 | 6.00 |
| 0.900 | prefix |  |  |  | 166 | 23 | 23 | 1.0000 | 2.78 | 2.72 | 3.00 |
| 0.900 | lsh_matched | 7 | 18 | 0.898 | 89 | 17 | 23 | 0.7391 | 6.09 | 5.84 | 6.12 |

## E8: stage ablation (synthetic)

Question: what do the Bloom exact-duplicate stage and the bucket cap change? At n = 10,000, the four LSH variants differed in time by a factor of at most 1.02 and the lowest recall was 1.0000. The synthetic corpus has 0 exact copies and its largest bucket holds 4 documents, so neither stage had work to remove; their value shows only on inputs with many exact copies or skewed buckets (see the stress tests).

| variant | candidates | pairs | recall | largest bucket | skipped pairs | exact dups | median s | min s | max s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| lsh | 2,562 | 517 | 1.0000 | 4 | 0 |  | 7.02 | 6.74 | 7.34 |
| lsh_bloom | 2,562 | 517 | 1.0000 | 4 | 0 | 0 | 7.05 | 7.01 | 7.19 |
| lsh_cap_100 | 2,562 | 517 | 1.0000 | 4 | 0 |  | 6.94 | 6.84 | 7.29 |
| lsh_bloom_cap_100 | 2,562 | 517 | 1.0000 | 4 | 0 | 0 | 7.01 | 6.67 | 7.08 |

## Comparison to baselines

All four methods verify their candidates with the exact Jaccard similarity, so precision was 1.0 for every method in every experiment. Brute force is exact but quadratic (slope 1.96) and was capped above n = 5,000. The prefix-filter join is exact, matched brute force at every size where both ran, and was faster than MinHash-LSH: 18.9 s at n = 50,000 against 36.9 s for MinHash-LSH, and 6.89 s against 19.3 s for LSH's stages after shingling on 20 Newsgroups. SimHash was the fastest method overall (10.9 s at n = 50,000) but found at most 0.2979 of the pairs. MinHash-LSH with the default (32, 4) banding reached recall 1.0000 or more at every E1 size and 1.0000 on 20 Newsgroups; bandings whose threshold is near t lose pairs (E2, E7).

## Thesis outcome

The project's thesis was that a cheap stage (MinHash and LSH banding) decides where an exact stage (Jaccard verification) spends its time. E2 measured the price of the cheap stage: (32, 4) needed 4.96 candidates per true pair for recall 1.0000. The hypothesis that this makes LSH the fastest way to the exact answer was partly wrong on these corpora. Signing took 69% of LSH's time at n = 50,000, while the exact prefix filter, helped by rare word-shingle tokens, needed no signatures and was faster at every size. The cheap stage paid off where the prefix filter lost its power: with character 5-shingles the exact join generated 74% of all pairs as candidates and was capped, while LSH still found every pair. The expected skewed buckets did not appear on 20 Newsgroups (largest bucket 11).

## Failure cases found

- **Character shingles defeat the prefix filter.** Every character 5-gram of the pseudo-word vocabulary is common, so the prefixes share tokens and the exact join generated 74% of all pairs as candidates; it was capped (see E3).
- **SimHash measures a different similarity.** At the Hamming radii used for web crawling it misses most pairs with Jaccard >= 0.7 (Section E4).
- **No skewed buckets on 20 Newsgroups.** The expected failure did not occur: the largest bucket held 11 posts. The bucket cap was only exercised by the constructed boilerplate test in `tests/test_edge_cases.py`.
- **Signing dominates LSH.** 69% of LSH's time at n = 50,000 was spent computing 128 hashes per shingle, which is why the exact prefix filter was faster on both corpora.

## Caps and skipped settings

| experiment | setting | n | kind | seconds | note |
|---|---|---:|---|---:|---|
| E1 | brute | 10,000 | predicted | 164 | quadratic extrapolation from n=5000 (40.9 s) predicts 164 s > 60 s; brute force not run at this size or larger |
| E3 | char k=5 | 10,000 | predicted | 996 | the exact join for character 5-shingles took 39.8 s at n=2000 (1486414 candidates, 74% of all pairs, so the work grows with n^2); that predicts 996 s at n=10000 > 60 s, so character shingles run at n=2000 |
| E4 |  |  | none |  | no cap needed |
| E5 |  |  | none |  | no cap needed |
| E6 |  |  | none |  | no cap needed |
| E2 |  |  | none |  | no cap needed |
| E7 |  |  | none |  | no cap needed |
| E8 |  |  | none |  | no cap needed |
