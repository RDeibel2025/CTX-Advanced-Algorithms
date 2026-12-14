# Speaker Script - Final Presentation

The speaker notes of `slides/final_presentation.pptx`, slide by slide, written by `slides/build_final_slides.py` from the same text. Times assume 140 words per minute.

## Slide 1: Title and Overview

Hello. I am Robert Deibel, and this is my final project for CSC 5300, Advanced Algorithms, with Dr. Moody Amakobe. The project is about finding near-duplicate documents without comparing every pair. Over the last three weeks I built a complete system in Python, ran eight experiments on synthetic and real text, and wrote up what I found. The short version is that my starting hypothesis was only partly right, and the reasons why turned out to be the most interesting result. The code, the synthetic data, the results and the report are in the FinalProject folder of my public course repository, and the real corpus is downloaded by the code.

*110 words; running total 110 words, about 0:47.*

## Slide 2: Motivation

Why does this matter? Search engines need to drop mirrored and lightly edited pages before they index them, or they waste crawl and index capacity. Teams that train language models remove repeated text, because models memorize it and repeat it back. Plagiarism and spam detection need the same thing: every pair of documents that are nearly the same. The obvious method compares every pair. That is exact, but the number of pairs grows with the square of the corpus size. At 50,000 documents there are about 1.25 billion pairs, and at a million documents about 500 billion. So the question is how to find all the similar pairs while doing far less work than that.

*115 words; running total 225 words, about 1:36.*

## Slide 3: Problem Definition

Here is the problem in precise terms. Each document is lowercased, split into words, and turned into the set of its five-word windows, called shingles, each hashed to a 64-bit number. The similarity of two documents is the Jaccard similarity of their shingle sets: the size of the intersection divided by the size of the union. The output is every pair with similarity of at least 0.7, and the clusters those pairs form. The output must contain no false pairs, and every run must be reproducible from a fixed seed. My goals were running time close to linear in the number of documents and recall close to one. I measured recall, precision, the number of candidate pairs that had to be verified, time, and memory per document.

*127 words; running total 352 words, about 2:31.*

## Slide 4: Related Work (1): MinHash, LSH, SimHash

The approximate methods come from a well-known line of work. Broder defined the resemblance of two documents as the Jaccard similarity of their shingle sets, and showed that under a random permutation, two sets share their smallest shingle with probability equal to that similarity. That is MinHash. Indyk and Motwani introduced locality-sensitive hashing, and the banding construction turns MinHash signatures into buckets, so that similar documents collide with a probability that follows an s-shaped curve. Charikar's SimHash maps a document to one short bit string, and Manku and his colleagues used 64-bit SimHash fingerprints with a three-bit radius to find near-duplicates in a web crawl of several billion pages.

*109 words; running total 461 words, about 3:18.*

## Slide 5: Related Work (2): Exact Similarity Joins

A second line of work answers the same question exactly. Chaudhuri and his colleagues built a similarity join on prefix filtering: if every set is sorted in one global order, two similar sets must share a token near the front of their lists. Bayardo and his colleagues built an exact all-pairs search on related ideas, and found it 1.3 to 6 times faster than LSH on Jaccard similarity, with LSH tuned to miss up to 5 percent of the pairs. Xiao and his colleagues then added positional and suffix filters. What I did not find was that comparison with LSH tuned to miss nothing, with the time split by stage and the verification work counted, on near-duplicate text. That is the gap this project measures.

*125 words; running total 586 words, about 4:11.*

## Slide 6: Solution (1): The Pipeline and the Thesis

This is the pipeline and the thesis I started with. Each document is shingled, compressed to a MinHash signature of 128 values, and placed into LSH buckets. Only pairs that share a bucket become candidates. Every candidate is then checked with the exact Jaccard similarity, and union-find groups the verified pairs into clusters. The thesis is that a cheap stage decides where an exact stage spends its time. The cheap stage is allowed to propose false candidates, because verification removes them. It must not miss real pairs, because nothing later can recover them. The banding parameters control that trade, and measuring it was the plan.

*105 words; running total 691 words, about 4:56.*

## Slide 7: Solution (2): MinHash and LSH Banding

MinHash uses 128 universal hash functions of the form a times x plus b, modulo the Mersenne prime two to the sixty-first minus one. The signature is cut into 32 bands of 4 rows, and two documents become candidates if all four values of any band agree. A pair with similarity s collides with probability one minus the quantity one minus s to the fourth, all raised to the thirty-second power. For these settings the curve's threshold is about 0.42, and a pair at 0.7 is proposed 99.98 percent of the time. The chart shows the measured share of pairs that became candidates against the formula for five bandings. In 70 of 75 bins the measurement is within two standard errors. The cost to note is signing: 128 hash evaluations for every shingle.

*133 words; running total 824 words, about 5:53.*

## Slide 8: Solution (3): The Prefix-Filter Exact Join

I added the prefix-filter join as a way to get exact ground truth at sizes where brute force is too slow. Every token is sorted by how many documents contain it, rarest first, and each set keeps a prefix of about the first 30 percent of its sorted tokens. If two sets have similarity of at least the threshold t, they share enough tokens that the first shared one must sit inside both prefixes. So every true pair shares a prefix token, and nothing is missed. A length filter also skips pairs whose sizes are too different. The join matched brute force exactly on 200 seeded random corpora in the tests, and at every size where brute force ran in the experiments. It is fast when the prefix tokens are rare.

*131 words; running total 955 words, about 6:49.*

## Slide 9: Implementation Highlights

The system is organized in three packages: algorithms, data structures and utilities, with one command-line entry point. One YAML file holds every parameter, every random choice comes from a fixed seed, and each stage logs its count and time. Four candidate generators, LSH, SimHash, the prefix filter and brute force, all use the same exact Jaccard check and union-find. An optional Bloom filter removes exact copies first and adds them back at the end, and a bucket cap bounds the work of very large LSH buckets. There are 138 automated tests covering correctness, edge cases, performance and stress, and a single script reruns the tests, the experiments, the charts, the report and these slides.

*114 words; running total 1069 words, about 7:38.*

## Slide 10: Results (1): Scaling (E1)

The first experiment measures scaling on synthetic corpora from 1,000 to 50,000 documents. On log-log axes the slope of each line is the growth exponent. LSH grew with a slope of 1.06, the prefix filter 1.11, and brute force 1.96, which is quadratic. Brute force took 40.9 seconds at 5,000 documents, so I stopped it there, because extrapolating predicted more than the 60 second cap. LSH found every true pair at every size. But look at the green line. The exact prefix filter took 18.9 seconds at 50,000 documents, and LSH took 36.9 seconds. The exact method was faster at every size, and that was not what I expected.

*109 words; running total 1178 words, about 8:25.*

## Slide 11: Results (2): Recall vs Work (E2)

The second experiment is the one the proposal was built around: how much verification work does each recall level cost? At 10,000 documents there are 517 true pairs. With 32 bands of 4 rows, LSH verified 2,562 candidates and found all of them. With 16 bands of 8 rows it verified only 730, but recall fell to about 86 percent, and the longer bands lost most pairs. The surprise is in the times. Verifying all the candidates for 32 by 4 took under 3 hundredths of a second, while signing, which every banding pays, took 4.35 seconds. Saving candidates saved almost nothing, and cost a lot of recall.

*108 words; running total 1286 words, about 9:11.*

## Slide 12: Results (3): Real Data and Baselines

Next, real text. I used all 18,846 posts of the 20 Newsgroups collection, keeping headers, signatures and quoted replies, because that is where real near-duplicates appear. The exact join found 235 pairs at 0.7, and LSH found all of them. I expected boilerplate to create huge buckets, but the largest held only 11 posts, so the cap of 100 never triggered. After shingling, the exact join took 6.89 seconds and LSH took 19.3. SimHash, the other baseline, was fast but found only about 9 percent of the pairs with a three-bit radius and about 30 percent with six bits. Its radius tracks cosine similarity, and at Jaccard 0.7 two fingerprints are expected to differ in about 12 of their 64 bits, far more than three or six.

*127 words; running total 1413 words, about 10:06.*

## Slide 13: Discussion: Why the Exact Join Won

So why did the exact join win? This chart splits the time at 50,000 documents by stage. Signing was about 70 percent of LSH's time, because every shingle is hashed 128 times, with the 61-bit arithmetic done in several NumPy passes. The prefix filter does no such work, and with word shingles most tokens appear in only one document, so prefix tokens are selective and few pairs meet in a prefix. A threshold sweep showed the exact join still faster at 0.5, which fits what Bayardo and his colleagues report: signature methods prune less at lower thresholds. The exact join did break once: with character five-grams even the rarest tokens in a set are shared by dozens of documents, so it checked 74% of all pairs, while LSH still found every pair. So my hypothesis was partly wrong. The cheap stage pays when signing costs less than the exact join's own filtering, as it did with character shingles.

*158 words; running total 1571 words, about 11:13.*

## Slide 14: Limitations & Future Work

There are clear limits. Most of the system runs in interpreted Python, so absolute times overstate a compiled system, and all results come from one machine, with 0.7 as the main threshold. Verification needs every shingle set in memory, and those sets take about 16 times as much memory as the signatures. Next, I would make signing faster with compiled code or a cheaper hash, test thresholds below 0.5, and test streaming and distributed settings, where signatures are computed once and an exact join would need a global token order. A real deployment would also verify candidates on demand, so that only signatures stay in memory, and would be tested on a large web corpus with heavy templating.

*118 words; running total 1689 words, about 12:04.*

## Slide 15: Conclusion

To conclude. I built a near-duplicate detection system with four candidate generators and one exact similarity check, and measured it in eight experiments on synthetic and real text. LSH did what the theory says: it scaled close to linearly and, with 32 bands of 4 rows, found every pair. But the exact prefix-filter join was faster on word shingles, because signing dominated LSH's cost, which matches what Bayardo and his colleagues reported. LSH earns its place when tokens are common, or when signatures are cheap or computed once. The lesson I take from this is to measure the baseline you assume is slow before building around it. Thank you. The repository link is on the slide, and I am happy to take questions.

*123 words; running total 1812 words, about 12:57.*

## Total

1812 words across 15 slides, about 12 minutes 57 seconds at 140 words per minute.
