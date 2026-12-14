# CSC 5300 Advanced Algorithms - Course Project

**Robert Deibel**  
Concordia University Texas · CSC 5300 Advanced Algorithms · Fall 2026

Repository: <https://github.com/RDeibel2025/CTX-Advanced-Algorithms>

| Week | Assignment | Deliverable |
|---|---|---|
| 1 | Algorithm Laboratory Setup | [`docs/performance_analysis.md`](docs/performance_analysis.md) |
| 2 | Divide and Conquer | [`analysis/week2_report.md`](analysis/week2_report.md) · [`analysis/week2_recurrences.md`](analysis/week2_recurrences.md) |
| 3 | Data Structures | [`analysis/week3_report.md`](analysis/week3_report.md) |
| 4 | Graph Algorithms | [`analysis/week4_report.md`](analysis/week4_report.md) |
| 5 | Dynamic Programming | [`analysis/week5_report.md`](analysis/week5_report.md) |
| 6 | Dynamic Programming II | [`analysis/week6_report.md`](analysis/week6_report.md) |
| 7 | Randomized Algorithms | [`analysis/week7_report.md`](analysis/week7_report.md) |
| 8 | Computational Complexity | [`analysis/week8_report.md`](analysis/week8_report.md) |
| 9 | Approximation Algorithms | [`analysis/week9_report.md`](analysis/week9_report.md) |
| 10 | Network Flows | [`analysis/week10_report.md`](analysis/week10_report.md) |
| 11 | String Algorithms | [`analysis/week11_report.md`](analysis/week11_report.md) |
| 12 | Fast Transforms | [`analysis/week12_report.md`](analysis/week12_report.md) |
| 13 | Advanced Data Structures | [`analysis/week13_report.md`](analysis/week13_report.md) |
| 14 | Final Project: Capstone Launch | [`FinalProject/`](FinalProject/) · [`FinalProject/docs/proposal.pdf`](FinalProject/docs/proposal.pdf) |
| 15 | Final Project: Development | [`FinalProject/`](FinalProject/) · [`FinalProject/docs/final_report_draft.pdf`](FinalProject/docs/final_report_draft.pdf) · [`FinalProject/slides/draft_presentation.pptx`](FinalProject/slides/draft_presentation.pptx) |
| 16 | Final Project: Capstone Completion | [`FinalProject/`](FinalProject/) · [`FinalProject/docs/final_report.pdf`](FinalProject/docs/final_report.pdf) · [`FinalProject/slides/final_presentation.pptx`](FinalProject/slides/final_presentation.pptx) |

---

## What this project is

A working laboratory for measuring how algorithms and data structures
actually behave, rather than only reasoning about how they should behave.

It contains fourteen things:

1. **Five sorting algorithms** - an optimized bubble sort, selection sort
   and insertion sort (Week 1), plus merge sort and a randomized quicksort
   (Week 2) - all written to a single explicit contract: reject non-list
   input, never mutate the caller's list, handle empty and single-element
   input, and work on any comparable element type. Because they share that
   contract they are interchangeable in the benchmark harness, which
   [`tests/test_sorting_comparison.py`](tests/test_sorting_comparison.py)
   verifies.
2. **Three data structures** (Week 3) - a binary min-heap and max-heap with
   a priority queue built on them, an AVL tree that rebalances on deletion
   as well as insertion, and a hash table offering both separate chaining
   and linear probing. Each is benchmarked against the Python built-in
   that does the same job (`heapq`, `dict`), with a plain `list` as the
   linear baseline.
3. **Three graph algorithms** (Week 4) - BFS, DFS in both iterative and
   recursive form, and Dijkstra's shortest paths built on the Week 3
   priority queue, over one `Graph` class that holds both an adjacency
   list and a numpy-backed adjacency matrix. The three are deliberately
   one loop with three different containers.
4. **Three dynamic programming problems** (Week 5) - Fibonacci, 0/1
   knapsack and longest common subsequence, each solved three ways:
   plain recursion, top-down memoization and bottom-up tabulation, with
   solution recovery for the two that have one.
5. **Four more dynamic programming algorithms** (Week 6) - a one-row 0/1
   knapsack, matrix chain multiplication, Floyd-Warshall all-pairs
   shortest paths, and the Held-Karp bitmask solution to the traveling
   salesman problem.
6. **Five randomized algorithms** (Week 7) - randomized QuickSort and
   QuickSelect (Las Vegas: always correct, random running time), the
   Fermat and Miller-Rabin primality tests, a Bloom filter and MinHash
   similarity (Monte Carlo: fixed running time, bounded error), each
   measured against a deterministic or exact baseline.
7. **A computational complexity laboratory** (Week 8) - a 3-SAT to vertex
   cover reduction that maps certificates both ways and extends to
   independent set and clique, exact backtracking solvers for subset sum,
   SAT and vertex cover, a vertex cover 2-approximation, nearest-neighbor
   TSP with 2-opt, and greedy and local-search heuristics, each timed next
   to the polynomial-time verifier for its answers.
8. **Approximation algorithms** (Week 9) - vertex cover by matching and by
   LP rounding, set cover by greedy and by deterministic and randomized LP
   rounding, greedy facility location, MST-doubling metric TSP and
   randomized and local-search Max-Cut, each measured against the exact
   optimum where it can be computed and against the polynomial-time bound
   its guarantee is proved with.
9. **A flow network solver** (Week 10) - an array-based residual network
   with Edmonds-Karp, FIFO push-relabel and min-cost max-flow, applied to
   bipartite matching, image segmentation and scheduling, with plots,
   animations and a command-line interface.
10. **A string search engine** (Week 11) - KMP, Rabin-Karp, a suffix array
    with LCP and a suffix tree behind one search API, applied to plagiarism
    detection, DNA search over a synthetic genome and autocomplete.
11. **An FFT analyzer** (Week 12) - hand-written recursive and iterative
    FFTs, convolution, matrix multiplication (classical, blocked, Strassen),
    LU and QR factorizations with stability measurements, signal filters and
    spectral analysis, FFT image filters and DCT compression, applied to
    synthetic audio, images and a time series.
12. **An advanced data structures package** (Week 13) - a segment tree
    with lazy propagation, Fenwick trees, a persistent segment tree and a
    persistent treap map, a bit vector with constant-time rank and sampled
    select, balanced and Huffman-shaped wavelet trees, and cache-oblivious
    matrix operations and tree layouts measured with an LRU cache
    simulator, applied to range queries with time travel, a mini version
    control system and a DNA index over synthetic sequences.
13. **A benchmarking framework** that generates eight different shapes of
   input, times an algorithm - or, since Week 3, any operation on a
   structure - over repeated runs with `time.perf_counter`, reports mean,
   standard deviation, minimum and maximum, fits the measurements against
   O(n), O(n log n) and O(n²) reference models, plots the comparison, and
   stores the results as CSV for later retrieval.
14. **A performance study each week** built from a real run of that
   framework - charts, a results table, and a report on what the
   measurements actually show.

The remaining directory, `src/searching/`, is the semester's scaffolding.
It is a real Python package with a documented placeholder, ready for a
later week.

---

## Project structure

```
Advanced Algorithms/
├── README.md                       This file
├── SUBMISSION.md                   Cover document for the Week 1 submission
├── requirements.txt                Pinned dependency versions (pip freeze)
├── setup.py                        Packaging metadata; `pip install -e .`
├── check_environment.py            Environment verification script
├── .gitignore
├── .github/workflows/tests.yml     CI: runs the test suite on every push
├── src/
│   ├── sorting/
│   │   ├── basic_sorts.py          Bubble (optimized), selection, insertion
│   │   ├── merge_sort.py           Merge sort + linear merge helper
│   │   ├── quick_sort.py           Randomized quicksort, 2-way and 3-way
│   │   └── advanced_sorts.py       Reserved for a later week
│   ├── structures/
│   │   ├── heap.py                 MinHeap, MaxHeap, PriorityQueue
│   │   ├── avl_tree.py             AVL tree with deletion rebalancing
│   │   └── hash_table.py           Separate chaining and linear probing
│   ├── dp_advanced/
│   │   ├── space_optimized_knapsack.py     0/1 knapsack in one row
│   │   ├── matrix_chain_multiplication.py  Recursive, memoized, bottom-up
│   │   ├── floyd_warshall.py               All-pairs paths, negative edges
│   │   └── bitmask_traveling_salesman.py   Held-Karp and brute force
│   ├── randomized/
│   │   ├── randomized_quicksort.py   Randomized and fixed-pivot quicksort
│   │   ├── randomized_selection.py   QuickSelect and median of medians
│   │   ├── montecarlo_primality.py   Fermat, Miller-Rabin, trial division
│   │   ├── bloom_filter.py           Bloom filter, double hashing
│   │   └── minhash_similarity.py     MinHash Jaccard estimation
│   ├── complexity/
│   │   ├── reduction_demo.py         3-SAT to vertex cover, IS, clique; verifiers
│   │   ├── subset_sum_backtracking.py  Backtracking, greedy, random restart
│   │   ├── satisfiability_solver.py  Backtracking, DPLL, WalkSAT
│   │   ├── vertex_cover_approx.py    2-approximation, max-degree greedy
│   │   └── traveling_salesman_approx.py  Nearest neighbor, 2-opt
│   ├── approximation/
│   │   ├── vertex_cover_2approx.py   Matching 2-approx, LP rounding
│   │   ├── set_cover_lpround.py      Greedy, deterministic and randomized rounding
│   │   ├── facility_location_greedy.py  Greedy against the MILP optimum
│   │   ├── tsp_metric_approx.py      MST doubling; Christofides (networkx)
│   │   └── maxcut_randomized.py      Random cut, local search, brute force
│   ├── flow_network_solver/        The instructions' FlowNetworkSolver/ project
│   │   ├── main.py                   Command-line interface
│   │   ├── core/                     network, edmonds_karp, push_relabel, min_cost_flow
│   │   ├── applications/             matching, image_seg, scheduling
│   │   ├── visualization/            plot_network, animate_flow
│   │   ├── utils/                    generators, validators
│   │   └── examples/                 Two sample input graphs
│   ├── string_search_engine/       The instructions' StringSearchEngine/ project
│   │   ├── core/                     kmp, rabin_karp, suffix_array, suffix_tree, search_engine
│   │   ├── applications/             plagiarism, dna_search, autocomplete
│   │   ├── visualization/            plot_suffix_array, draw_suffix_tree
│   │   ├── utils/                    text_loader, rolling_hash, generators
│   │   └── examples/                 Synthetic genome and two short documents
│   ├── fft_analyzer/               The instructions' FFTAnalyzer/fft_analyzer/ project
│   │   ├── core/                     fft, matrix, numerical
│   │   ├── signal/                   generators, filters, analysis (import as src.fft_analyzer.signal)
│   │   ├── image/                    filters, compression
│   │   ├── applications/             audio_processor, image_processor, data_analyzer
│   │   ├── visualization/            plots, animations
│   │   └── examples/                 Synthetic WAV and test scene
│   ├── advds/                      The instructions' AdvancedDataStructures/advds/ package
│   │   ├── trees/                    segment_tree, fenwick_tree, persistent_tree
│   │   ├── succinct/                 bit_vector, rank_select, wavelet_tree
│   │   ├── cache_oblivious/          matrix_ops, layouts, cache_sim
│   │   ├── applications/             range_queries, version_control, dna_index
│   │   ├── benchmarks/               performance (the Week 13 benchmark)
│   │   └── examples/                 Synthetic FASTA fragment
│   ├── searching/                  Reserved for a later week
│   ├── graphs/
│   │   ├── graph.py                Graph: adjacency list and numpy matrix
│   │   ├── bfs.py                  Breadth-first traversal, explicit queue
│   │   ├── dfs.py                  Depth-first, iterative and recursive
│   │   └── dijkstra.py             Shortest paths on the Week 3 heap
│   ├── dp/
│   │   ├── fibonacci.py            Naive, memoized and tabulated
│   │   ├── knapsack.py             0/1 knapsack, with solution tracing
│   │   └── lcs.py                  LCS, with subsequence reconstruction
│   └── utils/
│       ├── benchmark.py            BenchmarkResult, AlgorithmBenchmark
│       ├── visualization.py        Supplementary charts, traversal figures
│       ├── graph_generator.py      Seeded sparse/dense/random graphs
│       ├── timer.py                Timer, CallCounter, peak memory
│       ├── matrix_utils.py         Weight matrices, parenthesization cost
│       ├── bitmask_utils.py        Subset operations for Held-Karp
│       ├── random_utils.py         Seeded RNGs, derive_seed, blake2b hashing
│       ├── probability_analysis.py Summaries, Wilson intervals, theory
│       ├── graph_utils.py          Edge sets, G(n, p), complements, checks
│       ├── lp_solver.py            SciPy HiGHS LP and MILP wrappers
│       └── testing_helpers.py      Shared predicates and test fixtures
├── tests/
│   ├── conftest.py                 Shared fixtures and parametrisation
│   ├── test_sorting.py             Week 1 sorting algorithm tests
│   ├── test_merge_sort.py          Merge sort tests
│   ├── test_quick_sort.py          QuickSort tests
│   ├── test_sorting_comparison.py  All five algorithms must agree
│   ├── test_heap.py                Heap and priority queue tests
│   ├── test_avl_tree.py            AVL invariants after every operation
│   ├── test_hash_table.py          Both strategies, tombstones, rehashing
│   ├── test_data_structure_comparison.py   All three structures must agree
│   ├── test_graph_representation.py  List and matrix must agree
│   ├── test_bfs.py                 BFS order against an independent oracle
│   ├── test_dfs.py                 Iterative and recursive must match
│   ├── test_dijkstra.py            Hand-computed paths, negative weights
│   ├── test_graph_benchmark.py     The harness runs and writes its outputs
│   ├── test_fibonacci.py           Three variants agree; the memo is hit
│   ├── test_knapsack.py            Brute-force oracle; trace_solution
│   ├── test_lcs.py                 Reconstruction is a real subsequence
│   ├── test_dp_benchmark.py        The harness runs and writes its outputs
│   ├── test_space_optimized_knapsack.py   Why the scan runs downward
│   ├── test_matrix_chain_multiplication.py  Six hand-checked chains
│   ├── test_floyd_warshall.py      CLRS matrix, agreement with Dijkstra
│   ├── test_bitmask_tsp.py         Bitmask DP against brute force
│   ├── test_benchmark_comparison.py  The harness runs and writes its outputs
│   ├── test_randomized_quicksort.py  Expected comparisons, n(n-1)/2 worst case
│   ├── test_randomized_selection.py  Every rank, both algorithms, seeded
│   ├── test_montecarlo_primality.py  Liar counts, the fixed-base attack
│   ├── test_bloom_filter.py        No false negatives; PYTHONHASHSEED-proof
│   ├── test_minhash_similarity.py  Estimates against exact Jaccard
│   ├── test_randomized_benchmark.py  Same seed, same CSV; outputs written
│   ├── test_reduction_demo.py      Reduction anchors, 200 formulas; smoke run
│   ├── test_subset_sum_backtracking.py  Agreement with the DP; worst case
│   ├── test_satisfiability_solver.py  Both complete solvers against brute force
│   ├── test_vertex_cover_approx.py  Ratio exactly 2 on path, star, K3,3
│   ├── test_tsp_approx.py          4-city and line anchors; 2-opt never worse
│   ├── week9/                      Week 9's five test files (names shared with Weeks 6 and 8)
│   ├── week10/                     Week 10's seven test files
│   ├── week11/                     Week 11's seven test files
│   ├── week12/                     Week 12's seven test files
│   ├── week13/                     Week 13's eight test files
│   ├── test_searching.py           Reserved for a later week
│   └── test_utils.py               Benchmarking framework tests
├── benchmarks/
│   ├── sorting_benchmarks.py       The Week 1 end-to-end benchmark driver
│   ├── week2_performance.py        The Week 2 divide-and-conquer benchmark
│   ├── week3_structures_benchmark.py   The Week 3 data structures benchmark
│   ├── week4_graph_benchmark.py    The Week 4 graph benchmark
│   ├── week5_dp_benchmark.py       The Week 5 DP benchmark
│   ├── week6_dp_advanced_benchmark.py  The Week 6 benchmark
│   ├── week7_randomized_benchmark.py   The Week 7 benchmark
│   ├── week8_complexity_benchmark.py   The Week 8 benchmark
│   ├── week9_approx_benchmark.py   The Week 9 benchmark
│   ├── week10_flow_benchmark.py    The Week 10 benchmark
│   ├── week11_benchmark_search.py  The Week 11 benchmark
│   ├── week12_benchmark.py         The Week 12 benchmark
│   ├── week13_benchmark.py         The Week 13 benchmark (calls src/advds/benchmarks)
│   ├── complexity_validation.py    Reserved for a later week
│   └── results/                    Week 2 and Week 3 charts and measurements
├── analysis/
│   ├── week2_report.md             Week 2 technical report
│   ├── week2_recurrences.md        Master Theorem solutions
│   ├── week3_report.md             Week 3 technical report
│   ├── week4_report.md             Week 4 technical report
│   ├── week5_report.md             Week 5 technical report
│   ├── week6_report.md             Week 6 technical report
│   ├── week7_report.md             Week 7 technical report
│   ├── week8_report.md             Week 8 technical report
│   ├── week9_report.md             Week 9 technical report
│   ├── week10_report.md            Week 10 technical report
│   ├── week11_report.md            Week 11 technical report
│   ├── week12_report.md            Week 12 technical report
│   └── week13_report.md            Week 13 technical report
├── docs/
│   ├── performance_analysis.md     The Week 1 report (generated)
│   ├── AI_USE.md                   AI use disclosure, every week
│   └── figures/                    Week 1 charts (PNG)
├── tools/
│   ├── build_report.py             Renders the Week 1 report from the result CSVs
│   ├── week2_facts.py              Prints every figure the Week 2 report quotes
│   ├── week2_sync_report.py        Keeps the Week 2 report's tables in step with the CSVs
│   ├── build_week2_pdf.py          Builds the Week 2 submission PDF
│   ├── week3_facts.py              Prints every figure the Week 3 report quotes
│   ├── build_week3_pdf.py          Builds the Week 3 submission PDF
│   ├── week4_facts.py              Prints every figure the Week 4 report quotes
│   ├── build_week4_pdf.py          Builds the Week 4 submission PDF
│   ├── week5_facts.py              Prints every figure the Week 5 report quotes
│   ├── build_week5_pdf.py          Builds the Week 5 submission PDF
│   ├── week6_facts.py              Prints every figure the Week 6 report quotes
│   ├── build_week6_pdf.py          Builds the Week 6 submission PDF
│   ├── week7_facts.py              Prints every figure the Week 7 report quotes
│   ├── build_week7_pdf.py          Builds the Week 7 submission PDF
│   ├── week8_facts.py              Prints every figure the Week 8 report quotes
│   ├── build_week8_pdf.py          Builds the Week 8 submission PDF
│   ├── week9_facts.py              Prints every figure the Week 9 report quotes
│   ├── build_week9_pdf.py          Builds the Week 9 submission PDF
│   ├── week10_facts.py             Prints every figure the Week 10 report quotes
│   ├── build_week10_pdf.py         Builds the Week 10 submission PDF
│   ├── week11_facts.py             Prints every figure the Week 11 report quotes
│   ├── build_week11_pdf.py         Builds the Week 11 submission PDF
│   ├── week12_facts.py             Prints every figure the Week 12 report quotes
│   ├── build_week12_pdf.py         Builds the Week 12 submission PDF
│   ├── week13_facts.py             Prints every figure the Week 13 report quotes
│   ├── build_week13_pdf.py         Builds the Week 13 submission PDF
│   ├── md_to_pdf.py                Markdown to PDF export
│   └── package_submission.sh       Builds the Week 1 submission zip and PDF
├── submissions/                    What was handed in, one folder per week
├── notebooks/                      Reserved for exploratory work
└── examples/
    ├── week2_demo.py               Runnable Week 2 demonstration
    ├── week3_demo.py               Runnable Week 3 demonstration
    ├── week4_demo.py               Runnable Week 4 demonstration
    ├── week5_demo.py               Runnable Week 5 demonstration
    ├── week6_demo.py               Runnable Week 6 demonstration
    ├── week7_demo.py               Runnable Week 7 demonstration
    ├── week8_demo.py               Runnable Week 8 demonstration
    ├── week9_demo.py               Runnable Week 9 demonstration
    ├── week10_demo.py              Runnable Week 10 demonstration
    ├── week11_demo.py              Runnable Week 11 demonstration
    ├── week12_signal_demo.py       Week 12 signal demonstration
    ├── week12_audio_demo.py        Week 12 audio demonstration
    ├── week12_image_demo.py        Week 12 image demonstration
    ├── week13_range_query_demo.py  Week 13 range-query demonstration
    ├── week13_vcs_demo.py          Week 13 version-control demonstration
    └── week13_dna_demo.py          Week 13 DNA index demonstration
```

---

## Setup

Requires Python 3.9 or later. Developed and measured on Python 3.12.4.

```bash
git clone https://github.com/RDeibel2025/CTX-Advanced-Algorithms.git
cd CTX-Advanced-Algorithms

python3 -m venv algorithms_course
source algorithms_course/bin/activate        # macOS / Linux
# .\algorithms_course\Scripts\activate       # Windows

pip install --upgrade pip
pip install -r requirements.txt
```

The nine required packages are numpy, matplotlib, pandas, jupyter, pytest,
scipy, scikit-learn, plotly and seaborn. Week 4 adds `networkx`, which
draws the traversal figures. `requirements.txt` also pins
`markdown`, which only `tools/md_to_pdf.py` uses when exporting
`SUBMISSION.md` to PDF; nothing in `src/`, `tests/` or `benchmarks/`
depends on it.

---

## Verifying the environment

```bash
python check_environment.py
```

Checks the Python version, imports all nine packages and prints their
versions, confirms every required directory and file exists, and confirms
Git is available and this directory is a working tree. It exits `0` when
everything passes and `1` when anything fails, naming each failure.

---

## Running the tests

```bash
pytest tests/ -v
```

Covering: every required edge case against all three algorithms
(empty, single element, sorted, reverse sorted, duplicates, all identical,
negatives, mixed signs, 1,000-element arrays), output correctness as
*both* ordered and a permutation of the input, stability, `TypeError` on
non-list input, non-mutation of the caller's list, direct comparison
counting to prove bubble sort's early exit is present, and the
benchmarking framework itself - its eight generators, its seeding, its
statistics, its rejection of deliberately broken sorts, and its CSV
round trip.

Week 3 adds four suites: the heap property after every insert and
extract, `heapify` on arbitrary input, and priority-queue order and
stability; the AVL balance and stored-height invariants checked after
every operation of randomised sequences of 1,000 and more, with height
held to the theoretical bound; both hash-table strategies through insert,
get, delete, rehash and load factor, including the linear-probing
tombstone case; and a cross-check that all three structures agree on
membership for the same keys.

Week 4 adds five more: the adjacency list and the adjacency matrix must
agree on every ordered pair of nodes; BFS visit order is checked against
an independent brute-force level expansion; iterative and recursive DFS
must return identical orders, and the recursion limit must be restored
afterwards; Dijkstra is checked against a hand-computed graph, against
BFS hop levels on unweighted input, and against its own O(V^2) baseline;
and the benchmark harness is run end to end to confirm it writes every
output.

Week 5 adds four more: all three variants of each DP problem agree with
each other and with an independent oracle (brute force over subsets for
knapsack, a subsequence checker for LCS, the closed-form call count for
Fibonacci); the memo table is proved to be hit rather than merely
allocated; `trace_solution` returns items that fit and sum to the
optimum; and `lcs_reconstruct` returns a genuine subsequence of both
inputs.

Week 6 adds five more, each asserting against values checked by hand: the
knapsack proof test (a downward scan gives 7, an upward one 9), six matrix
chains including the CLRS example, the CLRS all-pairs distance matrix and
agreement with Week 4's Dijkstra, the four-city tour, and the benchmark
harness end to end.

Week 7 adds six more: QuickSort comparison counts against
2(n+1)H_n - 4n and exactly n(n-1)/2 for the fixed pivot on sorted input;
both selection algorithms at every rank; the hand-counted Fermat and
strong-liar table and the fixed-base attack on 3,215,031,751; a Bloom
filter that never returns a false negative and builds identical bits
under two `PYTHONHASHSEED` values; MinHash estimates against exact Jaccard
similarity; and the benchmark run twice with the same seed, which must
produce the same CSV apart from the timing columns.

Week 8 adds five more: the 3-SAT to vertex cover reduction against
hand-checked anchors (13 nodes, 20 edges and k = 8 for the three-clause
formula; 30 nodes, 51 edges, k = 19 and a minimum cover of 20 for the
unsatisfiable eight-clause one) and against brute force on 200 random
formulas, plus a smoke run of the benchmark; subset-sum backtracking
against the pseudo-polynomial DP; backtracking and DPLL against brute force
on 100 random formulas; the vertex cover 2-approximation at ratio exactly 2
on the path, the star and K3,3; and nearest neighbor on the 4-city and
points-on-a-line anchors, with 2-opt never making a tour worse.

Week 9's five test files live in `tests/week9/`, because two of the
required names (`test_vertex_cover_approx.py` and
`test_benchmark_comparison.py`) already belong to Weeks 8 and 6; `pytest
tests/` collects both copies. They check vertex cover on the triangle (LP
value 1.5) and the star, the set-cover instance where greedy picks three
sets against an optimum of two, MST doubling on the unit square and the
points on a line (48, the optimum), exact Max-Cut on K4, the 5-cycle and
K3,3, the facility-location anchor with optimum 19, and a smoke run of the
benchmark.

Week 10's seven test files live in `tests/week10/`. They check all three
solvers on the CLRS network (max flow 23, min cut {0, 1, 2, 4}), the
min-cost instance with flow 6 and cost 24, agreement with networkx on 50
random networks and 20 random cost networks, validators that catch a
hand-broken flow, the matching, scheduling and segmentation anchors, and
smoke runs of the benchmark and the command line.

Week 11's seven test files live in `tests/week11/`. They check the KMP
failure arrays and matches, the Rabin-Karp spurious-hit counts at small
moduli, the suffix arrays, LCP arrays and suffix-tree node counts for
banana, mississippi and abracadabra, 300 random searches on which all four
methods agree with a naive scan, the plagiarism, FASTA and autocomplete
anchors, and a smoke run of the benchmark.

Week 12's seven test files live in `tests/week12/`. They check both FFTs
against numpy on random vectors up to 2^20 points, the convolution and LU
anchors, the pivoting failure on a matrix with a 1e-20 pivot, Hilbert
condition numbers and orthogonality losses, the cancellation cases, the
filters on a two-tone signal, the FFT image filters against scipy, the DCT
and quantization tables, the three applications, and a smoke run of the
benchmark. numpy and scipy appear in these tests only as the independent
reference.

Week 13's eight test files live in `tests/week13/`. They check the
segment tree and both Fenwick trees on the array
`[5, 2, 8, 1, 9, 3, 7, 4, 6, 0]` and on random operation sequences against
a plain list, the persistent tree's node counts (exactly log2 n + 1 new
nodes per point set) and its unchanged old versions, rank and select on 20
random bit vectors, the wavelet trees against brute force on 200 queries
per method, the six exact simulated miss counts for transpose and
multiply, the van Emde Boas order, the range-query, version-control and
DNA anchors (FM pattern counts on `synthetic_dna(100000, 42)` against a
naive scan), the three demos, and a smoke run of the benchmark.
`int.bit_count`, `np.flatnonzero` and numpy's `.T` and `@` appear in these
tests only as the independent reference.

The docstring examples are executable too:

```bash
pytest --doctest-modules src/
```

---

## Week 13: advanced data structures - range queries, persistence, succinct structures and cache-oblivious methods

No new dependencies. `src/advds/` is the instructions'
`AdvancedDataStructures/advds/` package; the repository holds every week's
project, so it sits under `src/` like Weeks 1-12. The report is
[`analysis/week13_report.md`](analysis/week13_report.md), the
instructions' `docs/chapter12_report.md` under this repository's weekly
naming (this is Chapter 13 in the course text). Week 13's tests are in
[`tests/week13/`](tests/week13/) and its outputs in
[`benchmarks/results/week13/`](benchmarks/results/week13/).

Each structure halves a different axis of its problem. The segment tree
halves the index range and the Fenwick tree splits it by low bits; the
persistent tree copies one halved path per update, so every old version
stays queryable; rank/select cuts a bit vector into fixed levels of 2,048,
256, 64 and 8 bits; the wavelet tree halves the alphabet at each level;
the recursive matrix operations and the van Emde Boas layout halve until a
piece fits a cache block whose size the code is never told. Every
structure and query is hand-written: no `bisect`, `int.bit_count`,
`np.cumsum`, `np.searchsorted` or `np.unpackbits` answers a query. numpy
holds storage and does build-time array preparation, `np.lexsort` sorts
the suffix array, and library calls appear only in the tests and as
labelled references in the benchmark.

Conventions: indices are 0-based and the core structures take half-open
ranges `[l, r)`. The two application classes, `RangeQueryEngine` and
`DNAIndex`, take inclusive `l, r`, because the instructions phrase them
that way ("how many A's in range [l, r]"), and convert once at the
boundary. `rank1(i)` counts the 1s in `[0, i)`; `select1(k)` and
`range_quantile(l, r, k)` are 1-based. DNA bases sort A < C < G < T, and
the FM-index's `$` sorts before them. The optional segment-tree
visualization from the instructions is not built.

### What is in the package

| Module | Contents |
|---|---|
| [`trees/segment_tree.py`](src/advds/trees/segment_tree.py) | `SegmentTree`: range sum, min and max with lazy range add |
| [`trees/fenwick_tree.py`](src/advds/trees/fenwick_tree.py) | `FenwickTree` (point update, prefix and range sums) and `RangeFenwick` (range add and range sum with two trees) |
| [`trees/persistent_tree.py`](src/advds/trees/persistent_tree.py) | `PersistentSegmentTree` (path copying with permanent tags, every version queryable) and `PersistentMap` (a treap with Merkle hashes) |
| [`succinct/bit_vector.py`](src/advds/succinct/bit_vector.py) | `BitVector`: bits packed into 64-bit words |
| [`succinct/rank_select.py`](src/advds/succinct/rank_select.py) | `RankSelect`: constant-time `rank1` and `rank0` from a 7.8125% directory; `select1` and `select0` from a sample at every 512th bit of each kind |
| [`succinct/wavelet_tree.py`](src/advds/succinct/wavelet_tree.py) | `WaveletTree` (balanced and Huffman shapes): `access`, `rank`, `select`, `range_count`, `range_count_values`, `range_quantile`, `frequencies`, `decode`; `zero_order_entropy` |
| [`cache_oblivious/matrix_ops.py`](src/advds/cache_oblivious/matrix_ops.py) | `naive_transpose`, `co_transpose`, `naive_matmul`, `co_matmul`, `z_order`, and `trace_transpose` and `trace_matmul`, the address traces the simulator replays |
| [`cache_oblivious/layouts.py`](src/advds/cache_oblivious/layouts.py) | `veb_order`, `bfs_layout`, `build_bfs_tree`, `build_veb_tree`, `search`, `blocks_per_search` |
| [`cache_oblivious/cache_sim.py`](src/advds/cache_oblivious/cache_sim.py) | `LRUCache`: a fully associative LRU cache of M words in blocks of B that counts misses |
| [`applications/range_queries.py`](src/advds/applications/range_queries.py) | `RangeQueryEngine`: sum, min and max over inclusive ranges, with queries on any earlier version |
| [`applications/version_control.py`](src/advds/applications/version_control.py) | `MiniVCS`: commits stored as persistent maps, diffs pruned by Merkle hash, node-sharing statistics |
| [`applications/dna_index.py`](src/advds/applications/dna_index.py) | `DNAIndex` (window counts and quantiles, FM-index pattern counts), `build_suffix_array`, `bwt_from_suffix_array`, `synthetic_dna`, FASTA reading and writing |
| [`benchmarks/performance.py`](src/advds/benchmarks/performance.py) | The Week 13 benchmark; `benchmarks/week13_benchmark.py` calls its `main()` |

The [`examples/`](src/advds/examples/) folder holds
`synthetic_fragment.fa`, 20,000 **synthetic** bases drawn uniformly from
A, C, G and T with seed 42. It is not a real genome.

```python
from src.advds import SegmentTree, PersistentSegmentTree, BitVector, RankSelect
from src.advds import WaveletTree, DNAIndex, synthetic_dna, veb_order
from src.advds import LRUCache, trace_transpose

A = [5, 2, 8, 1, 9, 3, 7, 4, 6, 0]
st = SegmentTree(A)
st.query_sum(2, 7)                         # 28  (half-open [2, 7))
st.range_add(3, 8, 10); st.query_max(2, 6) # 19

pt = PersistentSegmentTree(A)
v1 = pt.range_add(0, 0, 10, 1)             # new version 1
pt.query_sum(0, 0, 10), pt.query_sum(v1, 0, 10)   # (45, 55)

rs = RankSelect(BitVector.from_string("1011000111010010"))
rs.rank1(8), rs.select1(4)                 # (4, 7)

wt = WaveletTree("ACGTACGTTGCA")
wt.range_count("A", 2, 10), wt.range_quantile(3, 9, 3)   # (1, 'G')

idx = DNAIndex(synthetic_dna(100000, 42))
idx.count("A", 1000, 1999), idx.pattern_count("GATTACA")  # (254, 8), inclusive range

veb_order(3)                               # [1, 2, 4, 5, 3, 6, 7]
trace_transpose(64, "naive", LRUCache(1024, 16))       # 4352 misses
trace_transpose(64, "recursive", LRUCache(1024, 16))   # 512 misses
```

### Running the demonstrations, tests and benchmark

```bash
python examples/week13_range_query_demo.py
```

Builds the engine on `[5, 2, 8, 1, 9, 3, 7, 4, 6, 0]`, applies a range add,
a set and an add (one new version each), and queries every version again.

```bash
python examples/week13_vcs_demo.py
```

Makes ten commits over 20 synthetic files, then prints the log, two
Merkle-pruned diffs and how many nodes the commits share.

```bash
python examples/week13_dna_demo.py
```

Reads (or creates) `src/advds/examples/synthetic_fragment.fa`, prints base
frequencies, window counts, k-th smallest bases and FM-index counts for
`GATTACA`, `ACGT` and `CG`, then checks the anchors on
`synthetic_dna(100000, 42)`. Each demo runs in about a second.

```bash
pytest tests/week13 -q
```

```bash
pytest --doctest-modules src/advds
```

```bash
python benchmarks/week13_benchmark.py
```

Seven studies: the segment tree against the Fenwick tree for n = 2^10
to 2^20 (the naive `sum` over a slice to 2^16); the persistent tree's new
nodes, memory and query time for n = 2^10 to 2^18 (2^19 and 2^20 are
capped); `rank1` and `select1` for n = 2^16 to 2^24 bits at densities 0.5
and 0.1 (the `int.bit_count` reference to 2^20); wavelet-tree space and
query time on synthetic DNA of 10^4 to 10^6 bases and on this README as an
English text sample; simulated LRU misses for transpose (n = 32 to 256)
and multiply (n = 16 to 64) at three cache settings, with wall-clock times
of the real functions and numpy as the library reference; blocks per
search in BFS and van Emde Boas layouts for h = 10 to 20 at B = 16 and 64;
and the node sharing of a 40-commit synthetic version history. The full
run takes about two minutes and writes `benchmark.csv`,
`segment_vs_fenwick.png`, `persistent_overhead.png`, `rank_select.png`,
`wavelet_compression.png`, `cache_misses.png`, `layout_blocks.png` and
`vcs_history.png` to
[`benchmarks/results/week13/`](benchmarks/results/week13/). A size outside
a configured limit is not run; it is written as a capped row with blank
measurements, and the reason is printed. PNGs are saved as palette images
under 100 KB. The committed results were produced with the versions
`requirements.txt` pins. The master seed defaults to 42 and `--seed`
changes it. For a smoke run of a few seconds, written somewhere else so it
does not overwrite the committed results:

```bash
python benchmarks/week13_benchmark.py --smoke --out /tmp/week13_smoke --seed 42
```

To redraw the figures from the committed `benchmark.csv` without measuring
anything again:

```bash
python benchmarks/week13_benchmark.py --redraw
```

Every benchmark figure quoted in the Week 13 report is recomputed from the
CSV by `python tools/week13_facts.py`. As in earlier weeks, the code,
tests and report were drafted with Claude Code from my specification; see
[`docs/AI_USE.md`](docs/AI_USE.md).

---

## Week 12: fast transforms, numerical stability, and signal and image processing

No new dependencies. `src/fft_analyzer/` is the instructions'
`FFTAnalyzer/fft_analyzer/` project; the repository holds every week's
project, so it sits under `src/` like Weeks 1-11. Its sub-package keeps
the instructions' name `signal` although the standard library has a module
of that name, so it is always imported absolutely as
`src.fft_analyzer.signal`, and `import signal` still gives the standard
library module. The report is
[`analysis/week12_report.md`](analysis/week12_report.md). Week 12's tests
are in [`tests/week12/`](tests/week12/) and its outputs in
[`benchmarks/results/week12/`](benchmarks/results/week12/).

The transform, filter, compression and factorization modules make the
same round trip: move the problem to where it is easy, do the easy thing,
move back, and measure what the round trip cost.
Convolution is two FFTs, a pointwise multiply and an inverse FFT
(zero-padded for linear convolution); filtering zeroes FFT bins; compression quantizes 8x8 DCT blocks; solving Ax = b
factors PA = LU and does two triangular solves; QR factors A into Q and R.
No library FFT or linear-algebra routine is used as an implementation:
`np.fft`, `scipy.fft`, `scipy.signal`, `scipy.ndimage` and the numpy and
scipy solvers appear only in the tests as cross-checks and in the
benchmark as rows labelled "library reference". Plain numpy array
arithmetic is used throughout, including `@` for the 8x8 DCT products.

Conventions: the forward FFT uses `exp(-2 pi i kn/N)` and the inverse
divides by N, as `np.fft` does. The radix-2 FFTs need a power-of-two
length; `fft(x, n=...)` zero-pads. The DCT is the orthonormal DCT-II as an
8x8 matrix C, applied as `C @ B @ C.T`. Quantization tables are scaled the
IJG (libjpeg) way, and `round(D / Q)` snaps D / Q to 9 decimals first so an
exact tie rounds the same way (half to even) on every platform. Four places
transform at the exact length when it is not a power of two. `circular_convolve` and
`dominant_period` (the 364-sample series) use the direct DFT, so the bins
stay at the exact length. The spectral-analysis functions (`psd`,
`welch_psd`, `spectrogram`, `peak_frequencies`), used on the 1,000-sample
test signal and the 32,000-sample WAV, take one Cooley-Tukey decimation
step by the largest power-of-two factor over direct DFTs of the odd part.
`fft2` falls back to the direct DFT along an axis whose length is not a
power of two. `process` in the audio application also evaluates single DFT
bins directly, while `fft_filter`, `linear_convolve` and `autocorrelation`
zero-pad to the next power of two.

### What is in the package

| Module | Contents |
|---|---|
| [`core/fft.py`](src/fft_analyzer/core/fft.py) | `dft` (O(N^2)), `fft_recursive`, `fft_iterative`, `fft`, `ifft`, `circular_convolve`, `linear_convolve`, `fft2`, `ifft2`, `rfft_freqs` |
| [`core/matrix.py`](src/fft_analyzer/core/matrix.py) | `matmul_classical`, `matmul_blocked`, `strassen`, `lu_decompose`, `lu_solve`, `solve`, `determinant`, `qr_gram_schmidt` (classical and modified), `qr_householder`, `power_method` |
| [`core/numerical.py`](src/fft_analyzer/core/numerical.py) | `abs_error`, `rel_error`, `norm`, `cond_estimate`, `cond2_power`, `hilbert`, `is_ill_conditioned`, `machine_epsilon`, `kahan_sum`, `cancellation_examples` |
| [`signal/`](src/fft_analyzer/signal/) | generators (`sine`, `multi_tone`, `chirp`, `white_noise`, `pink_noise`), windows and `fft_filter`, and `psd`, `welch_psd`, `spectrogram`, `peak_frequencies`, `autocorrelation` |
| [`image/`](src/fft_analyzer/image/) | `fft_convolve2d`, `gaussian_blur`, `sobel`, `laplacian`, `fft_denoise`, `to_grayscale`; `dct_matrix`, `dct2_block`, `idct2_block`, `quant_table`, `compress`, `psnr` |
| [`applications/`](src/fft_analyzer/applications/) | audio (`load_wav`, `save_wav`, `make_example_wav`, `process`), image (`run_pipeline`), time series (`make_series`, `detrend`, `dominant_period`, `autocorr_peaks`) |
| [`visualization/`](src/fft_analyzer/visualization/) | spectrum, spectrogram, 2-D FFT heatmap, image grid, compression trade-off and condition-number plots; the FFT-stages and filtering GIFs |

The [`examples/`](src/fft_analyzer/examples/) folder holds two
**synthetic** files: `tone_noise.wav` (440 Hz and 3,000 Hz tones plus
seeded white noise, 16 kHz, 2 s) and `test_scene.png` (a 256 x 256
gradient with a disc, a checkerboard and noise). Neither is real data.

```python
from src.fft_analyzer import fft, linear_convolve, solve, determinant
from src.fft_analyzer.signal.generators import sine
from src.fft_analyzer.signal.analysis import peak_frequencies
from src.fft_analyzer.image.compression import quant_table

fft([1, 2, 3, 4])                          # [10, -2+2j, -2, -2-2j]
linear_convolve([1, 2, 3], [0, 1, 0.5])    # [0, 1, 2.5, 4, 1.5], up to rounding
solve([[2, 1, 1], [4, -6, 0], [-2, 7, 2]], [5, -2, 9])   # [1, 1, 2]
determinant([[2, 1, 1], [4, -6, 0], [-2, 7, 2]])         # -16.0

x = sine(50, 1000, 1.0) + 0.5 * sine(120, 1000, 1.0)
peak_frequencies(x, 1000, k=2)             # [50.0, 120.0]
quant_table(50)[0]                         # [16, 11, 10, 16, 24, 40, 51, 61]
```

### Running the demonstrations, tests and benchmark

```bash
python examples/week12_signal_demo.py
```

Prints the FFT, filter, window, pink-noise, chirp and application anchors
and saves a spectrum and a spectrogram.

```bash
python examples/week12_audio_demo.py
```

Low-passes `tone_noise.wav` at 1,000 Hz, saves
`benchmarks/results/week12/audio_filtered.wav`, and prints the peaks
before (440 Hz and 3,000 Hz) and after (440 Hz only).

```bash
python examples/week12_image_demo.py
```

Runs the image pipeline (blur, Sobel, denoise, compression at quality 10,
50 and 90) on `test_scene.png` and prints the PSNR table. Each demo runs
in a few seconds.

```bash
pytest tests/week12 -q
```

```bash
pytest --doctest-modules src/fft_analyzer
```

```bash
python benchmarks/week12_benchmark.py
```

FFT runtime from N = 2^6 to 2^20 (the O(N^2) DFT to 2^12), FFT round-trip
error against eps·log2 N, classical, blocked and Strassen multiplication
from n = 32 to 1,024 (the classical loop is capped above n = 256),
conditioning, solve error and QR orthogonality loss on Hilbert matrices
n = 2 to 12, compression at seven qualities, and the energy a filter leaves
at the removed tone (full record and interior). Every FFT and multiply
result is checked against numpy. The full run takes under half a minute
and writes `benchmark.csv`, `fft_runtime.png`,
`fft_roundtrip_error.png`, `matrix_runtime.png`, `stability.png`,
`compression_tradeoff.png`, `spectrogram.png`, `fft2_heatmap.png`,
`image_filters.png`, `fft_stages.gif`, `filtering.gif` and
`audio_filtered.wav` to
[`benchmarks/results/week12/`](benchmarks/results/week12/). PNGs are
saved as 256-colour palette images at the highest resolution that stays
under 100 KB; `image_filters.png`, six image panels whose seeded pixel noise
does not compress, is the one figure that cannot and is about 220 KB at 90 dpi. The committed
results were produced with the versions `requirements.txt` pins. The master
seed defaults to 42 and `--seed` changes it. For a smoke run of a few
seconds, written somewhere else so it does not overwrite the committed
results:

```bash
python benchmarks/week12_benchmark.py --smoke --out /tmp/week12_smoke --seed 42
```

To redraw the figures, animations and audio from the committed
`benchmark.csv` without measuring anything again:

```bash
python benchmarks/week12_benchmark.py --redraw
```

Every benchmark figure quoted in the Week 12 report is recomputed from the
CSV by `python tools/week12_facts.py`. As in earlier weeks, the code,
tests and report were drafted with Claude Code from my specification; see
[`docs/AI_USE.md`](docs/AI_USE.md).

---

## Week 11: fast pattern matching, indexing and text processing

No new dependencies. `src/string_search_engine/` is the instructions'
`StringSearchEngine/` project; the repository holds every week's project,
so it sits under `src/` like Weeks 1-10. The report is
[`analysis/week11_report.md`](analysis/week11_report.md), which is the
instructions' `chapter10_report.md` under this repository's weekly naming
(this is Chapter 11 in the course text). The benchmark is the instructions'
`benchmark_search.py`, prefixed with the week. Week 11's tests are in
[`tests/week11/`](tests/week11/) and its outputs in
[`benchmarks/results/week11/`](benchmarks/results/week11/).

The four search methods differ in what they store before they search:
KMP stores a failure table for the pattern, Rabin-Karp only the pattern's
hash (it computes one hash per window of the text as it scans), the suffix
array the sorted order of the text's suffixes, and the suffix tree their
shared prefixes as nodes. The suffix
tree is **Option A**: a compressed suffix trie built in linear time from
the suffix array and LCP array, not Ukkonen's algorithm. Every method
returns the same thing: all occurrences, overlapping, as sorted 0-based
positions.

### What is in the package

| Module | Contents |
|---|---|
| [`core/kmp.py`](src/string_search_engine/core/kmp.py) | `compute_lps`, `kmp_search` (with a fallback trace and comparison counts), `naive_search` |
| [`core/rabin_karp.py`](src/string_search_engine/core/rabin_karp.py) | `rabin_karp_search` (with hash-hit and spurious-hit counts), `rabin_karp_multi` |
| [`core/suffix_array.py`](src/string_search_engine/core/suffix_array.py) | `build_suffix_array` (numpy prefix doubling), `build_lcp` (Kasai), `SuffixArray` |
| [`core/suffix_tree.py`](src/string_search_engine/core/suffix_tree.py) | `SuffixTree` (Option A), with a DOT export |
| [`core/search_engine.py`](src/string_search_engine/core/search_engine.py) | `StringSearchEngine`: `find`, `find_all`, `stats`, `recommend` |
| [`applications/`](src/string_search_engine/applications/) | `compare_documents` and `highlight` (plagiarism), `load_fasta` and `GenomeIndex` (DNA), `Autocomplete` |
| [`visualization/`](src/string_search_engine/visualization/) | `plot_suffix_array`, `draw_suffix_tree`, `write_dot` |
| [`utils/`](src/string_search_engine/utils/) | `RollingHash`, `load_text`, and seeded generators for DNA, English-like and periodic text |

The [`examples/`](src/string_search_engine/examples/) folder holds a
**synthetic** genome (three generated sequences of 2,000 bases, not real
data) and two short documents for the plagiarism demo.

```python
from src.string_search_engine import (
    StringSearchEngine, SuffixArray, SuffixTree, compare_documents,
    load_fasta, GenomeIndex, Autocomplete,
)

engine = StringSearchEngine("abracadabra")
engine.find("abra", method="kmp").positions     # [0, 7]; also "rk", "sa", "tree"
engine.find_all("abra")                         # all four methods, checked to agree

sa = SuffixArray("banana")
sa.sa, sa.lcp                                   # ([5, 3, 1, 0, 4, 2], [0, 1, 3, 0, 0, 2])
SuffixTree("mississippi").longest_repeated_substring()   # 'issi'

d1 = "the cat sat on the mat and the dog sat on the log"
d2 = "the dog sat on the mat and the cat sat on the log"
round(compare_documents(d1, d2, k=3).score, 4)  # 0.8182

genome = GenomeIndex(load_fasta(">seq1 sample\nACGTACGTGACG\n>seq2\nTTGACGA\nGACG\n"))
genome.find_gene("GACG")                        # {'seq1': [8], 'seq2': [2, 7]}

words = Autocomplete.from_frequencies({"car": 5, "card": 3, "care": 7,
                                       "careful": 2, "cat": 4, "dog": 6})
words.complete("car", 3)                        # [('care', 7.0), ('car', 5.0), ('card', 3.0)]
```

### Running the demonstration, tests and benchmark

```bash
python examples/week11_demo.py
```

Runs every anchor and prints the KMP fallback trace, a Rabin-Karp
spurious-hit example, the engine's agreement check and recommendation on
1 MB of synthetic DNA, the plagiarism score with highlighted regions, a
search of the synthetic genome, and autocomplete before and after recorded
queries.

```bash
pytest tests/week11 -q
```

```bash
pytest --doctest-modules src/string_search_engine
```

```bash
python benchmarks/week11_benchmark_search.py
```

Query latency and index build time on synthetic DNA and English-like text
from 10 KB to 5 MB, the break-even point between scanning and indexing,
Rabin-Karp collisions by modulus and base, the worst case for each scan,
peak memory while preprocessing, and LCP statistics. Every query is checked
against KMP. The suffix tree is built only while one build stays under 20
seconds, and every cap is written to `size_caps.csv`. The run writes
`search_benchmark.csv`, `size_caps.csv`, `runtime_comparison.png`,
`collision_analysis.png`, `sa_lcp_stats.png`,
`heatmap_dataset_sizes.png`, `memory_use.png`,
`suffix_array_mississippi.png`, `suffix_tree_banana.png` and
`suffix_tree_banana.dot` to
[`benchmarks/results/week11/`](benchmarks/results/week11/). The master
seed defaults to 42 and `--seed` changes it. For a smoke run of a few
seconds, written somewhere else so it does not overwrite the committed
results:

```bash
python benchmarks/week11_benchmark_search.py --smoke --out /tmp/week11_smoke --seed 42
```

Every benchmark figure quoted in the Week 11 report is recomputed from the
CSVs by `python tools/week11_facts.py`. As in earlier weeks, the code,
tests and report were drafted with Claude Code from my specification; see
[`docs/AI_USE.md`](docs/AI_USE.md).

---

## Week 10: network flows, matching and large-scale graph optimization

No new dependencies. `src/flow_network_solver/` is the instructions'
`FlowNetworkSolver/` project; the repository holds every week's project, so
it sits under `src/` like Weeks 1-9. The report is
[`analysis/week10_report.md`](analysis/week10_report.md), which is the
instructions' `ch9_report.md` under this repository's weekly naming.
Week 10's tests are in [`tests/week10/`](tests/week10/) and its outputs in
[`benchmarks/results/week10/`](benchmarks/results/week10/).

Every solver and application works on one structure, the residual graph,
stored as flat arrays: edge `i` and its reverse `i ^ 1` are a pair. networkx
is used only as a cross-check in tests and for drawing, never as a solver.

### What is in the package

| Module | Contents |
|---|---|
| [`core/network.py`](src/flow_network_solver/core/network.py) | `Network`, `FlowResult`, `min_cut`, `cut_edges`, `cut_value` |
| [`core/edmonds_karp.py`](src/flow_network_solver/core/edmonds_karp.py) | `edmonds_karp` (BFS shortest augmenting paths) |
| [`core/push_relabel.py`](src/flow_network_solver/core/push_relabel.py) | `push_relabel` (FIFO, gap heuristic, global relabel, convergence profile) |
| [`core/min_cost_flow.py`](src/flow_network_solver/core/min_cost_flow.py) | `min_cost_max_flow` (successive shortest paths with Johnson potentials) |
| [`applications/`](src/flow_network_solver/applications/) | `bipartite_matching`, `draw_matching`, `segment`, `save_segmentation`, `schedule` |
| [`visualization/`](src/flow_network_solver/visualization/) | `plot_network`, `save_network_figure`, `animate_edmonds_karp`, `animate_push_relabel` |
| [`utils/`](src/flow_network_solver/utils/) | seeded generators and the flow validators |

```python
from src.flow_network_solver import (
    Network, edmonds_karp, push_relabel, min_cost_max_flow, min_cut,
    bipartite_matching, schedule, segment,
)

edges = [(0, 1, 16), (0, 2, 13), (2, 1, 4), (1, 3, 12), (3, 2, 9),
         (2, 4, 14), (4, 3, 7), (3, 5, 20), (4, 5, 4)]
net = Network.from_edges(6, edges)
edmonds_karp(net, 0, 5).value                   # 23, in 3 augmenting paths
min_cut(net, 0)                                 # {0, 1, 2, 4}
net.reset()                                     # restore capacities for another solver
push_relabel(net, 0, 5).value                   # 23

costs = Network.from_edges(4, [(0, 1, 4, 2), (0, 2, 2, 2), (1, 2, 2, 1),
                               (1, 3, 3, 3), (2, 3, 5, 1)])
result = min_cost_max_flow(costs, 0, 3)
result.value, result.cost                       # (6, 24)

bipartite_matching(["a", "b", "c", "d"], [1, 2, 3, 4],
                   [("a", 1), ("a", 2), ("b", 1), ("c", 2), ("c", 3), ("d", 3)])
# [('a', 1), ('c', 2), ('d', 3)]

schedule(["J1", "J2", "J3", "J4"], ["M1", "M2"],
         {"J1": ["M1"], "J2": ["M1", "M2"], "J3": ["M1"], "J4": ["M2"]},
         {"M1": 2, "M2": 1})
# ({'J1': 'M1', 'J2': 'M1', 'J4': 'M2'}, ['J3'])

segment([[200, 210, 40, 30], [190, 205, 35, 20], [195, 60, 25, 15]])
# ([[1, 1, 0, 0], [1, 1, 0, 0], [1, 0, 0, 0]], 500.002)
```

### The command line

Run from the repository root. Graph input files are plain text: an `n m s t`
header, then `u v cap [cost]` lines. With no `--input`, each mode uses a
built-in example.

```bash
python -m src.flow_network_solver.main --ek --input src/flow_network_solver/examples/clrs_network.txt
```

```bash
python -m src.flow_network_solver.main --pr --input src/flow_network_solver/examples/clrs_network.txt --plot --out /tmp/flow
```

```bash
python -m src.flow_network_solver.main --mcf --input src/flow_network_solver/examples/min_cost_example.txt
```

```bash
python -m src.flow_network_solver.main --match
```

```bash
python -m src.flow_network_solver.main --segment
```

```bash
python -m src.flow_network_solver.main --schedule
```

### Running the demonstration, tests and benchmark

```bash
python examples/week10_demo.py
```

Runs every anchor (the CLRS network with all three solvers and its min cut,
the min-cost instance, matching, scheduling and segmentation), asserting
each result.

```bash
pytest tests/week10 -q
```

```bash
python benchmarks/week10_flow_benchmark.py
```

Runtime scaling on sparse graphs to 50,000 nodes, sparse against dense,
capacity distributions, peak memory, and the applications. Each flow is
validated, and Edmonds-Karp and push-relabel must agree on every timed instance.
A run that passes 20 seconds is aborted and that solver is skipped at larger
sizes; every such cap is written to `size_caps.csv`. A control at n = 10,000
repeats the comparison with one hub edge at the source and one at the sink. The run
writes `flow_benchmark.csv`, `instances.csv`, `size_caps.csv`,
`pr_convergence.csv`, five benchmark figures, `network.png`, `matching.png`, `segmentation.png`,
`ek_animation.gif` and `pr_animation.gif` to
[`benchmarks/results/week10/`](benchmarks/results/week10/). The master seed
defaults to 42 and `--seed` changes it. For a smoke run of a few seconds,
written somewhere else so it does not overwrite the committed results:

```bash
python benchmarks/week10_flow_benchmark.py --smoke --out /tmp/week10_smoke --seed 42
```

Every figure quoted in the Week 10 report is recomputed from the CSVs by
`python tools/week10_facts.py`. As in earlier weeks, the code, tests and
report were drafted with Claude Code from my specification; see
[`docs/AI_USE.md`](docs/AI_USE.md).

---

## Week 9: approximation algorithms

No new dependencies: SciPy (whose HiGHS solver handles every LP and MILP,
through [`src/utils/lp_solver.py`](src/utils/lp_solver.py)) and networkx
are already in `requirements.txt`. Week 9 code lives in its own package,
[`src/approximation/`](src/approximation/). Every approximation is
measured against the exact optimum where one can be computed, and at every
size against the polynomial-time lower bound its guarantee is proved with:
the maximal matching or LP relaxation (vertex cover), the LP relaxation
(set cover), the minimum spanning tree (metric TSP) and |E| (Max-Cut).

**Where the tests and results go.** The repository holds every week's
project. Two required test names (`test_vertex_cover_approx.py`,
`test_benchmark_comparison.py`) and the table name `comparison_table.csv`
already belong to Weeks 6 and 8, so Week 9's tests live in
[`tests/week9/`](tests/week9/) and its outputs in
[`benchmarks/results/week9/`](benchmarks/results/week9/), under the names
the instructions specify.

### The five modules

| Module | Functions |
|---|---|
| [`vertex_cover_2approx.py`](src/approximation/vertex_cover_2approx.py) | `vertex_cover_2approx`, `matching_lower_bound`, `vertex_cover_lp`, `vertex_cover_lp_rounding`, `vertex_cover_exact` (Week 8), `approximation_ratio` |
| [`set_cover_lpround.py`](src/approximation/set_cover_lpround.py) | `set_cover_ip`, `set_cover_lp`, `set_cover_exact`, `set_cover_greedy`, `set_cover_deterministic_rounding`, `set_cover_randomized_rounding`, `frequency`, `random_instance` |
| [`facility_location_greedy.py`](src/approximation/facility_location_greedy.py) | `facility_location_greedy`, `facility_location_exact` (MILP), `total_cost`, `random_instance` |
| [`tsp_metric_approx.py`](src/approximation/tsp_metric_approx.py) | `mst_weight_and_edges`, `tsp_mst_doubling` (our 2-approximation), `tsp_christofides_networkx` (a labelled networkx library comparison), `is_metric` |
| [`maxcut_randomized.py`](src/approximation/maxcut_randomized.py) | `cut_value`, `maxcut_random`, `maxcut_local_search`, `maxcut_exact` |

```python
from src.approximation import (
    vertex_cover_2approx, vertex_cover_lp_rounding, set_cover_greedy,
    set_cover_exact, set_cover_lp, mst_weight_and_edges, tsp_mst_doubling,
    maxcut_exact, facility_location_greedy,
)

triangle = [(0, 1), (0, 2), (1, 2)]
vertex_cover_2approx(range(3), triangle)        # {0, 1}
vertex_cover_lp_rounding(range(3), triangle)    # ({0, 1, 2}, 1.5): LP value 1.5

universe = set(range(1, 15))
subsets = [{1, 3, 5, 7, 9, 11, 13}, {2, 4, 6, 8, 10, 12, 14}, {1, 2},
           {3, 4, 5, 6}, {7, 8, 9, 10, 11, 12, 13, 14}]
set_cover_greedy(universe, subsets)             # ([4, 3, 2], 3.0)
set_cover_exact(universe, subsets)              # ([0, 1], 2.0)
set_cover_lp(universe, subsets)[0]              # 2.0

xs = [0, 1, -2, 4, -8, 16]
line = [[abs(a - b) for b in xs] for a in xs]
mst_weight_and_edges(line)[0]                   # 24, a lower bound on the tour
tsp_mst_doubling(line)                          # (48, [0, 1, 3, 5, 2, 4, 0])

k33 = [(u, v) for u in range(3) for v in range(3, 6)]
maxcut_exact(range(6), k33)[0]                  # 9, every edge

facility_location_greedy([4, 4, 4], [[1, 5, 6], [2, 4, 6], [6, 1, 5],
                                     [6, 2, 4], [5, 6, 1]])   # ({0, 1}, 19.0)
```

### Running the demonstration

```bash
python examples/week9_demo.py
```

Prints and asserts every anchor: vertex cover on the triangle and the star
(2-approximation, LP rounding, LP value, exact), the set-cover instance
where greedy picks three sets against two (the integer program, the LP
solution, greedy, both roundings, exact), the facility-location instance,
MST doubling on the unit square and the points on a line, and Max-Cut on
K4, the 5-cycle and K3,3. It runs in under a second.

### Running the tests and the benchmark

```bash
pytest tests/week9 -q
```

```bash
python benchmarks/week9_approx_benchmark.py
```

Vertex cover, set cover (with 200 randomized-rounding runs per instance for
mean, spread and fix-up rate), facility location, metric TSP and Max-Cut
(200 random cuts and 20 local-search starts per graph). The full run takes
under a minute and a half and writes `approx_ratios.png`,
`cost_vs_optimal.png`, `randomized_maxcut_results.png`,
`comparison_table.csv` and `instances.csv` to
[`benchmarks/results/week9/`](benchmarks/results/week9/). The master seed
defaults to 42 and `--seed` changes it. For a smoke run of about ten
seconds, written somewhere else so it does not overwrite the committed
results:

```bash
python benchmarks/week9_approx_benchmark.py --smoke --out /tmp/week9_smoke --seed 42
```

Every figure quoted in the Week 9 report is recomputed from the CSVs by
`python tools/week9_facts.py`. As in earlier weeks, the code, tests and
report were drafted with Claude Code from my specification; see
[`docs/AI_USE.md`](docs/AI_USE.md).

---

## Week 8: computational complexity

No new dependencies. Week 8 code lives in its own package,
[`src/complexity/`](src/complexity/), with small graph helpers in
[`src/utils/graph_utils.py`](src/utils/graph_utils.py). The theme is the
gap that defines NP: a polynomial-time verifier checks a proposed solution
quickly, while every known exact search for one takes exponential time.

**Where the results go.** The repository holds every week's project, and
the root-level `benchmarks/results/comparison_table.csv` is Week 6's, so
Week 8's outputs live in
[`benchmarks/results/week8/`](benchmarks/results/week8/) under the names
the instructions specify: `runtime_growth.png`, `approximation_quality.png`
and `comparison_table.csv`.

### The five modules

| Module | Functions |
|---|---|
| [`reduction_demo.py`](src/complexity/reduction_demo.py) | `Reduction`, `ReductionResult`, `ThreeSatToVertexCover`, `VertexCoverToIndependentSet`, `IndependentSetToClique`, `reduce_chain`; the verifiers `is_satisfying` and `is_vertex_cover`; `min_vertex_cover_exact` |
| [`subset_sum_backtracking.py`](src/complexity/subset_sum_backtracking.py) | `subset_sum_backtracking` (with node counts), `subset_sum_greedy`, `subset_sum_random_restart`, `subset_sum_dp`, `worst_case_instance`, `satisfiable_instance` |
| [`satisfiability_solver.py`](src/complexity/satisfiability_solver.py) | `sat_backtracking`, `sat_dpll`, `walksat`, `random_3sat` |
| [`vertex_cover_approx.py`](src/complexity/vertex_cover_approx.py) | `vertex_cover_2approx`, `vertex_cover_max_degree_greedy`, `vertex_cover_exact`, `greedy_maximal_matching`, `approximation_ratio` |
| [`traveling_salesman_approx.py`](src/complexity/traveling_salesman_approx.py) | `tsp_nearest_neighbor`, `tsp_nearest_neighbor_best_start`, `tsp_two_opt`, `tour_cost`, `is_valid_tour`, `euclidean_instance` (Week 6's Held-Karp gives the exact optimum) |

```python
from src.complexity import (
    ThreeSatToVertexCover, is_vertex_cover, min_vertex_cover_exact,
    subset_sum_backtracking, subset_sum_greedy, sat_dpll,
    vertex_cover_2approx, tsp_nearest_neighbor, tsp_two_opt,
)

cnf = [[1, 1, 2], [-1, -2, -2], [-1, 2, 2]]            # n = 2 variables, m = 3 clauses
reduction = ThreeSatToVertexCover()
result = reduction.transform((cnf, 2))
(vertices, edges), k = result.target_instance          # 13 nodes, 20 edges, k = 8
print(reduction.explain(result))                       # the construction, step by step
cover = reduction.map_solution_forward((cnf, 2), {1: False, 2: True}, result)
is_vertex_cover(edges, cover), len(cover)              # (True, 8)
reduction.map_solution_back((cnf, 2), cover, result)   # {1: False, 2: True}
len(min_vertex_cover_exact(vertices, edges))           # 8

subset_sum_backtracking([3, 34, 4, 12, 5, 2], 9)       # [5, 4]
subset_sum_greedy([3, 34, 4, 12, 5, 2], 30)            # ([12, 5, 4, 3, 2], 26): misses 30
sat_dpll(cnf, 2)                                       # {1: False, 2: True}

k33 = [(u, v) for u in range(3) for v in range(3, 6)]
len(vertex_cover_2approx(range(6), k33))               # 6, against a minimum of 3

xs = [0, 1, -2, 4, -8, 16]
line = [[abs(a - b) for b in xs] for a in xs]
cost, tour = tsp_nearest_neighbor(line)                # 62, [0, 1, 2, 3, 4, 5, 0]
tsp_two_opt(line, tour)[0]                             # 48, the optimum here
```

### Running the demonstration

```bash
python examples/week8_demo.py
```

Prints the full step-by-step 3-SAT to vertex cover construction for the
three-clause formula and the certificate mapped forward and back, follows
the chain to independent set and clique, solves the subset-sum anchors with
backtracking and greedy, solves the formula with all three SAT methods, and
prints vertex cover sizes (2-approximation, max-degree greedy, exact) on the
path, the star and K3,3 and the TSP anchors with nearest neighbor, 2-opt and
the exact optimum. Every claim printed is asserted. It runs in under a
second.

### Running the benchmark

```bash
python benchmarks/week8_complexity_benchmark.py
```

Subset sum (worst case and satisfiable), random 3-SAT at clause ratios 4.26
and 2.0, vertex cover on random graphs of average degree 4, Euclidean TSP,
and the reduction itself, with the polynomial-time verifier timed on every
certificate returned. An exact solver's size sweep stops before any single
run would pass 30 seconds, and every stop is written to `sweep_limits.csv`.
The run writes `runtime_growth.png`, `approximation_quality.png`,
`comparison_table.csv`, `instances.csv` and `sweep_limits.csv` to
[`benchmarks/results/week8/`](benchmarks/results/week8/).

The master seed defaults to 42; `--seed` changes it, and every instance is
derived from it. For a smoke run of about twenty seconds, written somewhere
else so it does not overwrite the committed results:

```bash
python benchmarks/week8_complexity_benchmark.py --smoke --out /tmp/week8_smoke --seed 42
```

Every figure quoted in the Week 8 report is recomputed from the CSVs by
`python tools/week8_facts.py`. As in earlier weeks, the code, tests and
report were drafted with Claude Code from my specification; see
[`docs/AI_USE.md`](docs/AI_USE.md).

---

## Week 7: randomized algorithms

No new dependencies. Week 7 code lives in its own package,
[`src/randomized/`](src/randomized/). Every random choice draws from a
seeded `random.Random` instance, and the Bloom filter and MinHash hash
with seeded blake2b rather than Python's `hash()`, so results do not
change with `PYTHONHASHSEED`.

### The five algorithms

| Module | Functions |
|---|---|
| [`randomized_quicksort.py`](src/randomized/randomized_quicksort.py) | `randomized_quicksort`, `deterministic_quicksort` (last-element or median-of-three pivot, the baseline Week 2 did not have), `expected_comparisons`, `comparison_std_asymptotic` |
| [`randomized_selection.py`](src/randomized/randomized_selection.py) | `randomized_select` (QuickSelect, k is 1-indexed), `deterministic_select` (median of medians), `median`, `SelectionStats` |
| [`montecarlo_primality.py`](src/randomized/montecarlo_primality.py) | `fermat_test`, `miller_rabin`, `miller_rabin_fixed_bases`, `is_prime_deterministic` (trial division), `is_fermat_liar`, `is_strong_liar`, `count_liars` |
| [`bloom_filter.py`](src/randomized/bloom_filter.py) | `BloomFilter` (Kirsch-Mitzenmacher double hashing, `from_capacity`, `theoretical_fp_rate`) |
| [`minhash_similarity.py`](src/randomized/minhash_similarity.py) | `MinHash`, `jaccard`, `shingles`, `estimate_similarity` |

Helpers: [`src/utils/random_utils.py`](src/utils/random_utils.py)
(`make_rng`, `derive_seed`, `stable_hash64`, seeded list generators) and
[`src/utils/probability_analysis.py`](src/utils/probability_analysis.py)
(`summarize`, `wilson_interval`, `rule_of_three_upper`, and the Bloom and
MinHash theory formulas).

```python
from src.randomized import (
    randomized_quicksort, deterministic_quicksort, expected_comparisons,
    randomized_select, count_liars, miller_rabin, miller_rabin_fixed_bases,
    BloomFilter, jaccard, estimate_similarity,
)

randomized_quicksort([5, 3, 8, 1, 9, 2, 7], seed=42)     # [1, 2, 3, 5, 7, 8, 9]
deterministic_quicksort(list(range(10)), pivot="last",
                        count_comparisons=True)[1]       # 45, which is n(n-1)/2
round(expected_comparisons(1000), 1)                     # 10985.9
randomized_select([5, 3, 8, 1, 9, 2, 7], 4, seed=42)     # 5, the median

count_liars(561)                                         # 318 Fermat liars of 558 bases
miller_rabin_fixed_bases(3_215_031_751, [2, 3, 5, 7])    # True - fooled
miller_rabin(3_215_031_751, k=20, seed=42)               # False - composite

bloom = BloomFilter.from_capacity(1000, 0.01, seed=42)   # 9586 bits, 7 hashes
bloom.add("item-7")
"item-7" in bloom                                        # True; never a false negative

a, b = set(range(60)), set(range(30, 90))
jaccard(a, b)                                            # 0.333...
estimate_similarity(a, b, num_perm=512, seed=42)         # 0.349609375
```

### Running the demonstration

```bash
python examples/week7_demo.py
```

Sorts one seeded list with both QuickSorts and prints their comparison
counts next to the expected value; selects the minimum, median and maximum
with both selection algorithms; runs the three primality tests on 561,
3,215,031,751 (including the fixed-base attack) and 1,000,000,007; builds a
Bloom filter and prints its measured and theoretical false-positive rates;
and estimates one Jaccard similarity at k = 16 and k = 512 next to the true
value. Every claim printed is asserted. It runs in under a second.

### Running the benchmark

```bash
python benchmarks/week7_randomized_benchmark.py
```

QuickSort on random and sorted input with comparison-count distributions,
QuickSelect against median of medians, Fermat and Miller-Rabin error rates
with Wilson intervals and speed against trial division, the Bloom filter
against load and bits per item, and MinHash error against signature length.
The full run takes a little over two minutes and writes
`quicksort_comparison.png`, `selection_runtime.png`, `primality_accuracy.png`,
`bloom_filter_fp_rate.png`, `minhash_similarity_plot.png` and
`summary_table.csv` (plus `week7_comparison_counts.csv` and
`week7_selection_ratios.csv`) to [`benchmarks/results/`](benchmarks/results/).
Four rows are projections and are marked `projected` in the CSV.

The master seed defaults to 42; `--seed` changes it, and every sub-seed is
derived from it and recorded in the CSV. For a smoke run of about ten seconds,
written somewhere else so it does not overwrite the committed results:

```bash
python benchmarks/week7_randomized_benchmark.py --smoke --out /tmp/week7_smoke --seed 42
```

Every figure quoted in the Week 7 report is recomputed from the CSV by
`python tools/week7_facts.py`. As in earlier weeks, the code, tests and
report were drafted with Claude Code from my specification; see
[`docs/AI_USE.md`](docs/AI_USE.md).

---

## Week 6: dynamic programming II

No new dependencies. Week 6 code lives in its own package,
[`src/dp_advanced/`](src/dp_advanced/), separate from Week 5's `src/dp/`.

### The four algorithms

| Module | Functions |
|---|---|
| [`space_optimized_knapsack.py`](src/dp_advanced/space_optimized_knapsack.py) | `knapsack_space_optimized` (one row of W + 1 cells), `knapsack_ascending_scan` (deliberately wrong: the same loop run upward, which solves unbounded knapsack), `knapsack_space_optimized_with_items`, `compare_with_standard`, `print_comparison` |
| [`matrix_chain_multiplication.py`](src/dp_advanced/matrix_chain_multiplication.py) | `mcm_recursive`, `mcm_memoized`, `mcm_bottom_up` (CLRS m and s tables), `optimal_parenthesization`, `matrix_chain_order` |
| [`floyd_warshall.py`](src/dp_advanced/floyd_warshall.py) | `floyd_warshall` (distance and predecessor matrices), `floyd_warshall_3d`, `reconstruct_path`, `all_pairs_dijkstra` (Week 4's Dijkstra from every source), `NegativeCycleError` |
| [`bitmask_traveling_salesman.py`](src/dp_advanced/bitmask_traveling_salesman.py) | `tsp_bitmask` (Held-Karp), `tsp_brute_force` |

Helpers: [`src/utils/matrix_utils.py`](src/utils/matrix_utils.py) (weight
matrices from a Week 4 `Graph`, seeded random matrices, and
`parenthesization_cost`, which prices a parenthesization string so tests can
verify it by cost) and [`src/utils/bitmask_utils.py`](src/utils/bitmask_utils.py)
(the subset operations Held-Karp uses).

```python
from src.dp_advanced import (
    knapsack_ascending_scan, knapsack_space_optimized, matrix_chain_order,
    floyd_warshall, reconstruct_path, tsp_bitmask,
)

knapsack_space_optimized([2, 3], [3, 4], 6)   # 7 - both items, once each
knapsack_ascending_scan([2, 3], [3, 4], 6)    # 9 - the weight-2 item three times

matrix_chain_order([30, 35, 15, 5, 10, 20, 25])
# (15125, '((A1(A2A3))((A4A5)A6))')

INF = float("inf")
dist, pred = floyd_warshall([[0, 3, INF], [INF, 0, -2], [1, INF, 0]])
dist[0][2], reconstruct_path(pred, 0, 2)      # (1, [0, 1, 2])

tsp_bitmask([[0, 10, 15, 20], [10, 0, 35, 25],
             [15, 35, 0, 30], [20, 25, 30, 0]])[0]   # 80
```

### Running the demonstration

```bash
python examples/week6_demo.py
```

Runs all four algorithms on hand-checked inputs: the knapsack comparison
table and runtime summary against Week 5's two-dimensional table, the CLRS
matrix chain with its parenthesization, the CLRS all-pairs example with
negative edges (distance and predecessor matrices, a reconstructed path,
and Week 4's Dijkstra refusing the same graph), and the four-city tour.
Every claim printed is asserted. It runs in about a second.

### Running the benchmark

```bash
python benchmarks/week6_dp_advanced_benchmark.py
```

Standard against space-optimized knapsack, recursive against DP matrix
chains, Floyd-Warshall scaling at n = 50, 100, 200 and 500 and against
Dijkstra from every source at two densities, and bitmask against brute-force
TSP. The full run takes about three minutes and writes
`knapsack_space_comparison.png`, `mcm_performance.png`,
`floyd_warshall_scaling.png`, `tsp_bitmask_runtime.png` and
`comparison_table.csv`, plus `mcm_dp_table.png` and a negative-edge record,
to [`benchmarks/results/`](benchmarks/results/).

For a smoke run of a few seconds, written somewhere else so it does not
overwrite the committed results:

```bash
python benchmarks/week6_dp_advanced_benchmark.py --smoke --out /tmp/week6_smoke
```

Every figure quoted in the Week 6 report is recomputed from the CSVs by
`python tools/week6_facts.py`.

**Week 4's comparison table moved.** Week 6 needed the name
`comparison_table.csv`, so Week 4's graph table is now
[`benchmarks/results/graphs_comparison_table.csv`](benchmarks/results/graphs_comparison_table.csv).

---

## Week 5: dynamic programming

No new dependencies. Memory comes from `tracemalloc` and depth from
`sys.setrecursionlimit`, both standard library.

### The three problems, three ways each

| Module | Functions |
|---|---|
| [`src/dp/fibonacci.py`](src/dp/fibonacci.py) | `fib_naive`, `fib_memo` (hand-written dict), `fib_tab` (O(1) space), `fib_lru`, `fib_counts`, `naive_call_count` |
| [`src/dp/knapsack.py`](src/dp/knapsack.py) | `knapsack_recursive`, `knapsack_memo`, `knapsack_tab`, `knapsack_tab_rolling` (O(W) space), `trace_solution`, `knapsack_memo_cells` |
| [`src/dp/lcs.py`](src/dp/lcs.py) | `lcs_recursive`, `lcs_memo`, `lcs_tab`, `lcs_reconstruct` |

Instrumentation lives in [`src/utils/timer.py`](src/utils/timer.py): a
`Timer`, `time_call` under the Week 1 warmup-and-repeat discipline,
`peak_memory_kib`, and a `CallCounter` that tracks calls and recursion
depth without a module-level global.

```python
from src.dp.fibonacci import fib_counts, fib_memo, fib_tab
from src.dp.knapsack import knapsack_tab, trace_solution
from src.dp.lcs import lcs_reconstruct, lcs_tab

fib_tab(45)                          # 1134903170, in O(1) space
fib_counts(30, "naive")[1]           # 2692537 calls
fib_counts(30, "memo")[1]            # 59 calls

weights, values = [1, 3, 4, 5], [1, 4, 5, 7]
knapsack_tab(weights, values, 7)     # 9
trace_solution(weights, values, 7)   # (9, [1, 2]) - the items weighing 3 and 4

lcs_tab("AGGTAB", "GXTXAYB")         # 4
lcs_reconstruct("AGGTAB", "GXTXAYB") # 'GTAB'
```

### Running the demonstration

```bash
python examples/week5_demo.py
```

Five sections on inputs small enough to check by hand: three routes up one
recurrence, proof that the memo table is actually being hit, knapsack with
the items its optimum is made of, LCS with the subsequence itself, and a
demonstration of which stack each DP style spends. Every claim printed is
asserted. It runs in about 0.8 seconds.

### Running the benchmark

```bash
python benchmarks/week5_dp_benchmark.py
```

Fibonacci at n = 10 to 45, knapsack swept by item count and by capacity,
and LCS at 10 to 1,000 characters, plus a probe of where memoized LCS
exhausts CPython's default recursion limit. The full run takes about 60
seconds and writes `fibonacci_comparison.png`, `knapsack_performance.png`,
`lcs_performance.png` and `dp_vs_recursive_table.csv`, plus two supporting
CSVs, to [`benchmarks/results/`](benchmarks/results/).

Naive Fibonacci is measured to n = 35 and projected at 40 and 45 from the
measured per-call cost times the exact call count; those rows are marked
`projected` in the CSV and drawn with hollow markers in the figure. The
recursive knapsack is capped at 20 items and the recursive LCS at 14
characters.

For a smoke run, send it somewhere else so it does not overwrite the
committed results:

```bash
python benchmarks/week5_dp_benchmark.py --quick --out /tmp/week5_quick
```

Every figure quoted in the Week 5 report is recomputed from the CSVs by:

```bash
python tools/week5_facts.py
```

---

## Week 4: graph algorithms

Week 4 adds one `networkx` dependency, already pinned in
`requirements.txt`. Everything else is the standard library and numpy.

### The four modules

| Module | Contents |
|---|---|
| [`src/graphs/graph.py`](src/graphs/graph.py) | `Graph`, covering directed/undirected and weighted/unweighted in one class. Adjacency list is the primary store; `to_adjacency_matrix()` returns the second representation, backed by numpy. |
| [`src/graphs/bfs.py`](src/graphs/bfs.py) | `bfs`, `bfs_component`, `bfs_levels`, `bfs_tree`. An explicit `collections.deque`. |
| [`src/graphs/dfs.py`](src/graphs/dfs.py) | `dfs`, `dfs_iterative`, `dfs_recursive`, `dfs_component`. Both forms return identical orders. |
| [`src/graphs/dijkstra.py`](src/graphs/dijkstra.py) | `dijkstra`, `shortest_path`, `reconstruct_path`, and `dijkstra_linear_scan` as the O(V^2) baseline. Built on the Week 3 `PriorityQueue`, not `heapq`. |

Graphs for benchmarks and demos come from
[`src/utils/graph_generator.py`](src/utils/graph_generator.py), seeded at 42.

```python
from src.graphs.bfs import bfs, bfs_levels
from src.graphs.dfs import dfs_iterative, dfs_recursive
from src.graphs.dijkstra import dijkstra, shortest_path
from src.graphs.graph import Graph

graph = Graph()                      # undirected, unweighted
for u, v in [(1, 2), (1, 3), (2, 4), (3, 4)]:
    graph.add_edge(u, v)             # add_edge creates missing nodes
graph.get_neighbors(1)               # [2, 3]
bfs(graph, 1)                        # [1, 2, 3, 4] - every component
bfs_levels(graph, 1)                 # {1: 0, 2: 1, 3: 1, 4: 2}
dfs_iterative(graph, 1) == dfs_recursive(graph, 1)      # True

dense = graph.to_adjacency_matrix()  # numpy uint8, rows in insertion order
dense.matrix.nbytes                  # 16

roads = Graph(weighted=True)
for u, v, w in [("A", "B", 4), ("A", "C", 2), ("C", "B", 1)]:
    roads.add_edge(u, v, w)
distances, predecessors = dijkstra(roads, "A")          # {'A': 0.0, 'B': 3.0, 'C': 2.0}
shortest_path(roads, "A", "B")                          # (['A', 'C', 'B'], 3.0)
```

### Running the demonstration

```bash
python examples/week4_demo.py
```

Five sections on graphs small enough to read: the four kinds of graph, both
representations agreeing on the same graph, BFS and DFS differing by nothing
but their container, Dijkstra on a hand-checkable graph including the
unreachable and negative-weight cases, and all three algorithms on one
graph. Every claim it prints is asserted. It runs in about 0.6 seconds.

### Running the benchmark

```bash
python benchmarks/week4_graph_benchmark.py
```

Four studies: adjacency list against matrix for memory and edge-lookup cost
at V = 100, 1,000 and 10,000; BFS against both DFS forms on sparse and dense
graphs; Dijkstra on the Week 3 heap against an O(V^2) linear scan; and the
drawn traversal figures. The full run takes about 9 seconds on an M2 Max and
writes `bfs_vs_dfs_sparse.png`, `bfs_vs_dfs_dense.png`,
`dijkstra_performance.png` and `graphs_comparison_table.csv`, plus the supporting
CSVs and figures, to [`benchmarks/results/`](benchmarks/results/).

Both runtime limits are handled by reducing and recording rather than
dropping a point: a matrix past a 512 MB cap is skipped with the reason
written into the CSV, and the linear-scan Dijkstra is capped at V = 2,000
while the heap runs to 8,000.

For a smoke run, send it somewhere else so it does not overwrite the
committed results:

```bash
python benchmarks/week4_graph_benchmark.py --quick --out /tmp/week4_quick
```

Every figure quoted in the Week 4 report is recomputed from the CSVs by:

```bash
python tools/week4_facts.py
```

---

## Week 3: data structures

No new dependencies. The three structures use only the standard library;
the benchmark uses numpy, matplotlib and pandas from `requirements.txt`.

### The three modules

| Module | Classes | Operations |
|---|---|---|
| [`src/structures/heap.py`](src/structures/heap.py) | `MinHeap`, `MaxHeap`, `PriorityQueue` | `insert`, `extract_min` / `extract_max`, `heapify` (bottom-up, O(n)), `peek`, `is_empty`; `push` and `pop` on the queue |
| [`src/structures/avl_tree.py`](src/structures/avl_tree.py) | `AVLTree` | `insert`, `delete` (rebalances every ancestor), `search`, `in_order`, `height`, `validate` |
| [`src/structures/hash_table.py`](src/structures/hash_table.py) | `HashTable` | `insert`, `get`, `delete`, `load_factor`, automatic rehash; `strategy="chaining"` (default) or `"linear_probing"` |

All three are importable from the package:

```python
from src.structures import AVLTree, HashTable, MinHeap, PriorityQueue

heap = MinHeap([5, 3, 8, 1])        # built with heapify, O(n)
heap.insert(2)
heap.extract_min()                  # 1

queue = PriorityQueue()             # stable for equal priorities
queue.push("write report", 2)
queue.push("fix failing test", 1)
queue.pop()                         # 'fix failing test'

tree = AVLTree()
for key in range(1, 16):
    tree.insert(key, f"value-{key}")
tree.height()                       # 4: sorted input stays balanced
tree.delete(8)
tree.search(11)                     # 'value-11'

table = HashTable(strategy="linear_probing")
table.insert("heap", 4)
table.get("heap")                   # 4
table.delete("heap")                # leaves a tombstone, so probe runs stay intact
table.load_factor                   # 0.0
```

### Running the demonstration

```bash
python examples/week3_demo.py
```

Five short sections on inputs small enough to read: heaps and why
`heapify` is O(n), a priority queue that stays stable and never compares
its payloads, an AVL tree staying perfectly balanced on sorted input, both
hash-table strategies with a look inside a linear-probing run and why
deletion there needs tombstones, and all three structures agreeing on the
same keys. Every claim it prints is also asserted. It runs in well under a
second.

### Running the benchmark

```bash
python benchmarks/week3_structures_benchmark.py
```

Times insert, search and delete at n = 10³, 10⁴, 10⁵ and 10⁶ for the heap
(against `heapq`), the AVL tree (against `dict`, with a `list` baseline)
and both hash-table strategies, with 5, 5, 3 and 1 measured runs per size
after discarded warm-ups. It then runs four supporting studies: probes and
lookup time against load factor, an engineered all-colliding key set,
the per-insert cost of rehashing, and AVL height against its bounds. The
full run takes about two minutes on an M2 Max, and writes the three
required charts (`heap_performance.png`, `tree_performance.png`,
`hash_performance.png`), `structures_comparison_table.csv` (asymptotic against
empirical, with run counts) and the supporting CSVs and charts to
[`benchmarks/results/`](benchmarks/results/).

For a smoke run of about ten seconds, use `--quick`, and send it somewhere
else so it does not overwrite the committed full results:

```bash
python benchmarks/week3_structures_benchmark.py --quick --out /tmp/week3_quick
```

Every figure quoted in the Week 3 report can be recomputed from the result
CSVs:

```bash
python tools/week3_facts.py
```

---

## Running the Week 2 demonstration

```bash
python examples/week2_demo.py
```

Walks through merge sort and quicksort on inputs small enough to read: the
edge cases, the non-destructive contract, non-integer element types,
three-way partitioning on duplicate-heavy data, stability, and a
cross-check that all five algorithms agree. Every claim it prints is also
asserted, so it exits non-zero if any of them stops holding.

## Running the Week 1 benchmarks

```bash
python benchmarks/sorting_benchmarks.py
```

Sweeps all three algorithms across sizes 100 / 500 / 1,000 / 5,000 /
10,000 and five data types (random, sorted, reverse, nearly sorted,
duplicates), five measured runs each after two discarded warm-up runs.
It writes the charts to `docs/figures/` and the full results table to
`benchmarks/results/`.

**This takes a while.** Bubble and selection sort at n = 10,000 are
quadratic in pure Python; the full sweep runs for tens of minutes. That
cost is itself one of the report's findings. Use `--quick` for a fast
smoke run over the smaller sizes:

```bash
python benchmarks/sorting_benchmarks.py --quick
```

---

## Where the analysis lives

**[`analysis/week3_report.md`](analysis/week3_report.md)** - the Week 3
report: heaps against `heapq`, the AVL tree against `dict`, chaining
against linear probing, and the amortised cost of rehashing.

**[`analysis/week2_report.md`](analysis/week2_report.md)** - the Week 2
report on merge sort and quicksort, with the Master Theorem solutions in
[`analysis/week2_recurrences.md`](analysis/week2_recurrences.md).

**[`docs/performance_analysis.md`](docs/performance_analysis.md)** - the
Week 1 report: methodology, the measured results with their standard
deviations, the empirical complexity fits, and the conclusions drawn from
them. Charts are in [`docs/figures/`](docs/figures/) and the raw
measurements in [`benchmarks/results/`](benchmarks/results/).

Every number in the Week 1 report - every table cell and every figure
quoted in the prose - is computed from the result CSVs by
[`tools/build_report.py`](tools/build_report.py), so the write-up cannot
drift out of step with the data after a re-run:

```bash
python benchmarks/sorting_benchmarks.py     # measure
python tools/build_report.py                # write the report from the measurements
```

**[`SUBMISSION.md`](SUBMISSION.md)** - the Week 1 cover document: what was
built, where each piece lives, the actual environment and test output, and
the headline benchmark findings.

---

## Use of AI on this project

I used Anthropic's Claude (Claude Code) as an assistant on this project,
working from a detailed written specification of the requirements that I
prepared from the assignment instructions and the course reading. The
model drafted the source files, the test suite and the first draft of the
written documents, the Week 4 to Week 13 algorithms included; I specified the
requirements, directed the work,
reviewed the output, ran the benchmarks, and am responsible for what is
submitted here. No text was copied from an AI site and presented as a
quotation.

A full, file-by-file description is in
**[`docs/AI_USE.md`](docs/AI_USE.md)**, and the same disclosure appears at
the end of `SUBMISSION.md`, as the course policy requires.
