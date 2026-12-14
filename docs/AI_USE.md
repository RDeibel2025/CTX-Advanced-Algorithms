# Use of AI on this project

**Robert Deibel** · CSC 5300 Advanced Algorithms · Concordia University Texas

Covers every assignment in this repository, in order: Week 1 through
Week 14 (Week 14 is the Final Project capstone launch).

Concordia University Texas's policy requires that any use of AI be
acknowledged, that text copied directly from an AI tool be treated and
cited as a direct quote, and that other uses be clearly described. This
document is that description. It is written to be specific enough that a
reader can tell exactly which parts of the project the tool produced.

---

# Week 1 - Algorithm Laboratory Setup

## Tool used

**Anthropic Claude, via the Claude Code command-line agent**, run locally
on my machine during the development of this assignment. No other AI tool
was used.

## How it was used

I wrote a detailed specification of the assignment's requirements -
derived from the Blackboard assignment instructions, the Detailed Grading
Criteria, and Chapter 1 §§1.6-1.10 of Amakobe, *Advanced Computational
Algorithms* (2nd ed., 2026) - and directed the tool to implement the
project against it. I reviewed the output, ran the tests and benchmarks
myself, and made the decisions about scope, structure and what the report
should claim.

The model did the drafting. I did the specifying, the directing, the
reviewing, and the deciding. I am responsible for everything submitted
here.

## What was AI-generated

Essentially all of the code and the first draft of the prose was written
by the model against my specification:

| File or directory | Status |
|---|---|
| `src/sorting/basic_sorts.py` | AI-drafted, reviewed by me |
| `src/utils/benchmark.py` | AI-drafted, reviewed by me |
| `src/utils/visualization.py` | AI-drafted, reviewed by me |
| `src/utils/testing_helpers.py` | AI-drafted, reviewed by me |
| `tests/` (all files) | AI-drafted, reviewed by me |
| `benchmarks/sorting_benchmarks.py` | AI-drafted, reviewed by me |
| `tools/build_report.py` | AI-drafted, reviewed by me |
| `check_environment.py`, `setup.py`, `.github/workflows/tests.yml` | AI-drafted, reviewed by me |
| All `__init__.py` files and placeholder modules | AI-drafted, reviewed by me |
| `README.md`, `docs/performance_analysis.md`, `SUBMISSION.md`, this file | AI-drafted, edited by me |
| Git commit messages | AI-drafted |

## What was *not* AI-generated

**The measurements.** Every timing, standard deviation, complexity fit,
comparison count and chart in `benchmarks/results/` and `docs/figures/`
was produced by actually running `benchmarks/sorting_benchmarks.py` on my
machine - an Apple M2 Max under macOS 14.5 and Python 3.12.4. The full
study took 187 seconds. No result was estimated, adjusted, or invented,
and the report is written from the output of that run.

To make that verifiable rather than merely asserted, every number in
`docs/performance_analysis.md` is computed from the result CSVs by
`tools/build_report.py` at render time. None of the figures in the report
were typed in by hand, by me or by the model, so none of them can have
been fabricated - re-running the two commands regenerates the document
from the data.

**The judgement calls.** Which findings the report is entitled to claim,
and how strongly, is mine. One example is worth naming: the report's §3.4
concludes that insertion sort does **not** become linear on this
project's `nearly_sorted` data - it wins a large constant factor and stays
quadratic. That is contrary to the usual textbook shorthand, and it is
what the measured exponent and doubling ratio actually show for this
particular definition of "nearly sorted". Reporting the measurement rather
than the expectation was a deliberate decision.

## Direct quotation

**None.** No text produced by the AI tool is presented in this submission
as a quotation from a source, and no text from any source is reproduced
verbatim without attribution. The prose in the README and the reports was
drafted by the model as original writing for this assignment and edited by
me, which the table above discloses; it is not quoted material.

## Sources other than AI

* Blackboard: the CSC 5300 Week 1 assignment instructions, submission
  checklist and Detailed Grading Criteria.
* Amakobe, *Advanced Computational Algorithms*, 2nd ed. (2026), Chapter 1
  §§1.6-1.10 - the source of the required project structure, the
  `AlgorithmBenchmark` interface, and the package list.
* Standard library and package documentation for Python 3.12, pytest,
  matplotlib, scipy and pandas.

## Why I am comfortable submitting this

The learning objectives of this assignment are the empirical method - set
up a laboratory, measure real algorithms, and draw conclusions that the
data supports. I directed that process, ran it, checked it, and made the
calls about what the results mean. The specific finding in §3.4 came out
of examining what the numbers said and asking why they disagreed with the
expectation, which is the part of the work that was worth doing.

---

# Week 2 - Divide and Conquer Implementation Project

## Tool used

The same: **Anthropic Claude, via the Claude Code command-line agent**, run
locally. No other AI tool was used.

## How it was used

The same working method as Week 1, and the same division of labour. I
wrote a specification of the requirements from the Blackboard instructions,
Dr. Amakobe's Week 2 announcement, the Week 2 Plan and the assigned reading
(CLRS Ch. 2.3-2.4 and Ch. 4, Amakobe Ch. 2), and directed the tool to
implement against it. The model drafted the code, the tests and the first
draft of the written documents; I set the requirements, made the design
decisions, ran the benchmarks and decided what the results support.

## What was AI-generated

| File | Status |
|---|---|
| `src/sorting/merge_sort.py` | AI-drafted, reviewed by me |
| `src/sorting/quick_sort.py` | AI-drafted, reviewed by me |
| `tests/test_merge_sort.py`, `tests/test_quick_sort.py`, `tests/test_sorting_comparison.py` | AI-drafted, reviewed by me |
| `benchmarks/week2_performance.py` | AI-drafted, reviewed by me |
| `tools/week2_facts.py` | AI-drafted, reviewed by me |
| The two new data generators in `src/utils/benchmark.py` | AI-drafted, reviewed by me |
| `analysis/week2_report.md`, `analysis/week2_recurrences.md` | AI-drafted, edited by me |
| Git commit messages | AI-drafted |

## What was *not* AI-generated

**The measurements.** Every timing, doubling ratio, growth rate and chart
in `benchmarks/results/` came from actually running
`benchmarks/week2_performance.py` on my machine. Nothing was estimated or
adjusted. As in Week 1, the figures quoted in the report are computed from
the result CSVs by `tools/week2_facts.py` rather than transcribed, so they
can be re-checked against a fresh run in one command.

**The engineering judgment.** Three decisions in this week's work were
mine, and each changed the outcome:

*Hoare's partition scheme rather than Lomuto's.* The textbook default is
Lomuto, and it would have been the obvious thing to write. It is also
quadratic on duplicate-heavy input, and two of this assignment's six
required data types have only 10 and 3 distinct values. I had the Lomuto
version implemented as well and benchmarked both, which is how the report
is able to show the difference - a measured 245× gap at n=16,000 - instead
of merely claiming one.

*Recursing into the smaller partition and looping on the larger.* Python's
recursion limit is 1000 and this project sorts 50,000 elements, so a
textbook two-sided recursion would have raised `RecursionError` on sorted
input. Raising the limit would have hidden the problem rather than fixed
it.

*Measuring the capped cells instead of only projecting them.* The
assignment's guidance was to cap the O(n²) algorithms and extrapolate. My
own projection put the omitted cells at roughly an hour of compute, not the
much larger figure I had assumed, so I ran them and checked the projection
against reality. Reporting the extrapolation *and* its verification is
worth more than either alone.

## Direct quotation

**None.** No text produced by the AI tool is presented as a quotation from
a source, and no text from any source is reproduced verbatim without
attribution.

## Sources other than AI

* The Blackboard Week 2 assignment instructions, the Week 2 Plan, and
  Dr. Amakobe's Week 2 announcement of 31 August 2026.
* Cormen, Leiserson, Rivest and Stein, *Introduction to Algorithms*, 4th
  ed. - Ch. 2.3-2.4 (merge sort), Ch. 4 (the Master Theorem), Ch. 7
  (quicksort, and the Hoare partition problem).
* Amakobe, *Advanced Computational Algorithms*, 2nd ed., Ch. 2.
* Python, pytest, matplotlib and pandas documentation.

---

# Week 3 - Data Structures

## Tool used

The same: **Anthropic Claude, via the Claude Code command-line agent**, run
locally. No other AI tool was used.

## How it was used

The same working method and division of labour as Weeks 1 and 2. I wrote a
specification from the Blackboard Week 3 instructions and their Submission
Checklist, and directed the tool to implement against it. The specification
fixed the design points that decide correctness - bottom-up `heapify`, a
counter as the priority queue's tie-breaker, rebalancing every ancestor on
AVL deletion, tombstones for linear-probing deletion, separate resize
thresholds for the two hash strategies - and the argument the report is
built around. The model drafted the code, the tests and the first draft of
the report; I reviewed them and decided what the results support.

## What was AI-generated

| File | Status |
|---|---|
| `src/structures/heap.py`, `avl_tree.py`, `hash_table.py` | AI-drafted, reviewed by me |
| `tests/test_heap.py`, `test_avl_tree.py`, `test_hash_table.py`, `test_data_structure_comparison.py`, and the `conftest.py` additions | AI-drafted, reviewed by me |
| `time_operation` in `src/utils/benchmark.py`, and its tests | AI-drafted, reviewed by me |
| `benchmarks/week3_structures_benchmark.py` | AI-drafted, reviewed by me |
| `examples/week3_demo.py`, `tools/week3_facts.py`, `tools/build_week3_pdf.py` | AI-drafted, reviewed by me |
| `analysis/week3_report.md`, the README's Week 3 section | AI-drafted, edited by me |
| Git commit messages | AI-drafted |

## What was *not* AI-generated

**The measurements.** Every timing, probe count and chart this week in
`benchmarks/results/` came from running
`benchmarks/week3_structures_benchmark.py` on my machine; the full study
took 121 seconds. Nothing was estimated or adjusted. The report's figures
are printed from the result CSVs by `tools/week3_facts.py`, so they can be
re-checked against a fresh run in one command.

**What the report claims.** Two findings ran against the argument the
report was planned around, and both are reported as measured rather than
bent to fit. The AVL tree's search gap against `dict` turned out to be
almost exactly log₂ n - an asymptotic difference, not the constant factor
I expected. And seven O(1) hash-table series classify as O(log n) because
of a step at 10⁶; the report keeps the classifier's verdict and shows,
with operation counts, that the step is memory rather than work.

**A bug the tests caught.** The first `AVLTree` constructor treated any
2-tuple in its input as a (key, value) pair, so tuple keys were silently
misread. The test suite caught it, and the fix decides by the input's type:
a mapping supplies pairs, anything else supplies keys.

## Direct quotation

**None.** No text produced by the AI tool is presented as a quotation from
a source, and no text from any source is reproduced verbatim without
attribution.

## Sources other than AI

* The Blackboard Week 3 assignment instructions and Submission Checklist.
* Cormen, Leiserson, Rivest and Stein, *Introduction to Algorithms*, 4th
  ed. - Ch. 6 (heaps), Ch. 11 (hash tables), Ch. 12-13 (search trees; AVL
  trees are Problem 13-3), §16.4 (dynamic tables).
* Amakobe, *Advanced Computational Algorithms*, 2nd ed., Ch. 3.
* Knuth, *The Art of Computer Programming*, Vol. 3, §6.4, for the expected
  probe counts under linear probing.
* Python, pytest, matplotlib and pandas documentation.

---

# Week 4 - Graph Algorithms

## Tool used

The same: **Anthropic Claude, via the Claude Code command-line agent**, run
locally. No other AI tool was used.

## How it was used

The same method and division of labour as Weeks 1 through 3. I wrote a
specification from the Blackboard Week 4 instructions and their Submission
Checklist and directed the tool to implement against it. The specification
fixed the decisions that decide correctness: one Graph class covering all
four directed/weighted combinations, a numpy-backed adjacency matrix rather
than nested lists, DFS in both iterative and recursive form, Dijkstra built
on the Week 3 priority queue rather than heapq, and the argument the report
is built around. The model drafted the code, the tests and the first draft
of the report; I reviewed them and decided what the results support.

## What was AI-generated

| File | Status |
|---|---|
| `src/graphs/graph.py`, `bfs.py`, `dfs.py`, `dijkstra.py` | AI-drafted, reviewed by me |
| `src/utils/graph_generator.py`, and the traversal figures added to `src/utils/visualization.py` | AI-drafted, reviewed by me |
| `tests/test_graph_representation.py`, `test_bfs.py`, `test_dfs.py`, `test_dijkstra.py`, `test_graph_benchmark.py` | AI-drafted, reviewed by me |
| `benchmarks/week4_graph_benchmark.py` | AI-drafted, reviewed by me |
| `examples/week4_demo.py`, `tools/week4_facts.py`, `tools/build_week4_pdf.py` | AI-drafted, reviewed by me |
| `analysis/week4_report.md`, the README's Week 4 section | AI-drafted, edited by me |
| Git commit messages | AI-drafted |

## What was *not* AI-generated

**The measurements.** Every timing, memory figure and chart this week came
from running `benchmarks/week4_graph_benchmark.py` on my machine; the full
study takes 9.0 seconds. Nothing was estimated or adjusted, and the
report's figures are printed from the result CSVs by
`tools/week4_facts.py`, so they can be re-checked against a fresh run in
one command.

**The engineering judgment.** Three decisions this week were mine and each
changed the result. Backing the adjacency matrix with numpy rather than
nested Python lists is what made V = 10,000 measurable at all: 10^8 cells
as `uint8` is 100 MB, and as nested lists it is gigabytes. Capping the
O(V^2) linear-scan Dijkstra at V = 2,000 while letting the heap version run
to 8,000, and saying plainly in the report that the two series cover
different ranges, follows the rule set in Week 1: reduce and document,
never silently drop a required data point. And reporting the two
classification disagreements as measured, rather than quietly relabelling
them, is the same call I made in Week 3.

**What the report claims.** The report's thesis is that the container
decides which traversal you have, and it names the two places that breaks
rather than hiding them. The second one is a real limit: the Week 3
priority queue has no decrease-key, so Dijkstra uses lazy deletion and the
heap holds O(E) entries rather than O(V). That is stated in the docstring
and in the report because it changes the analysis.

## Direct quotation

**None.** No text produced by the AI tool is presented as a quotation from
a source, and no text from any source is reproduced verbatim without
attribution.

## Sources other than AI

* The Blackboard Week 4 assignment instructions and Submission Checklist.
* Cormen, Leiserson, Rivest and Stein, *Introduction to Algorithms*, 4th
  ed. - Ch. 22, Elementary Graph Algorithms, pp. 589-619, and Ch. 24.3,
  pp. 658-666.
* Dijkstra, E. W. (1959). "A Note on Two Problems in Connexion with
  Graphs." *Numerische Mathematik* 1(1), 269-271.
* Amakobe, *Advanced Computational Algorithms*, 2nd ed.
* networkx, numpy, matplotlib, pytest and Python documentation.

---

# Week 5 - Dynamic Programming

## Tool used

The same: **Anthropic Claude, via the Claude Code command-line agent**, run
locally. No other AI tool was used.

## How it was used

The same method and division of labour as Weeks 1 through 4. I wrote a
specification from the Blackboard Week 5 instructions and their Submission
Checklist and directed the tool to implement against it. The specification
fixed the decisions that decide correctness: three problems each solved
three ways, a hand-written dict memo rather than an lru_cache decorator,
call counting through a counter object rather than a module global,
trace_solution and lcs_reconstruct written even where the instructions call
reconstruction optional, and the argument the report is built around. The
model drafted the code, the tests and the first draft of the report; I
reviewed them and decided what the results support.

## What was AI-generated

| File | Status |
|---|---|
| `src/dp/fibonacci.py`, `knapsack.py`, `lcs.py` | AI-drafted, reviewed by me |
| `src/utils/timer.py`, and the three Week 5 figures appended to `src/utils/visualization.py` | AI-drafted, reviewed by me |
| `tests/test_fibonacci.py`, `test_knapsack.py`, `test_lcs.py`, `test_dp_benchmark.py` | AI-drafted, reviewed by me |
| `benchmarks/week5_dp_benchmark.py` | AI-drafted, reviewed by me |
| `examples/week5_demo.py`, `tools/week5_facts.py`, `tools/build_week5_pdf.py` | AI-drafted, reviewed by me |
| `analysis/week5_report.md`, the README's Week 5 section | AI-drafted, edited by me |
| Git commit messages | AI-drafted |

## What was *not* AI-generated

**The measurements.** Every timing, call count, memory figure and chart
this week came from running `benchmarks/week5_dp_benchmark.py` on my
machine; the full study takes 60 seconds. Nothing was estimated except the
two Fibonacci points explicitly labelled as projections, and those are
labelled as such in the CSV, drawn differently in the figure, and explained
in the report. The report's figures are printed from the result CSVs by
`tools/week5_facts.py`, so they can be re-checked against a fresh run in
one command.

**The engineering judgment.** Three decisions this week were mine and each
changed what the study could show. Measuring naive Fibonacci to n = 35 and
projecting 40 and 45 from the measured per-call cost times the exact
closed-form call count, rather than either running it for most of an hour
or quietly dropping the two largest points, follows the rule set in Week 1:
reduce and document. Leaving `speedup_vs_recursive` blank wherever the
baseline was projected keeps a ratio of a measurement to an estimate out of
a column that otherwise reports measurements. And probing where memoized
LCS fails at CPython's default recursion limit, before raising that limit
for the main run, turned the report's central claim about which stack each
approach spends into a measured threshold of 600 characters rather than an
assertion.

**What the report claims.** The report argues that memoization and
tabulation differ only in who decides the order of the subproblems, and it
names the place that argument breaks rather than hiding it. Knapsack is the
honest counterexample: top-down was faster while the subproblem space was
sparse, at 5.0% table occupancy and 10 items, and lost once it densified.
Both outcomes are reported as measured.

## Direct quotation

**None.** No text produced by the AI tool is presented as a quotation from
a source, and no text from any source is reproduced verbatim without
attribution.

## Sources other than AI

* The Blackboard Week 5 assignment instructions and Submission Checklist.
* Cormen, Leiserson, Rivest and Stein, *Introduction to Algorithms*, 4th
  ed., Ch. 14: §14.1 Rod Cutting, pp. 360-369; §14.3 Elements of Dynamic
  Programming, pp. 378-386; §14.4 Longest Common Subsequence, pp. 386-392.
* Bellman, R. (1966). "Dynamic Programming." *Science*, 153(3731), 34-37.
* Needleman, S. B., and Wunsch, C. D. (1970). *Journal of Molecular
  Biology*, 48(3), 443-453.
* Amakobe, M. (2025). *Advanced Computational Algorithms*, 2nd ed., Ch. 6.
* Python, pytest, matplotlib and pandas documentation.

---

# Week 6 - Dynamic Programming II

## Tool used

The same: **Anthropic Claude, via the Claude Code command-line agent**, run
locally. No other AI tool was used.

## How it was used

The same method and division of labour as Weeks 1 through 5. I wrote a
specification from the Blackboard Week 6 instructions, the Week 6 Plan and
the readings, including every hand-checked anchor value the tests assert
against, and directed the tool to implement against it. The specification
fixed the decisions that decide correctness: Week 6 code in its own
package, Week 5's knapsack reused as the baseline rather than rewritten, a
deliberately wrong upward-scan knapsack to demonstrate why the scan runs
downward, a hand-written memo for matrix chains, Week 4's Dijkstra reused
unchanged for the comparison, and the two-pairs organization of the report.
The model drafted the code, the tests and the first draft of the report; I
reviewed them and decided what the results support.

## What was AI-generated

| File | Status |
|---|---|
| `src/dp_advanced/` (all four modules and the package init) | AI-drafted, reviewed by me |
| `src/utils/matrix_utils.py`, `src/utils/bitmask_utils.py`, and the Week 6 figures appended to `src/utils/visualization.py` | AI-drafted, reviewed by me |
| `tests/test_space_optimized_knapsack.py`, `test_matrix_chain_multiplication.py`, `test_floyd_warshall.py`, `test_bitmask_tsp.py`, `test_benchmark_comparison.py` | AI-drafted, reviewed by me |
| `benchmarks/week6_dp_advanced_benchmark.py` | AI-drafted, reviewed by me |
| `examples/week6_demo.py`, `tools/week6_facts.py`, `tools/build_week6_pdf.py` | AI-drafted, reviewed by me |
| `analysis/week6_report.md`, the README's Week 6 section | AI-drafted, edited by me |
| Git commit messages | AI-drafted |

## What was *not* AI-generated

**The measurements.** Every timing, memory figure and chart this week came
from running `benchmarks/week6_dp_advanced_benchmark.py` on my machine; the
full study takes about three minutes. Every required size was measured,
none projected. The report's figures are printed from the result CSVs by
`tools/week6_facts.py`, so they can be re-checked against a fresh run in one
command.

**The anchor values.** The expected answers the tests assert - the six
matrix-chain costs, the CLRS all-pairs distance matrix, the four-city tour
cost and the 7-against-9 knapsack proof case - were worked out and checked
before any code was written, so the tests check the code against known
answers rather than against its own output.

**What the report claims.** The report organizes the four algorithms as two
pairs and states where the measurements depart from the textbook bounds,
including one place the measurement corrected my own benchmark: plain
matrix-chain recursion grew by a factor of three per added matrix, which
matches its exact 3^(n-1) call count, so the benchmark's theory label was
changed from the Catalan count of parenthesizations to O(3^n) before the
final run.

## Direct quotation

**None.** No text produced by the AI tool is presented as a quotation from
a source, and no text from any source is reproduced verbatim without
attribution.

## Sources other than AI

* The Blackboard Week 6 assignment instructions, Week 6 Plan and Readings.
* Cormen, Leiserson, Rivest and Stein, *Introduction to Algorithms*, 4th
  ed., §14.2 Matrix-Chain Multiplication and §23.2 The Floyd-Warshall
  algorithm.
* Amakobe, M. (2025). *Advanced Computational Algorithms*, Ch. 6, §6.5,
  §6.7 and §6.8.
* Held, M., and Karp, R. M. (1962). *Journal of the Society for Industrial
  and Applied Mathematics*, 10(1), 196-210.
* Hirschberg, D. S. (1975). *Communications of the ACM*, 18(6), 341-343.
* Python, pytest, numpy and matplotlib documentation.

---

# Week 7 - Randomized Algorithms

## Tool used

The same: **Anthropic Claude, via the Claude Code command-line agent**, run
locally. No other AI tool was used.

## How it was used

The same method and division of labour as Weeks 1 through 6. I wrote a
specification from the Blackboard Week 7 instructions, the Week 7 Plan and
the readings, including the anchor values the tests assert against, and
directed the tool to implement against it. The specification fixed the
decisions that decide correctness: Week 7 code in its own package; a
fixed-pivot QuickSort built this week as the baseline, because Week 2's
QuickSort was already randomized, with Week 2's code timed as a reference;
every random choice drawn from a seeded generator, with sub-seeds derived
from one master seed; blake2b instead of Python's salted `hash()` so the
Bloom filter and MinHash give the same bits in every process; and the
report's organization around how much extra work buys how much extra
confidence. The model drafted the code, the tests and the first draft of
the report; I reviewed them and decided what the results support.

## What was AI-generated

| File | Status |
|---|---|
| `src/randomized/` (all five modules and the package init) | AI-drafted, reviewed by me |
| `src/utils/random_utils.py`, `src/utils/probability_analysis.py`, and the Week 7 figures appended to `src/utils/visualization.py` | AI-drafted, reviewed by me |
| `tests/test_randomized_quicksort.py`, `test_randomized_selection.py`, `test_montecarlo_primality.py`, `test_bloom_filter.py`, `test_minhash_similarity.py`, `test_randomized_benchmark.py` | AI-drafted, reviewed by me |
| `benchmarks/week7_randomized_benchmark.py` | AI-drafted, reviewed by me |
| `examples/week7_demo.py`, `tools/week7_facts.py`, `tools/build_week7_pdf.py` | AI-drafted, reviewed by me |
| `analysis/week7_report.md`, the README's Week 7 section | AI-drafted, edited by me |
| Git commit messages | AI-drafted |

## What was *not* AI-generated

**The measurements.** Every timing, error rate and chart this week came
from running `benchmarks/week7_randomized_benchmark.py` on my machine with
master seed 42; the full study takes a little over two minutes. Four values
are projections rather than measurements, and the CSV and the report mark
them as such: the fixed-pivot QuickSort on sorted input at n = 20,000,
50,000 and 100,000, and trial division at 2^61 - 1. The report's figures
are printed from the result CSV by `tools/week7_facts.py`, so they can be
re-checked against a fresh run in one command.

**The anchor values.** The expected answers the tests assert - the exact
expected comparison counts for small n, the Fermat and strong-liar counts
for the Carmichael numbers, the composite 3,215,031,751 = 151 x 751 x
28,351 that passes the fixed bases 2, 3, 5 and 7, and the Bloom filter
parameters for 1,000 items at 1% - were worked out before any code was
written, so the tests check the code against known answers rather than
against its own output.

**What the report claims.** One measurement was checked rather than
accepted. On 3,215,031,751 the first 10,000-trial run at k = 5 came out
slightly above the 4^-5 bound. A 200,000-trial rerun gave 0.000915,
consistent with the exact value of 9.38e-4, so the first result was
sampling noise. Both runs are kept in the CSV, and the report states this.

## Direct quotation

**None.** No text produced by the AI tool is presented as a quotation from
a source, and no text from any source is reproduced verbatim without
attribution.

## Sources other than AI

* The Blackboard Week 7 assignment instructions, Week 7 Plan and Readings.
* Cormen, Leiserson, Rivest and Stein, *Introduction to Algorithms*, 4th
  ed., §7.3-7.4 (randomized quicksort and its analysis) and §9.2-9.3
  (selection in expected and worst-case linear time).
* Amakobe, M. (2025). *Advanced Computational Algorithms*, Ch. 7.
* Rabin, M. O. (1980). *Journal of Number Theory*, 12(1), 128-138.
* Bloom, B. H. (1970). *Communications of the ACM*, 13(7), 422-426.
* Broder, A. Z. (1997). *Proceedings of Compression and Complexity of
  Sequences 1997*, 21-29.
* Kirsch, A., and Mitzenmacher, M. (2006). *ESA 2006*, LNCS 4168, 456-467.
* Python, pytest, numpy and matplotlib documentation.

---

# Week 8 - Computational Complexity

## Tool used

The same: **Anthropic Claude, via the Claude Code command-line agent**, run
locally. No other AI tool was used.

## How it was used

The same method and division of labour as Weeks 1 through 7. I wrote a
specification from the Blackboard Week 8 instructions, the Week 8 Plan and
the readings, including the anchor values the tests assert against, and
directed the tool to implement against it. The specification fixed the
decisions that decide correctness: Week 8 code in its own package; Week 6's
Held-Karp reused as the exact TSP baseline rather than rewritten; the
worst-case subset-sum family (even values, odd target) so the growth curve
measures a search that cannot stop early; a polynomial-time verifier timed
next to every search; Week 8's outputs in `benchmarks/results/week8/`
because the root-level `comparison_table.csv` belongs to Week 6; and the
report's organization around the gap between checking a solution and
finding one. The model drafted the code, the tests and the first draft of
the report; I reviewed them and decided what the results support.

## What was AI-generated

| File | Status |
|---|---|
| `src/complexity/` (all five modules and the package init) | AI-drafted, reviewed by me |
| `src/utils/graph_utils.py` and the Week 8 figures appended to `src/utils/visualization.py` | AI-drafted, reviewed by me |
| `tests/test_reduction_demo.py`, `test_subset_sum_backtracking.py`, `test_satisfiability_solver.py`, `test_vertex_cover_approx.py`, `test_tsp_approx.py` | AI-drafted, reviewed by me |
| `benchmarks/week8_complexity_benchmark.py` | AI-drafted, reviewed by me |
| `examples/week8_demo.py`, `tools/week8_facts.py`, `tools/build_week8_pdf.py` | AI-drafted, reviewed by me |
| `analysis/week8_report.md`, the README's Week 8 section | AI-drafted, edited by me |
| Git commit messages | AI-drafted |

## What was *not* AI-generated

**The measurements.** Every timing, node count, ratio and chart this week
came from running `benchmarks/week8_complexity_benchmark.py` on my machine
with master seed 42. Exact solvers stop growing their input size before a
single run would pass 30 seconds, and every such stop is recorded in
`benchmarks/results/week8/sweep_limits.csv`; nothing is extrapolated. The
report's figures are printed from the result CSVs by `tools/week8_facts.py`,
so they can be re-checked against a fresh run in one command.

**The anchor values.** The expected answers the tests assert were worked
out and cross-checked before any code was written: the Sipser formula's
13-node, 20-edge graph with k = 8 and its single satisfying assignment, the
unsatisfiable eight-clause formula's 30-node, 51-edge graph whose minimum
cover is 20 against k = 19, the subset-sum answers for [3, 34, 4, 12, 5, 2],
the vertex cover sizes on the path, the star and K3,3, and the two TSP
anchors, including the points on a line where nearest neighbor costs 62
against an optimum of 48.

## Direct quotation

**None.** No text produced by the AI tool is presented as a quotation from
a source, and no text from any source is reproduced verbatim without
attribution.

## Sources other than AI

* The Blackboard Week 8 assignment instructions, Week 8 Plan and Readings.
* Cormen, Leiserson, Rivest and Stein, *Introduction to Algorithms*, 4th
  ed., Ch. 34 (NP-completeness) and Ch. 35 (approximation algorithms,
  §35.1 the vertex-cover problem).
* Amakobe, M. (2025). *Advanced Computational Algorithms*, Ch. 8.
* Cook, S. A. (1971). *Proceedings of the Third Annual ACM Symposium on
  Theory of Computing*, 151-158.
* Karp, R. M. (1972). In *Complexity of Computer Computations*, 85-103.
* Garey, M. R., and Johnson, D. S. (1979). *Computers and Intractability*.
* Selman, B., Kautz, H., and Cohen, B. (1994). *AAAI-94*, 337-343.
* Python, pytest, numpy and matplotlib documentation.

---

# Week 9 - Approximation Algorithms

## Tool used

The same: **Anthropic Claude, via the Claude Code command-line agent**, run
locally. No other AI tool was used.

## How it was used

The same method and division of labour as Weeks 1 through 8. I wrote a
specification from the Blackboard Week 9 instructions and readings,
including the anchor values the tests assert against, and directed the tool
to implement against it. The specification fixed the decisions that decide
correctness: Week 9 code in its own package; Week 8's exact vertex cover,
Euclidean instances and nearest neighbor and Week 6's Held-Karp reused
rather than rewritten; SciPy's HiGHS solver for every LP and MILP; Week 9's
tests and outputs in `tests/week9/` and `benchmarks/results/week9/` because
two required test names and the table name belong to Weeks 6 and 8;
Christofides taken from networkx and labelled as a library comparison; and
the report's organization around the polynomial-time lower bound each
guarantee is proved against. The model drafted the code, the tests and the
first draft of the report; I reviewed them and decided what the results
support.

## What was AI-generated

| File | Status |
|---|---|
| `src/approximation/` (all five modules and the package init) | AI-drafted, reviewed by me |
| `src/utils/lp_solver.py` and the Week 9 figures appended to `src/utils/visualization.py` | AI-drafted, reviewed by me |
| `tests/week9/` (five test files) | AI-drafted, reviewed by me |
| `benchmarks/week9_approx_benchmark.py` | AI-drafted, reviewed by me |
| `examples/week9_demo.py`, `tools/week9_facts.py`, `tools/build_week9_pdf.py` | AI-drafted, reviewed by me |
| `analysis/week9_report.md`, the README's Week 9 section | AI-drafted, edited by me |
| Git commit messages | AI-drafted |

## What was *not* AI-generated

**The measurements.** Every cost, ratio, time and chart this week came from
running `benchmarks/week9_approx_benchmark.py` on my machine with master
seed 42. The report's figures are printed from the result CSVs by
`tools/week9_facts.py`, so they can be re-checked against a fresh run in one
command.

**The anchor values.** The expected answers the tests assert were worked
out and cross-checked before any code was written: the triangle's LP value
of 1.5 and the star's of 1.0, the set-cover instance on which greedy picks
three sets against an optimum of two, the facility-location instance with
optimum 19, the MST-doubling tours on the unit square and on the points on
a line (48, where Week 8's nearest neighbor gave 62), and the Max-Cut
optima of K4, the 5-cycle and K3,3.

## Direct quotation

**None.** No text produced by the AI tool is presented as a quotation from
a source, and no text from any source is reproduced verbatim without
attribution.

## Sources other than AI

* The Blackboard Week 9 assignment instructions and Readings.
* Cormen, Leiserson, Rivest and Stein, *Introduction to Algorithms*, 4th
  ed., Ch. 35 (Approximation Algorithms).
* Amakobe, M. (2025). *Advanced Computational Algorithms*, Ch. 9.
* Christofides, N. (1976). Report 388, Carnegie-Mellon University.
* Chvatal, V. (1979). *Mathematics of Operations Research*, 4(3), 233-235.
* Vazirani, V. V. (2001). *Approximation Algorithms*. Springer.
* SciPy (HiGHS), networkx, Python, pytest, numpy and matplotlib documentation.

---

# Week 10 - Network Flows, Matching, and Large-Scale Graph Optimization

## Tool used

The same: **Anthropic Claude, via the Claude Code command-line agent**, run
locally. No other AI tool was used.

## How it was used

The same method and division of labour as Weeks 1 through 9. I wrote a
specification from the Blackboard Week 10 instructions and readings,
including the anchor values the tests assert against, and directed the tool
to implement against it. The specification fixed the decisions that decide
correctness: the required `FlowNetworkSolver/` tree placed in
`src/flow_network_solver/` so it sits with every other week's project; an
array-based residual network so push-relabel could reach 50,000 nodes in
pure Python; networkx allowed only as a cross-check in tests and for
drawing, never as a solver; and the report's organization around one
residual graph read in different ways. The model drafted the code, the
tests and the first draft of the report; I reviewed them and decided what
the results support.

## What was AI-generated

| File | Status |
|---|---|
| `src/flow_network_solver/` (core, applications, visualization, utils, CLI and sample inputs) | AI-drafted, reviewed by me |
| The Week 10 figures appended to `src/utils/visualization.py` | AI-drafted, reviewed by me |
| `tests/week10/` (seven test files) | AI-drafted, reviewed by me |
| `benchmarks/week10_flow_benchmark.py` | AI-drafted, reviewed by me |
| `examples/week10_demo.py`, `tools/week10_facts.py`, `tools/build_week10_pdf.py` | AI-drafted, reviewed by me |
| `analysis/week10_report.md`, the README's Week 10 section | AI-drafted, edited by me |
| Git commit messages | AI-drafted |

## What was *not* AI-generated

**The measurements.** Every time, count, memory figure and chart this week
came from running `benchmarks/week10_flow_benchmark.py` on my machine with
master seed 42. A run that passed the 20-second cap was aborted and not
reported, and every such cap is recorded in
`benchmarks/results/week10/size_caps.csv`. The report's figures are printed
from the result CSVs by `tools/week10_facts.py`, so they can be re-checked
against a fresh run in one command.

**The anchor values.** The expected answers the tests assert were computed
and cross-checked with networkx before any code was written: the CLRS
network's max flow of 23 and its min cut, the min-cost instance with flow 6
and cost 24, the matching of size 3, the schedule with three jobs assigned,
and the segmentation mask and cut value on the small test image.

## Direct quotation

**None.** No text produced by the AI tool is presented as a quotation from
a source, and no text from any source is reproduced verbatim without
attribution.

## Sources other than AI

* The Blackboard Week 10 assignment instructions and Readings.
* Cormen, Leiserson, Rivest and Stein, *Introduction to Algorithms*, 4th
  ed., Ch. 24 (Maximum Flow).
* Amakobe, M. (2025). *Advanced Computational Algorithms*, Ch. 10.
* Edmonds, J., and Karp, R. M. (1972). *Journal of the ACM*, 19(2), 248-264.
* Goldberg, A. V., and Tarjan, R. E. (1988). *Journal of the ACM*, 35(4),
  921-940.
* Boykov, Y., and Kolmogorov, V. (2004). *IEEE TPAMI*, 26(9), 1124-1137.
* networkx, Python, pytest, numpy and matplotlib documentation.

---

# Week 11 - Fast Pattern Matching, Indexing, and Advanced Text Processing

## Tool used

The same: **Anthropic Claude, via the Claude Code command-line agent**, run
locally. No other AI tool was used.

## How it was used

The same method and division of labour as Weeks 1 through 10. I wrote a
specification from the Blackboard Week 11 instructions and readings,
including the anchor values the tests assert against, and directed the tool
to implement against it. The specification fixed the decisions that decide
correctness: the required `StringSearchEngine/` tree placed in
`src/string_search_engine/` so it sits with every other week's project; one
convention shared by every method (0-based, overlapping, sorted positions);
the exact rolling-hash definition the Rabin-Karp anchors depend on; a numpy
prefix-doubling suffix array so the index reaches 5 MB, which a pure-Python sort cannot; the
suffix tree built from the suffix array and LCP (Option A) rather than by
Ukkonen's algorithm; synthetic, seeded benchmark texts rather than
downloaded data; and the report's organization around what each method
stores before it searches. The model drafted the code, the tests and the
first draft of the report; I reviewed them and decided what the results
support.

## What was AI-generated

| File | Status |
|---|---|
| `src/string_search_engine/` (core, applications, visualization, utils and the example files) | AI-drafted, reviewed by me |
| The Week 11 figures appended to `src/utils/visualization.py` | AI-drafted, reviewed by me |
| `tests/week11/` (seven test files) | AI-drafted, reviewed by me |
| `benchmarks/week11_benchmark_search.py` | AI-drafted, reviewed by me |
| `examples/week11_demo.py`, `tools/week11_facts.py`, `tools/build_week11_pdf.py` | AI-drafted, reviewed by me |
| `analysis/week11_report.md`, the README's Week 11 section | AI-drafted, edited by me |
| Git commit messages | AI-drafted |

## What was *not* AI-generated

**The measurements.** Every time, count, memory figure and chart this week
came from running `benchmarks/week11_benchmark_search.py` on my machine with
master seed 42. Every benchmark text is synthetic and generated from a seed;
none of it is real genomic or English data. Every size cap is recorded in
`benchmarks/results/week11/size_caps.csv`. The report's benchmark figures
are printed from the result CSVs by `tools/week11_facts.py`.

**The anchor values.** The expected answers the tests assert were computed
by brute force before any code was written: the LPS arrays and match
positions, the Rabin-Karp spurious-hit counts at small moduli, the suffix
arrays, LCP arrays and node counts for banana, mississippi and abracadabra,
the plagiarism scores, the FASTA search results and the autocomplete
rankings.

## Direct quotation

**None.** No text produced by the AI tool is presented as a quotation from
a source, and no text from any source is reproduced verbatim without
attribution.

## Sources other than AI

* The Blackboard Week 11 assignment instructions and Readings.
* Cormen, Leiserson, Rivest and Stein, *Introduction to Algorithms*, 4th
  ed., Ch. 32 (String Matching).
* Amakobe, M. (2025). *Advanced Algorithms: Concepts, Complexity, and
  Applied Projects*, Ch. 11.
* Knuth, D. E., Morris, J. H., and Pratt, V. R. (1977). *SIAM Journal on
  Computing*, 6(2), 323-350.
* Karp, R. M., and Rabin, M. O. (1987). *IBM Journal of Research and
  Development*, 31(2), 249-260.
* Manber, U., and Myers, G. (1993). *SIAM Journal on Computing*, 22(5),
  935-948.
* Kasai, T., Lee, G., Arimura, H., Arikawa, S., and Park, K. (2001). CPM
  2001, LNCS 2089, 181-192.
* Gusfield, D. (1997). *Algorithms on Strings, Trees, and Sequences*.
* numpy, Python, pytest and matplotlib documentation.

---

# Week 12 - Fast Transforms, Stable Computation, Signal Processing, and Image Compression

## Tool used

The same: **Anthropic Claude, via the Claude Code command-line agent**, run
locally. No other AI tool was used.

## How it was used

The same method and division of labour as Weeks 1 through 11. I wrote a
specification from the Blackboard Week 12 instructions and readings,
including the anchor values the tests assert against, and directed the tool
to implement against it. The specification fixed the decisions that decide
correctness: the required `FFTAnalyzer/fft_analyzer/` tree placed in
`src/fft_analyzer/` so it sits with every other week's project; every
transform, decomposition, filter and the DCT written by hand, with numpy's
and scipy's FFT and linear-algebra routines allowed only as test
cross-checks and labelled library references in the benchmark; the FFT sign
and scaling conventions, the orthonormal DCT and the JPEG quantization
scaling the anchors depend on; synthetic, seeded audio, images and time
series rather than downloaded data; and the report's organization around
moving each problem to where it is easy and measuring what the round trip
costs. The model drafted the code, the tests and the first draft of the
report; I reviewed them and decided what the results support.

## What was AI-generated

| File | Status |
|---|---|
| `src/fft_analyzer/` (core, signal, image, applications, visualization and the example files) | AI-drafted, reviewed by me |
| The Week 12 figures appended to `src/utils/visualization.py` | AI-drafted, reviewed by me |
| `tests/week12/` (seven test files) | AI-drafted, reviewed by me |
| `benchmarks/week12_benchmark.py` | AI-drafted, reviewed by me |
| `examples/week12_signal_demo.py`, `week12_audio_demo.py`, `week12_image_demo.py`, `tools/week12_facts.py`, `tools/build_week12_pdf.py` | AI-drafted, reviewed by me |
| `analysis/week12_report.md`, the README's Week 12 section | AI-drafted, edited by me |
| Git commit messages | AI-drafted |

## What was *not* AI-generated

**The measurements.** Every benchmark time, error, condition number and
chart this week came from running `benchmarks/week12_benchmark.py` on my
machine with master seed 42; the application results and the demo charts
come from the three `examples/week12_*_demo.py` scripts. The audio, image and time series are synthetic and
generated from seeds; none of them is real recorded, photographic or market
data. The report's benchmark figures are printed from the result CSV by
`tools/week12_facts.py`.

**The anchor values.** The expected answers the tests assert were computed
with numpy and scipy as an independent reference before any code was
written: the small FFT and convolution results, the LU factors and
determinant of the worked example, the pivoting failure on the 1e-20
matrix, the Hilbert condition numbers and orthogonality losses, the
cancellation cases, the window values, the two-tone filter results, the DCT
and quantization tables, and the period of the synthetic series.

## Direct quotation

**None.** No text produced by the AI tool is presented as a quotation from
a source, and no text from any source is reproduced verbatim without
attribution.

## Sources other than AI

* The Blackboard Week 12 assignment instructions and Readings.
* Cormen, Leiserson, Rivest and Stein, *Introduction to Algorithms*, 4th
  ed., Ch. 28 (Matrix Operations) and Ch. 30 (Polynomials and the FFT).
* Amakobe, M. (2025). *Advanced Algorithms: Concepts, Complexity, and
  Applied Projects*, Ch. 12.
* Cooley, J. W., and Tukey, J. W. (1965). *Mathematics of Computation*,
  19(90), 297-301.
* Strassen, V. (1969). *Numerische Mathematik*, 13(4), 354-356.
* Golub, G. H., and Van Loan, C. F. (2013). *Matrix Computations* (4th ed.).
* Higham, N. J. (2002). *Accuracy and Stability of Numerical Algorithms* (2nd
  ed.), Ch. 23 and 24.
* Wallace, G. K. (1992). *IEEE Transactions on Consumer Electronics*, 38(1),
  xviii-xxxiv.
* numpy, scipy, Python, pytest, pillow and matplotlib documentation.

---

# Week 13 - Advanced Data Structures: Range Queries, Persistence, Succinct Structures and Cache-Oblivious Methods

## Tool used

The same: **Anthropic Claude, via the Claude Code command-line agent**, run
locally.

## How it was used

The same method and division of labour as Weeks 1 through 12. I wrote a
specification from the Blackboard Week 13 instructions and readings,
including the anchor values the tests assert against, and directed the tool
to implement against it. The specification fixed the decisions that decide
correctness: the required `AdvancedDataStructures/advds/` tree placed in
`src/advds/` so it sits with every other week's project; every structure
and query written by hand, with `bisect`, `int.bit_count`, `np.cumsum`,
`np.searchsorted` and `np.unpackbits` kept out of the structures and queries and library
calls allowed only as test cross-checks and labelled benchmark references;
the half-open ranges of the core structures and the inclusive ranges of the
two application classes; the rank/select layout of 2,048- and 256-bit
levels with a select sample at every 512th 1 bit and every 512th 0 bit; the exact `synthetic_dna`
expression the DNA anchors depend on; synthetic, seeded inputs rather than
downloaded data; cache misses counted with an LRU simulator rather than
timed; and the report's organization around the axis each structure halves.
The model drafted the code, the tests and the first draft of the report,
and a second pass of the model reviewed each module against the
specification and fixed what it found; I reviewed the result and decided
what the measurements support.

## What was AI-generated

| File | Status |
|---|---|
| `src/advds/` (trees, succinct, cache_oblivious, applications, benchmarks and the synthetic FASTA example) | AI-drafted, reviewed by me |
| `tests/week13/` (eight test files) | AI-drafted, reviewed by me |
| `benchmarks/week13_benchmark.py` | AI-drafted, reviewed by me |
| `examples/week13_range_query_demo.py`, `week13_vcs_demo.py`, `week13_dna_demo.py`, `tools/week13_facts.py`, `tools/build_week13_pdf.py` | AI-drafted, reviewed by me |
| `analysis/week13_report.md`, the README's Week 13 section | AI-drafted, edited by me |
| Git commit messages | AI-drafted |

## What was *not* AI-generated

**The measurements.** Every benchmark time, node count, miss count and
chart this week came from running `benchmarks/week13_benchmark.py` on my
machine with master seed 42; the application results come from the three
`examples/week13_*_demo.py` scripts and the tests. The DNA sequences, the
FASTA fragment, the matrices, the bit vectors and the version history are
synthetic and generated from seeds; none of them is real genomic or
repository data. The English text sample is this repository's own README.
The report's benchmark figures are printed from the result CSV by
`tools/week13_facts.py`.

**The anchor values.** The expected answers the tests assert were computed
with a brute-force reference before any code was written: the segment-tree
and Fenwick results on `[5, 2, 8, 1, 9, 3, 7, 4, 6, 0]`, the persistent
tree's node counts, the rank and select values of the 16-bit and seeded
1,000-bit vectors, the wavelet-tree queries on `ACGTACGTTGCA`, the twelve
exact simulated miss counts (six traces, naive and recursive), the van Emde Boas orders, the Burrows-Wheeler
transform of `ACGTACGTTGCA$` and the pattern counts on
`synthetic_dna(100000, 42)`.

## Direct quotation

**None.** No text produced by the AI tool is presented as a quotation from
a source, and no text from any source is reproduced verbatim without
attribution.

## Sources other than AI

* The Blackboard Week 13 assignment instructions and Readings.
* Cormen, Leiserson, Rivest and Stein, *Introduction to Algorithms*, 4th
  ed., Ch. 17 (Augmenting Data Structures).
* Amakobe, M. (2025). *Advanced Algorithms: Concepts, Complexity, and
  Applied Projects*, Ch. 13.
* Fenwick, P. M. (1994). *Software: Practice and Experience*, 24(3),
  327-336.
* Driscoll, J. R., Sarnak, N., Sleator, D. D., and Tarjan, R. E. (1989).
  *Journal of Computer and System Sciences*, 38(1), 86-124.
* Jacobson, G. (1989). *30th Annual Symposium on Foundations of Computer
  Science*, 549-554.
* Grossi, R., Gupta, A., and Vitter, J. S. (2003). *Proceedings of the 14th
  Annual ACM-SIAM Symposium on Discrete Algorithms*, 841-850.
* Ferragina, P., and Manzini, G. (2000). *Proceedings of the 41st Annual
  Symposium on Foundations of Computer Science*, 390-398.
* Frigo, M., Leiserson, C. E., Prokop, H., and Ramachandran, S. (1999).
  *40th Annual Symposium on Foundations of Computer Science*, 285-297.
* numpy, Python, pytest and matplotlib documentation.

---

# Week 14 - Final Project: Capstone Launch (near-duplicate document detection)

## Tools used

**Anthropic Claude**, in two ways this week:

- **Claude (Cowork)** helped me choose the project topic and wrote the build specification for the capstone launch.
- **Claude Code**, the command-line agent run locally, wrote the code, the tests, the notebook and the draft text
  from that specification.

## How it was used

Claude Code built `FinalProject/` from the specification: the `neardup` prototype package (ingestion, shingling,
vectorized MinHash, LSH banding, exact verification, union-find, the pipeline, the synthetic generator, metrics,
logging and the command-line interface), its pytest suite, the early benchmark and figures, the experimental-plan
notebook, the architecture diagram and the draft of the proposal. It checked each of the 13 references against the
publisher, Crossref or the documentation page, corrected the details that did not match, and recorded them in
`FinalProject/docs/references.bib`. I reviewed the work.

## What was AI-generated

| File | Status |
|---|---|
| `FinalProject/src/neardup/` and `FinalProject/tests/` | AI-drafted, reviewed by me |
| `FinalProject/analysis/experiments.ipynb` | AI-drafted, reviewed by me |
| `FinalProject/docs/proposal.md` and `proposal.pdf`, `FinalProject/README.md`, `FinalProject/data/README.md` | AI-drafted, reviewed by me |
| `FinalProject/docs/make_architecture_diagram.py`, `FinalProject/tools/` | AI-drafted, reviewed by me |
| The build specification | drafted by Claude (Cowork) |
| Git commit messages | AI-drafted |

## What was *not* AI-generated

**The measurements.** Every benchmark number and figure comes from running `python -m neardup.cli bench` on my
machine with seed 42, and the proposal's numbers are printed from the result files by
`FinalProject/tools/proposal_facts.py`. The corpus is synthetic, made by the project's seeded generator; it contains
no real text, and nothing real was downloaded.

## Direct quotation

**None.** No text produced by the AI tools is presented as a quotation from a source, and no text from any source is
reproduced verbatim without attribution.

## Sources other than AI

The 13 sources in `FinalProject/docs/references.bib`, the Blackboard Week 14 assignment instructions, and the numpy,
pandas, matplotlib, pytest and Jupyter documentation.

---

# Week 15 - Final Project: Development (near-duplicate document detection)

## Tools used

**Anthropic Claude**, in two ways this week:

- **Claude (Cowork)** wrote the build specification for this week.
- **Claude Code**, the command-line agent run locally, wrote the code, ran the experiments and wrote the draft text
  from that specification.

## How it was used

Claude Code restructured `FinalProject/src` into the `algorithms`, `data_structures` and `utils` packages and added
the prefix-filter exact join, the SimHash baseline, the Bloom-filter exact-duplicate stage, the LSH bucket cap, the
YAML configuration and the 20 Newsgroups loader. It organized the tests into correctness, edge-case and performance
files, wrote and ran experiments E1-E6, and wrote the chart, table and summary code, the notebook builder, the report
draft, the slide builder and the documentation. It checked the six new references against the publishers' records
and added them to `FinalProject/docs/references.bib`. I reviewed the work.

## What was AI-generated

| File | Status |
|---|---|
| `FinalProject/src/`, `FinalProject/tests/`, `FinalProject/configs/` | AI-drafted, reviewed by me |
| `FinalProject/tools/`, `FinalProject/slides/build_slides.py`, `FinalProject/docs/make_architecture_diagram.py` | AI-drafted, reviewed by me |
| `FinalProject/docs/final_report_draft.src.md` (and the built `.md` and `.pdf`), `FinalProject/slides/draft_presentation.pptx` | AI-drafted, reviewed by me |
| `FinalProject/analysis/experiments.ipynb`, `FinalProject/results/summary.md`, `FinalProject/README.md`, `FinalProject/data/README.md` | AI-drafted, reviewed by me |
| The build specification | drafted by Claude (Cowork) |
| Git commit messages | AI-drafted |

## What was *not* AI-generated

**The measurements.** Every number in `FinalProject/results/` comes from running
`python src/main.py experiments` on my machine with seed 42. The report draft, the summary, the slides and the README
snapshot take their numbers from the processed CSVs through `FinalProject/tools/report_facts.py`; none is typed by
hand. The 20 Newsgroups posts are real text written by Usenet users (Lang, 1995); they are downloaded into the
git-ignored `FinalProject/data/cache/` and never committed.

## Direct quotation

**None.** No text produced by the AI tools is presented as a quotation from a source, and no text from any source is
reproduced verbatim without attribution.

## Sources other than AI

The 19 sources in `FinalProject/docs/references.bib`, the Week 15 build specification, and the NumPy, pandas,
matplotlib, scikit-learn, PyYAML, python-pptx, pytest and Jupyter documentation.

---

# Week 16 - Final Project: Capstone Completion (near-duplicate document detection)

## Tools used

**Anthropic Claude**, in two ways this week:

- **Claude (Cowork)** wrote the build specification for this week.
- **Claude Code**, the command-line agent run locally, wrote the code, ran the additional experiments and wrote the
  report, slide and speaker-script text from that specification. Some sections of the report were drafted by Claude
  Code subagents and checked by other subagents against the code and the result files before Claude Code assembled
  them.

## How it was used

Claude Code wrote the final slide deck and its speaker script, the final technical report and its build script
(including the BibTeX-to-APA reference generator), the threshold-sweep and stage-ablation experiments E7 and E8, the
stress tests, the PNG and PDF plot copies and JSON tables, the rewritten results summary, the reproducibility script
and the README. A Claude Code subagent fact-checked the speaker script against the result files, the code and the
Bayardo et al. (2007) paper; its corrections were applied before the deck was published. I reviewed the work.

## What was AI-generated

| File | Status |
|---|---|
| `FinalProject/slides/build_final_slides.py`, `final_presentation.pptx`, `speaker_script.md` | AI-drafted, reviewed by me |
| `FinalProject/docs/final_report.src.md` (and the built `.md` and `.pdf`) | AI-drafted, reviewed by me |
| `FinalProject/src/`, `FinalProject/tests/test_stress.py`, `FinalProject/tools/` | AI-drafted, reviewed by me |
| `FinalProject/results/summary.md`, `FinalProject/README.md`, `FinalProject/tools/reproduce.sh` | AI-drafted, reviewed by me |
| The build specification | drafted by Claude (Cowork) |
| Git commit messages | AI-drafted |

## What was *not* AI-generated

**The measurements.** Every number comes from running the experiments on my machine with seed 42; E1-E6 are the
Week 15 runs, and E7 and E8 were run this week. The report, the summary, the slides and the README take their numbers
from the result files through `FinalProject/tools/report_facts.py`. The recorded presentation and the signed
integrity statement are mine and are not in the repository.

## Direct quotation

**None.** No text produced by the AI tools is presented as a quotation from a source, and no text from any source is
reproduced verbatim without attribution.

## Sources other than AI

The 19 sources in `FinalProject/docs/references.bib`, the Week 16 build specification, and the documentation of the
libraries listed in `FinalProject/requirements.txt`.
