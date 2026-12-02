# Proposal 08: UseQ-AutoAlgo Ω — Self-Invented Learning Algorithms & Pure Self-Recursive Construction of a 1,000+ LOC Application (Zero Added Corpus)

- **Status**: Approved and Initiated for Execution
- **Architectural Constraint**: Zero Transformer / Zero Attention / Zero KV-Cache (Useful-2.5 `L=14, D=512, DH=32, E=84` Warp-Native Delta-Tape + WLT), with all training strictly bounded to **`< 3.0 GB` (measured `1.88 GB` engine / `2.12 GB` physical VRAM)**
- **Starting Checkpoint**: `checkpoints/useful2_500m_code_p07.u2bf` + `.wlt` (already achieving `5/5 = 100%` on strictly unseen Python and `6/8 = 75%` on combined programming)
- **Iron Law**: **Zero external added corpus** (no fetching new books, no feeding new corpora, no injecting human reference-solution code) — 100% of capability gains come solely from the model's own self-recursive trial and error, real Python interpreter feedback, traceback self-repair, and learning algorithms invented by the model itself!

---

## 1. Core Paradigm Shift: Moving Beyond "Menu Selection" to Model-Authored Learning Algorithm Code

Proposal 04's legacy meta-learning engine (`useful_meta_learn.rs`) had a fundamental ceiling: it performed A/B selection over 4 human-hardcoded discrete hyperparameter presets (`match gen { 1..4 }`). The model did not "invent" a learning method — it merely selected an index from a preset list.

**Proposal 08 (`UseQ-AutoAlgo Ω`) completely abolishes preset learning-method menus**:

1. **Open-Ended Executable Learning Algorithm Interface (Python Code Written by the Model Itself)**
   Useful must write 4 genuinely executable Python learning-control functions from scratch and assemble them into a standalone module `checkpoints/invented_algos/algo_gen{g}.py`:
   - `def compute_lr(step, total_steps, pass_rate):` — model-invented dynamic learning-rate multiplier law (replacing human-hardcoded cosine/step decay)
   - `def sample_weight(is_pass, is_repair, n_lines, fail_cnt):` — model-invented sample confidence and reinforcement/unlearning weight formula (governing gradient allocation across self-repaired passes, first-try passes, long functions, and repeatedly failing samples)
   - `def branch_temp(branch_idx, total_branches, pass_rate):` — model-invented `BG=16` multi-branch exploration temperature schedule (self-inventing the scheduling policy between greedy convergence and high-temperature divergent exploration)
   - `def curriculum_priority(level, fail_cnt, solved):` — model-invented curriculum difficulty priority scheduler (deciding which unsolved submodules to target first in the next round)
2. **Multi-Generation Open-Ended Invention + Real Python Interpreter Validation + Same-Start GPU A/B Tournament**
   - In each generation, Useful invents 16 candidate learning-algorithm implementations via `BG=16` GPU parallel sampling;
   - If a self-invented implementation triggers a syntax error, runtime exception, or illegal return value, the engine feeds the **real `python` error traceback directly back to Useful for self-repair**;
   - Every self-invented algorithm file `algo_gen{g}.py` that passes live boundary tests enters a **strictly same-start GPU A/B tournament** against the reigning champion (`snapshot_ram_bf16` restores identical weights and optimizer state; the Rust CUDA engine invokes `python algo_gen{g}.py` live to query per-step `lr / weight / temp / priority` and runs real LOMO-Muon training, comparing pass rate and learning speed on strictly held-out validation problems);
   - **Only a self-invented `.py` learning algorithm that genuinely defeats the reigning champion under identical starting conditions is promoted to `checkpoints/invented_algos/champion_algo.py`**, and the winning model-authored algorithm code is incorporated into self-recursive reinforcement!

---

## 2. Pure Self-Recursive Construction of a 1,000+ LOC Runnable Software System (`UseQ-MegaBuild Ω`)

Under the hard constraints of a single `506M` (`seq=512`) zero-Transformer model and **zero added external training corpus**, how can the model self-recursively write a **1,000+ LOC, zero-fluff, genuinely executable large Python software system that passes 100% of unit and integration tests**?

The answer is **Hierarchical Modular Self-Recursion**:

1. **Real Large-Scale Software Target: `UsefulCore` 10-Subsystem Integrated Computing & Data Engine (`D:\math\useful_mega_app\useful_mega_suite.py`)**
   Architected as **10 coordinated real subsystems totaling 66+ progressive, composable Python functions (Level 1 foundational primitives -> Level 2 composite algorithms -> Level 3 stateful engines & cross-module pipelines)**:
   - `M01_VecMath`: vector addition/subtraction/scaling, dot product, norm, cosine similarity, matrix transpose and multiplication
   - `M02_StatsML`: mean, variance, standard deviation, median, quantile, normalization, linear regression slope/intercept
   - `M03_TextTok`: whitespace normalization, tokenization, term frequency, Top-K frequent terms, N-grams, Jaccard similarity, BM25 term scoring
   - `M04_DataStruct`: Reverse Polish Notation (RPN) stack evaluation, bracket matching, nested list flattening, chunking, order-preserving deduplication, sorted merge, cyclic rotation
   - `M05_SortSearch`: binary search, lower-bound search, insertion sort, merge sort, K-th smallest element, two-sum indices
   - `M06_Compression`: Run-Length Encoding (RLE) encode/decode, Caesar cipher encode/decode, FNV-1a 32-bit hash, checksum
   - `M07_GraphEngine`: adjacency-list construction, BFS breadth-first traversal, DFS depth-first traversal, unweighted shortest path, directed-graph cycle detection, topological sort
   - `M08_MiniKVDB`: in-memory key-value store creation, write, read, delete, prefix search, threshold filtering, snapshot merge
   - `M09_ExprEngine`: arithmetic lexical tokenization, four-operation expression evaluation, numeric clamping, linear interpolation, polynomial evaluation, moving average
   - `M10_Scheduler`: task node construction, priority sorting, ready-task filtering, total makespan calculation, group-by-key, full-system end-to-end cross-module pipeline analysis
2. **Pure Self-Recursive Training Loop Driven Entirely by Useful's Self-Invented Algorithm**
   - Each round calls `champion_algo.py` to compute:
     - `curriculum_priority(...)` deciding which functions to tackle first in the current round (respecting the dependency hierarchy: when testing higher-level functions, the harness directly loads and invokes the lower-level functions already written and verified by Useful!);
     - `branch_temp(...)` controlling `BG=16` GPU parallel exploration temperatures;
   - 16 CPU threads run real `python` unit tests in parallel; for failing yet near-correct branches, real Python tracebacks are captured and fed back to Useful for **traceback self-repair**;
   - **Zero-Added-Corpus Principle**: As soon as a function passes 100% of its unit tests, it is immediately locked into `solved_code[id]`, and **`< 3 GB` LOMO-Muon online self-reinforcement trains exclusively on code authored and test-verified by Useful itself** (weighted by the self-invented `sample_weight(...)`, step-sized by `compute_lr(...)`, combined with the model's self-identity anti-forgetting shield and negative reinforcement on failed branches);
   - As more Level 1/2 functions are solved, the model's ability to write code, compose multi-line control flow, and repair bugs snowballs, ultimately conquering the higher-level complex modules!
3. **Full-System Assembly & Strictly Honest On-Device Verification**
   - Automatically assembles all autonomously authored and verified functions, the real cross-module integration pipeline, CLI entry point, and full self-check suite into a single-file runnable large-scale program: `D:\math\useful_mega_app\useful_mega_suite.py`;
   - Executes `python D:\math\useful_mega_app\useful_mega_suite.py` live on-device to verify `exit code == 0` and 100% passage of all unit tests and end-to-end cross-module pipeline assertions;
   - **100% Scientifically Honest Reporting**: Explicitly disaggregates and publishes:
     - Total lines of code in the complete runnable program (target `>= 1,000` lines)
     - Exact breakdown of **real test-verified lines authored directly by the Useful model** vs. assembly/test-suite harness lines
     - Autonomously solved function count `X / 66`
     - Complete unmodified source code of the model-invented champion algorithm `champion_algo.py`
     - End-to-end `nvidia-smi` / engine VRAM usage throughout training (strictly honoring `< 3 GB`)

---

## 3. Concurrent Web Studio Code-Block & Syntax-Highlighting Rollout

- Built an offline zero-dependency **single-pass lexical syntax highlighter for Python & Rust**, IDE-style code block cards (language badge, line count, non-selectable line numbers, one-click copy), smart detection for unfenced raw code, and dual light/dark theme support inside `useful_ai/web/index.html`.
- Real-time visualization of the `AutoAlgo` self-invented learning algorithm and `1000+ LOC` pure self-recursive engineering status inside the right-hand `Brain Telemetry` drawer.
