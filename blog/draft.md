By Lihua (Lily) Xiong as part of the Stanford CS224W course project.

# Teaching a SAT Solver Where to Look: Which Graph Neural Network Best Guides Cryptanalysis?

*We compare five GNN designs for steering the Glucose SAT solver on HiTag2 key-recovery instances. Before training anything, a graph-theory check tells us which designs can possibly help.*

**Code:** [Colab notebook]([[COLAB LINK]]) · **Data:** [Hugging Face dataset]([[HF DATASET LINK]]) · Built on RLAF [5] (MIT licence)

<!-- MEDIUM: title and subtitle above go into Medium's title/subtitle fields; the byline stays the first line of the body. -->

---

## 1. A car key, a SAT solver and a graph neural network

Many car keys contain a small radio chip that proves to the immobilizer that it is the right key. A widely deployed family of these chips runs a lightweight cipher called **HiTag2**, which researchers have shown can be broken in minutes [1]. One way to attack it is to turn the cipher into Boolean equations and hand them to a **SAT solver** [2]. SAT-based cryptanalysis like this is a standard way to audit lightweight ciphers [2, 3]. The cipher becomes a **CNF** formula (an AND of clauses, each an OR of literals such as `x` or `¬x`), and the solver searches for a consistent key. The faster the solver, the cheaper the attack, so **solver speed is the bottleneck**.

RLAF (Tönshoff & Grohe, ICLR 2026) [5] makes the solver faster with a **graph neural network (GNN)**. The GNN does not replace the solver: it looks at the formula once and tells the solver which variables matter. On HiTag2 this made the Glucose solver up to 7.7× faster. Our question:

> **Does a more expressive GNN, or a better graph, guide the solver better?**

We compare five GNN designs on the same task, data and budget. A graph-theory check run before any training (1-WL, Section 5) predicts that extra expressive power cannot help on these instances. The experiments test that prediction.

![Pipeline](figures/fig01_pipeline.png)
*Figure 1. The pipeline. A HiTag2 instance becomes a graph; a GNN runs once and outputs one weight per variable; the unmodified Glucose solver uses the weights to order its branching. Our main track trains the GNN with supervised UNSAT-core labels; RLAF's reinforcement learning is an optional extension.*

---

## 2. The data: HiTag2 instances, and why every one of them is UNSAT

We generate instances with **Grain of Salt** [4], an open-source tool that turns stream ciphers into CNF. We use RLAF's settings: HiTag2 with 56 observed keystream bits. An instance called **CRYPTO(n)** also fixes *n* bits of the secret to given values. [[CHECK: confirm in the RLAF paper / Grain-of-Salt docs that the n fixed "help bits" are key bits, and the exact wording of how they are chosen.]] Fewer fixed bits make the instance harder.

**Why all instances are UNSAT.** A **guess-and-determine** attack guesses some secret bits and asks the solver to determine the rest. Almost every guess is wrong. For a wrong guess the formula has no solution, and the solver can only stop once it has *proved* that: every branch of its search must end in a contradiction. CRYPTO(n) instances are exactly these wrong-guess branches, so they are all **unsatisfiable (UNSAT)**. Speeding up the attack therefore means speeding up **refutations**, not finding solutions faster. This matters below: on UNSAT formulas, the order in which the solver picks variables decides how long the proof is.

| | CRYPTO(22) (training) | CRYPTO(20) (test) |
|---|---|---|
| variables | ≈ 528 | ≈ 534 |
| clauses | ≈ 8,400 | ≈ 8,800 |
| literal–clause graph edges | ≈ 50,000 | [[RESULT PENDING: measure, or drop the row]] |
| plain Glucose decisions (mean) | 14,067 (20 instances) | 45,692 (100 instances × 5 seeds) |
| satisfiable? | never | never |

*Sizes measured on our generated sets (CRYPTO(22): 20-instance sample; CRYPTO(20): RLAF's test seed). Like RLAF, we train on CRYPTO(22) and test on the harder CRYPTO(20).*

With RLAF's generator seeds, our plain-Glucose counts are close to the paper's (45,692 vs 51,294 mean decisions on CRYPTO(20) [5]). We label 4,000 CRYPTO(22) training instances, 200 validation instances and the 100 CRYPTO(20) test instances for the supervised task (Section 7) and release them on Hugging Face.

**The ciphers' fingerprint: XORs.** In CNF, a k-variable XOR (parity) equation becomes 2^(k−1) clauses. Our detector finds 160–180 XORs per instance, mostly over 7 variables (64 clauses each), and **they make up 76% of all clauses**. This motivates model 4 below.

---

## 3. The solver, and the one place a GNN can help

### CDCL in one paragraph

Glucose [6] is a **CDCL** (conflict-driven clause learning) solver. It repeatedly **decides** a variable's value, **propagates** everything that is now forced, and on a contradiction **learns** a clause that explains it and backtracks. The decide step picks the variable with the highest **VSIDS** activity [7]: variables in recent conflicts get bumped, and old bumps decay. We measure cost in **decisions**, which, unlike seconds, do not depend on the machine.

### RLAF's interface: one weight per variable

RLAF [5] gives the solver a **weight w(x) > 0** and a **polarity p(x)** per variable. The patched Glucose starts x's activity at w(x) and multiplies every bump by w(x), so the weights shape the branching order for the whole run. The polarity sets which value is tried first.

| | per-decision guidance (earlier RL work) | one-shot weights (RLAF) |
|---|---|---|
| GNN calls per solver run | one per decision (> 10⁴ decisions/s) | **one** |
| what the GNN changes | the next branching choice | the score every choice is ranked by |
| can it make the solver wrong? | no | no: the solver stays complete and correct; bad weights only slow it down |

NeuroBack [26] also calls its GNN only once per instance, to set initial phases (polarities); RLAF adds the per-variable weight.

The weights reach Glucose as one comment line in the DIMACS input. Here is the function that writes it, from RLAF's `src/solving/solver.py`:

```python
def weight_line(var_params: np.ndarray) -> str:
    """ The 'c weight' comment line from which the guided solvers read polarities (sign) and weights. """
    params = ["c weight"]
    for i in range(var_params.shape[0]):
        weight = float(var_params[i, 1])
        sgn = 1 if var_params[i, 0] > 0 else -1
        params.append(f"{sgn * weight:.4f}")
    return " ".join(params)
```

So the solver receives `p cnf 529 8421`, then `c weight 1.0213 -0.9871 …`, then the clauses. Every model in this post only changes **how the numbers on that line are computed**.

### What RLAF achieved, and two things we learned before training

RLAF trains the GNN with reinforcement learning (GRPO [24]): the reward is minus the number of decisions. Their results with Glucose on HiTag2 (paper Table 1 [5]; the ratio and speed-up columns are our arithmetic):

| test set | Glucose decisions | + RLAF decisions | decision ratio | Glucose time (s) | + RLAF time (s) | speed-up |
|---|---|---|---|---|---|---|
| CRYPTO(20) | 51,294 | 3,541 | 0.07 | 1.16 | 0.15 | 7.7× |
| CRYPTO(15) | 225,447 | 64,150 | 0.28 | 5.74 | 1.40 | 4.1× |
| CRYPTO(10) | 3,753,850 | 1,520,075 | 0.40 | 162.45 | 64.95 | 2.5× |

We reproduced the pipeline on a laptop. Two quick checks changed how we evaluate.

**Finding 1: plain Glucose is a weak reference here.** Its default order (by variable index) suits Grain-of-Salt's numbering poorly. A random initial order with no learning at all already needs only about a quarter of the decisions:

![Baselines](figures/fig11_baselines_prelim.png)
*Figure 2. Preliminary baselines on RLAF's 100 CRYPTO(20) test instances × 5 solver seeds (our Nov 20 harness). The learned rows are RLAF policies after only 2 GRPO iterations, a pipeline check rather than a result; they already need about half the decisions of random weights. CryptoMiniSat, a solver built for cryptanalysis with native XOR reasoning [3, 28], counts decisions differently, so we compare it on time.*

So every model below is reported against **random weights and `-rnd-init`**, not only plain Glucose.

**Finding 2: only the weights matter.** Splitting a 2-iteration policy into its outputs (10 test instances): its polarities alone changed nothing (1.00×), and its weights alone gave the full effect (0.14×). Those weights spanned only 0.986–0.988, so what matters is their **ranking**, matching RLAF's own ablation [5]. Our GNNs only need to rank variables well.

---

## 4. The graph: turning a formula into a literal–clause graph

A GNN needs a graph. RLAF uses NeuroSAT's **literal–clause graph (LCG)** [8]:

- **Nodes:** one per *literal* (both `x` and `¬x` for every variable) and one per *clause*.
- **Edges:** literal — clause when the literal occurs in the clause, plus a special pairing `x ↔ ¬x`.

![Toy LCG](figures/fig02_lcg_toy.png)
*Figure 3. The literal–clause graph of a three-clause formula. A CRYPTO(22) instance has about 1,060 literal nodes and 8,400 clause nodes.*

The graph is **heterogeneous**: two node types with different roles, each with its own update function. The negation pairing is essential: without it, a satisfiable and an unsatisfiable formula can have identical graphs [13].

In PyTorch Geometric (PyG) [25], a graph with several node types is a `HeteroData` object. RLAF builds it from the clause list in a few lines (simplified from `cnf_to_pyg` in `src/data/cnf.py` and `AddNodeFeatures` in `src/data/transform.py`):

```python
from torch_geometric.data import HeteroData
from torch_geometric.utils import degree

def cnf_to_pyg(f: list[list[int]], num_var: int) -> HeteroData:
    # literal +v -> index 2(v-1)+1, literal -v -> index 2(v-1): x and ¬x sit next to each other
    lit_idx = np.concatenate(f)
    lit_idx = 2 * (np.abs(lit_idx) - 1) + (1 + np.sign(lit_idx)) // 2
    cls_idx = np.repeat(np.arange(len(f)), [len(c) for c in f])

    data = HeteroData()
    data["cls"].num_nodes = len(f)
    data["lit"].num_nodes = 2 * num_var
    data["cls", "lit"].edge_index = torch.tensor(np.stack([cls_idx, lit_idx]))  # one edge per (clause, literal)
    return data

# The only input features: log(1 + degree) of every node
edge_index = data["cls", "lit"].edge_index
data["cls"].x = torch.log(1 + degree(edge_index[0], data["cls"].num_nodes)).unsqueeze(1)
data["lit"].x = torch.log(1 + degree(edge_index[1], data["lit"].num_nodes)).unsqueeze(1)
```

The negation pairing needs no edge list: `x` and `¬x` sit at neighbouring indices, so the model just swaps row pairs (`flip_lit_emb` below). The only node features are log-degrees, with no variable IDs and no randomness. Keep that in mind for Section 5.

---

## 5. Message passing, 1-WL, and a prediction

### Message passing, step by step

A GNN layer updates every node's vector from its neighbours' vectors (**message passing** [9]): each neighbour sends its vector, the messages are **aggregated** by an order-independent function (sum, mean or max), and an MLP **updates** the node from its old vector and the aggregate. RLAF's layer does this in two half-steps, one per node type:

![Message passing](figures/fig03_message_passing.gif)
*Figure 4. One RLAF layer on the toy graph. First every clause aggregates its literals; then every literal aggregates its clauses and also reads its negation. RLAF stacks 10 such layers, so information travels 10 hops.*

Here is the layer in PyTorch, from `src/model/modules.py` (`GNNLayer.forward`). The aggregation is a sparse matrix product with `reduce="mean"`:

```python
def forward(self, h_lit, h_cls, data):
    cls_adj, lit_adj = cached_adjacency(data)          # sparse clause×literal adjacency and its transpose

    # half-step 1: literal -> clause
    z_cls = torch.cat([h_cls, aggregate(cls_adj, h_lit, self.aggr)], dim=1)       # [own ‖ mean of literals]
    h_cls = self.cls_norm(h_cls + self.cls_up(z_cls))                              # residual MLP + LayerNorm

    # half-step 2: clause -> literal, plus the negated literal
    z_lit = torch.cat([h_lit, flip_lit_emb(h_lit), aggregate(lit_adj, h_cls, self.aggr)], dim=1)
    h_lit = self.lit_norm(h_lit + self.lit_up(z_lit))
    return h_lit, h_cls
```

After 10 layers, an output MLP reads each variable's pair (h_¬x, h_x) and outputs its weight.

### 1-WL: what message passing can and cannot tell apart

How much can such a network tell apart? The classic yardstick is the **1-dimensional Weisfeiler–Leman test (1-WL)** [10], or *colour refinement*. Start with every node coloured by its type. Each round, a node's new colour is a hash of (its colour, the **multiset** of its neighbours' colours). Stop when no colour class splits. Xu et al. [11] and Morris et al. [12] proved that **no message-passing GNN can separate two nodes that 1-WL colours the same**. So two variables with the same 1-WL colour *must* get the same weight from RLAF's GNN, whatever it learns.

![1-WL refinement](figures/fig04_wl_refinement.gif)
*Figure 5. 1-WL on a small formula. Colours split round by round until they are stable (round 3). x1 and x2 stay tied for a good reason: swapping them leaves the formula unchanged, so no model that ignores variable names should separate them. The static version of the figure adds a control row: a mean aggregator **without** degree features never splits anything.*

Our implementation mirrors RLAF's update order exactly (from `tools/wl_refine.py`):

```python
while True:
    # clauses refine from their literals' colours, then literals from (own, negation, new clause colours)
    cls_col, new_cls = relabel((cls_col[j], neighbours([lit_col[i] for i in lits], mode))
                               for j, lits in enumerate(g.cls_lits))
    lit_col, new_lit = relabel((lit_col[i], lit_col[i ^ 1], neighbours([cls_col[j] for j in cls], mode))
                               for i, cls in enumerate(g.lit_cls))
    if new_lit == n_lit and new_cls == n_cls:   # no class split: stable
        break
    n_lit, n_cls = new_lit, new_cls
```

`neighbours(..., mode="wl")` returns the multiset of colours. With `mode="mean"` it returns their *proportions*, which is what a mean aggregator sees.

### Mean vs sum: a small comparison

1-WL uses multisets, but RLAF's GNN uses a mean, which only sees proportions:

![Mean vs sum](figures/fig05_mean_vs_sum.png)
*Figure 6. Mean aggregation loses the neighbour count; sum aggregation (GIN) keeps it. If the node's own features already contain its degree, the mean can recover the count.*

| | mean aggregation (RLAF) | sum aggregation (GIN [11]) |
|---|---|---|
| sees | proportions of neighbour colours | the full multiset |
| as strong as 1-WL? | not in general | yes, with injective MLPs |
| on RLAF's inputs (log-degree features) | **yes**: degree + proportions = multiset | yes |

### Our finding: on HiTag2, 1-WL already separates every variable that matters

We ran 1-WL on 310 real instances:

- **24–33% of variables share a colour class with another variable.** That sounds like lost information, **but every tied variable is irrelevant to branching**: it occurs in no clause, or only in a unit clause (a fact fixed before any decision). Among variables in a non-unit clause, **0% are tied, on every instance.**
- **The ties are real symmetries.** On 10 instances the 1-WL classes equal the exact automorphism orbits computed with nauty [27], so *no* symmetry-respecting model could separate them.
- **RLAF's mean GNN reaches the same partition** on all 310 instances in 2–3 rounds, thanks to its degree features. Without them, every variable is tied.

![WL diagnostic](figures/fig10_wl_diagnostic.png)
*Figure 7. Share of variables that share a colour class, on the full val22 and test20 sets. (These are upper bounds on what a trained GNN separates. Whether its MLPs actually decode the degree through 10 layers depends on training.)*

**The prediction.** On this data, a "more expressive than 1-WL" GNN cannot tell apart any variable the solver branches on. If GIN, a transformer or random features help, it must come from inductive bias, optimisation or long-range information flow, not from seeing more. So we are measuring which architecture *learns* the useful ranking best, not which one *can represent* it.

---

## 6. Five architectures, one task

All five models get the same graph data, labels, training budget and evaluation. Each one tests a single idea.

| # | model | idea tested | expressive power on our data |
|---|---|---|---|
| 1 | RLAF's mean MPNN [5, 8] | baseline | = 1-WL (via degree features) |
| 2 | GIN [11] | injective sum aggregation | = 1-WL |
| 3 | GPS + Laplacian PE [14] | global attention + positional encodings | beyond 1-WL in general; no extra variable to separate here |
| 4 | XOR-aware heterogeneous graph | a better *graph*, same kind of model | different graph, so a different question |
| 5 | random node features (RNI) [17, 18] | symmetry breaking | beyond 1-WL; the only ties left are true symmetries |

### Model 2: GIN, sum instead of mean

The **Graph Isomorphism Network** [11] adds the node's own vector, scaled by a learned (1 + ε), to the **sum** of its neighbours, then applies an MLP. It is exactly as strong as 1-WL, the most a message-passing GNN can be. Our GIN layer keeps the rest of RLAF's layer:

```python
# GINLayer.forward (src/model/modules.py); eps_cls and eps_lit are learnable scalars, initialised at 0
z_cls = (1 + self.eps_cls) * h_cls + torch_sparse.matmul(cls_adj, h_lit, reduce="sum")
h_cls = self.cls_norm(h_cls + self.cls_up(z_cls))

z_lit = (1 + self.eps_lit) * h_lit + torch_sparse.matmul(lit_adj, h_cls, reduce="sum")
z_lit = torch.cat([z_lit, flip_lit_emb(h_lit)], dim=1)       # the negation stays a separate input
h_lit = self.lit_norm(h_lit + self.lit_up(z_lit))
```

| | mean layer (RLAF) | GIN layer |
|---|---|---|
| clause update | MLP([h_c ‖ mean of literals]) | MLP((1+ε)·h_c + sum of literals) |
| literal update | MLP([h_ℓ ‖ h_¬ℓ ‖ mean of clauses]) | MLP([(1+ε)·h_ℓ + sum of clauses ‖ h_¬ℓ]) |
| parameters (d = 256, 10 layers) | 5.00 M | 3.69 M |

GIN has *fewer* parameters: summing the node's own vector in, instead of concatenating it, shrinks each MLP's input.

### Model 3: a graph transformer (GPS) with Laplacian positional encodings

Message passing is **local**: L layers reach L hops. A cipher repeats the same round many times, so related variables can be far apart in the graph. **GPS** [14] adds global attention: each layer runs a local message-passing step and an all-pairs attention step in parallel, and adds them.

![GPS](figures/fig07_gps_block.png)
*Figure 8. One GPS layer (after Rampášek et al. [14]; redrawn).*

Attention treats the nodes as a set, so it needs a **positional encoding (PE)** to know where each node sits. The standard choice is the **Laplacian PE** [15]: each node gets its entries in the first k eigenvectors of the graph Laplacian, the graph's analogue of sine waves, as extra features.

![Laplacian PE](figures/fig08_laplacian_pe.png)
*Figure 9. Two Laplacian eigenvectors on a small literal–clause graph. Nearby nodes get similar values. An eigenvector's sign is arbitrary (v and −v are equally valid), so training randomly flips signs, or uses a sign-invariant network such as SignNet [16].*

| | message passing | transformer attention |
|---|---|---|
| who talks to whom | graph neighbours only | every node to every node |
| knows graph positions? | yes, through the edges | only through a positional encoding |
| cost per layer | O(edges) | O(nodes²) for full attention |

In PyG, both pieces exist off the shelf:

```python
import torch_geometric.transforms as T
from torch_geometric.nn import GPSConv, GINConv

# [[SKETCH: replace with the final model code once built. Confirm whether attention runs over all ~9.5K
#   nodes or only literal nodes, and how the bipartite LCG is made homogeneous.]]
pe_transform = T.AddLaplacianEigenvectorPE(k=8, attr_name="pe")   # adds data.pe: [num_nodes, 8]

class GPSLayer(torch.nn.Module):
    def __init__(self, d):
        super().__init__()
        local = GINConv(torch.nn.Sequential(torch.nn.Linear(d, d), torch.nn.SiLU(), torch.nn.Linear(d, d)))
        self.conv = GPSConv(d, local, heads=4)   # local MPNN + multi-head attention, summed, then an MLP

    def forward(self, h, edge_index, batch):
        return self.conv(h, edge_index, batch=batch)
```

### Model 4: change the graph, not the model (XOR-aware heterogeneous graph)

76% of the clauses belong to XORs, and a 7-variable XOR becomes 64 clause nodes. Instead of spelling the parity out clause by clause, the XOR-aware graph gives each XOR one node of a new type:

![XOR graph](figures/fig09_xor_graph.png)
*Figure 10. One 3-variable XOR as CNF clauses (left) and as a single XOR node (right). [[CONFIRM: final graph design: do XOR nodes replace their clauses or sit alongside them, and do they link to literal nodes or to variable nodes?]]*

| | CNF literal–clause graph | XOR-aware graph |
|---|---|---|
| node types | literal, clause | literal, clause, **XOR** |
| a 7-variable XOR | 64 clause nodes, 448 edges | 1 XOR node, 7 edges |
| what the solver receives | the CNF | **still the same CNF**: only the GNN sees the richer graph |
| graph size per instance | [[RESULT PENDING: mean nodes/edges, LCG]] | [[RESULT PENDING: mean nodes/edges, XOR-aware]] |

A graph with several node and edge types is a **heterogeneous graph** [19]. PyG's `HeteroConv` runs a separate message-passing function per edge type and sums the results at each node:

```python
from torch_geometric.nn import HeteroConv, SAGEConv

# [[SKETCH: replace with the final layer once built]]
conv = HeteroConv({
    ("lit", "in", "cls"): SAGEConv((-1, -1), d),
    ("cls", "has", "lit"): SAGEConv((-1, -1), d),
    ("lit", "in", "xor"): SAGEConv((-1, -1), d),
    ("xor", "has", "lit"): SAGEConv((-1, -1), d),
}, aggr="sum")
h_dict = conv(h_dict, data.edge_index_dict)     # h_dict = {"lit": ..., "cls": ..., "xor": ...}
```

SAT4CryptoBench [20] found that graphs which keep XOR structure learn cryptographic features better than plain CNF graphs. The fair practical bar is CryptoMiniSat, which already reasons over XORs natively [3].

### Model 5 (stretch): random node features

The textbook way past 1-WL is to give every node a few random numbers as extra input [17, 18], so that tied nodes almost surely differ:

![1-WL limit](figures/fig06_wl_limit.png)
*Figure 11. A graph pair that 1-WL cannot tell apart.*

```python
x_lit = torch.cat([x_lit, torch.randn(x_lit.size(0), 8)], dim=-1)   # fresh noise every forward pass
```

Section 5 predicts that on HiTag2, where the only ties left are true symmetries, this can only add noise. [[RESULT PENDING: RNI run, or state that it was cut for time]]

---

## 7. Training: supervised UNSAT-core labels (and RL as an option)

RLAF's reinforcement learning makes 4,000 solver calls per iteration for 2,000 iterations; the paper reports 24–48 hours on one H100 GPU with 48 CPU cores [5]. With about $50 of cloud credit, our main track is a **supervised** proxy task that needs no solver calls during training.

**The label: is this variable in the UNSAT core?** An *UNSAT core* is a subset of the clauses that is already unsatisfiable on its own. Branching on core variables first gives short refutations [21], and RLAF's high-weight variables are mostly core variables [5]. For each training instance we compute a core once:

1. CaDiCaL [22] solves the instance and writes a DRAT proof of unsatisfiability.
2. drat-trim [23] checks the proof and outputs the clauses the proof actually used: a core.
3. A variable is labelled 1 if it occurs in a core clause, else 0.

This makes the task **node classification** with binary cross-entropy. From RLAF's `train_supervised.py`:

```python
y_pred = model(data).flatten()              # one logit per variable
target = data["lit"].target                 # 1 = variable occurs in the UNSAT core
loss = F.binary_cross_entropy_with_logits(y_pred, target)
```

The labels are informative, not all-ones. On average 38% of variables are in the core (std 5%) on CRYPTO(22), and 44% on the harder CRYPTO(20). Labelling all 4,300 instances took under a minute on a laptop. We drop 4 degenerate training instances whose core has 6 or fewer variables.

**How good can a core predictor get?** Before training anything, we handed Glucose the *true* core labels as weights. On 100 CRYPTO(20) instances, the median number of decisions drops to 0.16× plain Glucose, against 0.23× for random weights; the perfect labels win on 95 of 100 instances. Pushing the core variables *last* instead raises it to 0.56×, so the signal is real. One detail matters: with ties broken by variable index, even perfect labels only reach 0.30×. Our conversion therefore breaks ties at random. The 0.16× is the ceiling for every architecture we compare; RLAF's RL policy goes below it (0.07× in the paper [5]), which is why RL is the stronger final method.

[[REVIEW: numbers from logs/oracle_core_test20.csv (3 seeds, median per-instance ratio); approved by Lily?]]

**From probabilities to weights.** At test time, w(x) = 1 + α·p_core(x), as in RLAF's supervised baseline [5]. Since only the ranking matters, α sets how strongly the solver follows it; we tune α per model on validation instances (solver calls only). [[RESULT PENDING: chosen α per model]]

| | supervised core labels (our main track) | RL reward (RLAF) |
|---|---|---|
| signal | "is x in the core?", per variable | −(decisions), one number per run |
| cost to get it | one CaDiCaL + drat-trim run per instance, once | 40 solver runs per formula, every iteration |
| what it optimises | a proxy (core membership) | the real objective (solver cost) |
| known result on CRYPTO | weaker than RL in the RLAF paper [5] | 0.07× decisions on CRYPTO(20) [5] |
| good for comparing architectures? | yes: cheap, low variance, same target for all models | yes, but expensive and noisy |

As a final method, core supervision is weaker: RLAF's RL policy beat a core-trained GNN on CRYPTO [5]. But our question is *relative*: which architecture learns this structure best under the same objective. [[OPTIONAL: if a cut-down GRPO run is done for the best architecture, add a sentence and a row in Table 2.]]

**Training setup.** [[RESULT PENDING: final hyperparameters: hidden size, layers, optimiser, learning rate, epochs, batch size, GPU, wall time per model]]. Every model is trained with 3 seeds.

---

## 8. Results

We score each model twice: how well it predicts the core (a machine-learning metric), and how much it speeds up the solver (the metric that matters to an auditor).

### Score 1: does the model find the core?

[[RESULT PENDING: Table 1: AUROC and average precision per model on held-out CRYPTO(22) / CRYPTO(20) instances, mean ± std over 3 seeds. Columns: model, params, AUROC, AP, training time.]]

![Core prediction](figures/fig12_core_auroc_ap.png)
*Figure 12. Core prediction per model; dots are training seeds. [[RESULT PENDING: generated by `make_results_figures.py` from `figures/data/core_metrics.csv`]]*

AUROC asks: if we pick one core and one non-core variable at random, how often does the model rank the core variable higher? 0.5 is chance. Average precision focuses on the top of the ranking, which is what the solver's branching order uses. [[RESULT PENDING: 2–3 sentences on the ordering of models and whether the gaps exceed seed-to-seed spread.]]

### Score 2: does it make the solver faster?

[[RESULT PENDING: Table 2: median decision ratio vs plain Glucose on 100 × CRYPTO(20) × 5 solver seeds for: plain Glucose, -rnd-init, random weights, each model (best α), and CryptoMiniSat (wall time only). Add wall time including the GNN forward pass.]]

![Solver ratio](figures/fig13_solver_ratio.png)
*Figure 13. Decisions relative to plain Glucose. Blue: no-learning baselines; orange: our models. [[RESULT PENDING: generated by `make_results_figures.py` from `figures/data/solver_eval.csv`]]*

[[RESULT PENDING: 2–3 sentences. Key comparisons: each model vs random weights (the real bar), GIN vs mean (the 1-WL prediction), XOR-hetero vs CryptoMiniSat. Note that the GNN forward pass (~0.25 s on a laptop CPU, ~0.1 s on an H100 per RLAF) is larger than the solver time at this size.]]

### Does a better core predictor make a better guide?

[[RESULT PENDING: scatter or short table, AUROC vs decision ratio across models and seeds. Insight either way: if they correlate, core prediction is a useful cheap proxy for architecture search; if not, the core label misses what makes a good branching order, which is consistent with RL beating core supervision in RLAF.]]

---

## 9. Takeaways

1. **Check the baseline before the model.** On HiTag2, plain Glucose's default variable order is unusually bad: a random order alone cuts decisions about 4×. A learned guide should be judged against random weights and `-rnd-init`, and we report both.
2. **Only the ranking matters.** On these all-UNSAT instances, polarity does nothing and tiny weight differences (0.986–0.988) carry the whole effect. Guiding the solver is a *ranking* problem, which is why a ranking metric like AP is the right ML score.
3. **Run 1-WL before buying expressivity.** A colour-refinement script that takes 14 seconds for 310 instances showed that on this data 1-WL already separates every variable the solver can branch on, and the only ties left are true symmetries. "More expressive than 1-WL" therefore cannot be why an architecture wins here. This check transfers to any GNN-for-SAT project and costs almost nothing.
4. [[RESULT PENDING: the architecture takeaway. Two drafts to choose from:
   (a) *If a model beats the mean MPNN:* "The win came from [inductive bias / long-range attention / the XOR graph], not from expressivity, exactly as the 1-WL check predicted. For cipher instances, changing the graph was worth more than changing the layer."
   (b) *If none clearly beats it:* "All architectures land within seed noise of each other, as the 1-WL check suggested. The leverage is in the training signal (RL vs core labels) and the graph, not in the message-passing layer."]]
5. **Limitations.** We trained on a supervised proxy, not RLAF's RL objective. We used one cipher and one instance family, and 3 training seeds. Solver timing depends on the machine, so decisions are our primary metric. [[RESULT PENDING: add any limitation the results expose.]]

**What's next.** Transfer to harder instances (CRYPTO(15), CRYPTO(10)), where RLAF's gain shrinks from 0.07× to 0.40× decisions [5]. Transfer to an unseen cipher (SAT4CryptoBench's Simon instances [20]). And GNN guidance inside CryptoMiniSat itself, combining learned branching with native XOR reasoning.

---

## Acknowledgements

This project builds directly on RLAF by Jan Tönshoff and Martin Grohe [5] (code under the MIT licence), which provided the solver interface, the graph construction, the baseline GNN and the supervised-training path. Instances were generated with Grain of Salt [4]. Thanks to the CS224W teaching staff.

All figures were made by the author for this post. Figure 8 is redrawn after the GPS paper [14].

## References

[1] R. Verdult, F. D. Garcia, J. Balasch. Gone in 360 seconds: Hijacking with Hitag2. USENIX Security, 2012.
[2] N. T. Courtois, S. O'Neil, J.-J. Quisquater. Practical algebraic attacks on the Hitag2 stream cipher. ISC, 2009.
[3] M. Soos, K. Nohl, C. Castelluccia. Extending SAT solvers to cryptographic problems. SAT, 2009.
[4] M. Soos. Grain of Salt: An automated way to test stream ciphers through SAT solvers. Tools'10 Workshop, 2010.
[5] J. Tönshoff, M. Grohe. Learning from algorithm feedback: One-shot SAT solver guidance with GNNs. ICLR, 2026. arXiv:2505.16053.
[6] G. Audemard, L. Simon. Predicting learnt clauses quality in modern SAT solvers. IJCAI, 2009.
[7] M. W. Moskewicz, C. F. Madigan, Y. Zhao, L. Zhang, S. Malik. Chaff: Engineering an efficient SAT solver. DAC, 2001.
[8] D. Selsam, M. Lamm, B. Bünz, P. Liang, L. de Moura, D. L. Dill. Learning a SAT solver from single-bit supervision. ICLR, 2019.
[9] J. Gilmer, S. S. Schoenholz, P. F. Riley, O. Vinyals, G. E. Dahl. Neural message passing for quantum chemistry. ICML, 2017.
[10] B. Weisfeiler, A. Leman. The reduction of a graph to canonical form and the algebra which appears therein. NTI Series 2, 1968.
[11] K. Xu, W. Hu, J. Leskovec, S. Jegelka. How powerful are graph neural networks? ICLR, 2019.
[12] C. Morris, M. Ritzert, M. Fey, W. L. Hamilton, J. E. Lenssen, G. Rattan, M. Grohe. Weisfeiler and Leman go neural: Higher-order graph neural networks. AAAI, 2019.
[13] S. Peltonen, R. Wattenhofer. On the expressive power of GNNs for Boolean satisfiability. arXiv:2602.08745, 2026.
[14] L. Rampášek, M. Galkin, V. P. Dwivedi, A. T. Luu, G. Wolf, D. Beaini. Recipe for a general, powerful, scalable graph transformer. NeurIPS, 2022.
[15] V. P. Dwivedi, C. K. Joshi, A. T. Luu, T. Laurent, Y. Bengio, X. Bresson. Benchmarking graph neural networks. JMLR, 2023.
[16] D. Lim, J. Robinson, L. Zhao, T. Smidt, S. Sra, H. Maron, S. Jegelka. Sign and basis invariant networks for spectral graph representation learning. ICLR, 2023.
[17] R. Abboud, İ. İ. Ceylan, M. Grohe, T. Lukasiewicz. The surprising power of graph neural networks with random node initialization. IJCAI, 2021.
[18] R. Sato, M. Yamada, H. Kashima. Random features strengthen graph neural networks. SDM, 2021.
[19] M. Schlichtkrull, T. N. Kipf, P. Bloem, R. van den Berg, I. Titov, M. Welling. Modeling relational data with graph convolutional networks. ESWC, 2018.
[20] X. Zheng, X. Song, B. Qiu, Y. Li, Z. Gui, J. Yan. Bridging crypto with ML-based solvers: The SAT formulation and benchmarks. NeurIPS Datasets and Benchmarks, 2025.
[21] D. Selsam, N. Bjørner. Guiding high-performance SAT solvers with unsat-core predictions. SAT, 2019.
[22] A. Biere, T. Faller, K. Fazekas, M. Fleury, N. Froleyks, F. Pollitt. CaDiCaL 2.0. CAV, 2024.
[23] N. Wetzler, M. J. H. Heule, W. A. Hunt Jr. DRAT-trim: Efficient checking and trimming using expressive clausal proofs. SAT, 2014.
[24] Z. Shao et al. DeepSeekMath: Pushing the limits of mathematical reasoning in open language models. arXiv:2402.03300, 2024.
[25] M. Fey, J. E. Lenssen. Fast graph representation learning with PyTorch Geometric. ICLR Workshop RLGM, 2019.
[26] W. Wang, Y. Hu, M. Tiwari, S. Khurshid, K. McMillan, R. Miikkulainen. NeuroBack: Improving CDCL SAT solving using graph neural networks. ICLR, 2024.
[27] B. D. McKay, A. Piperno. Practical graph isomorphism, II. Journal of Symbolic Computation, 2014.
[28] M. Soos. CryptoMiniSat 5. https://github.com/msoos/cryptominisat
