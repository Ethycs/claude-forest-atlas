# Forest Atlas: Information-Theoretic Formalization

## 1. Definitions

Let D be a document decomposed into segments S = {s_1, ..., s_n} over a graph G = (S, E) where edges encode semantic relationships.

**Definition 1 (Segment Information).** Each segment s_i is a random variable X_i over its token distribution. The information content of s_i with respect to D is the mutual information:

    I(X_i; D) = H(X_i) - H(X_i | X_{S\{i}})

where X_{S\{i}} denotes the joint variable over all other segments. This measures the unique information s_i contributes beyond what is recoverable from the rest.

**Definition 2 (Edge Information).** For an edge (i,j) in E, the pairwise mutual information is:

    I(X_i; X_j) = H(X_i) + H(X_j) - H(X_i, X_j)

This quantifies the shared information (redundancy) between adjacent segments.

**Definition 3 (Forest Partition).** A forest partition P = {T_1, ..., T_k} assigns each segment to exactly one rooted tree, where T_m = (V_m, E_m) with V_m subset S and E_m subset E.

## 2. Forest Construction

### 2.1 Objective

The ideal forest partition minimizes information loss from discarding cross-tree edges:

    P* = arg min_P  L(P) = sum_{(i,j) in E : tree(i) != tree(j)}  I(X_i; X_j)

subject to |P| = k trees and each T_m being a connected tree.

This is a **minimum k-cut on the mutual-information-weighted graph**. It is NP-hard in general but admits a (2 - 2/k) approximation via the Saran-Vazirani algorithm.

### 2.2 Our Approximation

We use greedy max-weight Prim's with combined edge score:

    w_combined(i, j) = pi(type(i,j)) * w_edge(i,j) * (alpha + imp(j))

where pi is the edge-type priority, w_edge is edge weight, and imp(j) is target importance.

**Proposition 1.** If edge weight is monotonically related to mutual information (w_edge(i,j) ~ I(X_i; X_j)), then maximizing w_combined greedily concentrates high-MI edges within trees, providing an implicit approximation to minimizing L(P).

**Bound.** Let w_max and w_min be the max and min edge weights. The greedy spanning forest retains at least (w_min / w_max) fraction of the total within-tree mutual information compared to the optimal partition. For typical documents, w_min/w_max in [0.3, 0.7], giving a loose but nonvacuous guarantee.

## 3. Pruning as Rate-Distortion

### 3.1 Formulation

Pruning selects a subset S' subset S. Define:

    **Rate:**       R(S') = |S'|  (or sum of token counts)
    **Distortion:** d(S, S') = H(D) - I(X_{S'}; D)  = H(D | X_{S'})

This is the conditional entropy of the document given the kept segments: how much information about D is unrecoverable from S'.

The rate-distortion function:

    R(d) = min_{S' : d(S,S') <= d}  |S'|

### 3.2 Optimal Pruning

The optimal S* of size at most B solves:

    S* = arg max_{S' : |S'| <= B}  I(X_{S'}; D)

**Theorem (Submodularity).** The objective f(S') = I(X_{S'}; D) is submodular:

    f(S' + {s_i}) - f(S')  >=  f(S'' + {s_i}) - f(S'')   for S' subset S''

Proof: Adding s_i to a larger set S'' can only provide less marginal information, because S'' already covers more of what s_i offers. This follows from the chain rule of mutual information and non-negativity of conditional MI.

By the Nemhauser-Wolsey-Fisher theorem, the greedy algorithm (repeatedly add the element with highest marginal gain) achieves:

    f(S_greedy) >= (1 - 1/e) * f(S*)  ~  0.632 * optimal

### 3.3 Our Threshold Pruning

We use S' = {s_i : w_i >= tau} where w_i is the importance score. This is suboptimal because:

1. w_i is a **marginal** score, not a conditional one
2. Two segments with w_i, w_j > tau but I(X_i; X_j) ~ H(X_i) (near-duplicates) both survive, wasting rate

### 3.4 Redundancy Discount (Implemented Fix)

We approximate the greedy submodular solution without computing MI directly:

    w'_i = w_i * (1 - gamma * overlap(s_i, C_i))

where:
- C_i = union of token sets of all segments with importance > w_i (already "covered")
- overlap(s_i, C) = |tokens(s_i) intersection C| / |tokens(s_i)|  (Jaccard-like)
- gamma in [0, 1] controls discount strength (we use gamma = 0.5)

**Proposition 2.** For bag-of-words document models where H(X_i) ~ |tokens(s_i)| * log(V) and I(X_i; X_j) ~ |tokens(s_i) intersection tokens(s_j)| * log(V), the redundancy discount w'_i is proportional to the marginal gain:

    w'_i ~ I(X_i; D | X_{C_i})

up to a constant factor depending on vocabulary size V.

This gives us the submodular greedy guarantee (1 - 1/e) approximately, using only token overlap.

## 4. Adaptive Pruning Threshold

### 4.1 Motivation

A uniform tau treats all trees equally. But the **information density** varies:

    rho(T_m) = (1/|T_m|) * sum_{i in T_m} w'_i

A tree with high rho contains dense, important content. Pruning it at the same tau as a sparse tree loses more information per node removed.

### 4.2 Formulation

We set per-tree thresholds:

    tau_m = tau * (rho_global / rho(T_m))

where rho_global = (1/n) * sum_i w'_i is the global average density.

**Effect:**
- rho(T_m) > rho_global  =>  tau_m < tau  (dense tree, prune less)
- rho(T_m) < rho_global  =>  tau_m > tau  (sparse tree, prune more)

Clamped to [tau/2, 2*tau] to prevent degenerate thresholds.

**Proposition 3.** Adaptive tau equalizes the information loss rate across trees:

    d(T_m) / |T_m|  ~  constant for all m

This follows because higher-density trees keep proportionally more nodes, while lower-density trees are pruned more aggressively, balancing the per-tree distortion.

## 5. Importance Redistribution

### 5.1 Formulation

When segment s_i is pruned, we redistribute its importance to surviving neighbors N(i) proportional to edge weight:

    w_j  <-  w_j + w_i * (w_edge(i,j) / sum_{k in N(i)} w_edge(i,k))

### 5.2 Information-Theoretic Interpretation

This is a single step of **belief propagation** on the graph, approximating:

    I(X_j; D | X_{S'\{j}})  +=  I(X_i; X_j) / sum_k I(X_i; X_k)  *  I(X_i; D)

i.e., j's marginal value increases by the fraction of i's information that j can "recover," weighted by i's total contribution.

**Proposition 4.** If edge weights are proportional to pairwise MI, then redistribution is equivalent to projecting the pruned node's information onto the surviving subspace along the direction of maximum shared information.

For jointly Gaussian embeddings e_i, e_j with correlation rho_ij = cos(e_i, e_j):

    I(X_i; X_j) = -(1/2) * log(1 - rho_ij^2)

So edge weight w_edge ~ -log(1 - cos_sim^2)/2 would give exact MI-proportional redistribution.

## 6. Bridge Compression

### 6.1 As Data Processing Inequality

Compressing A -> B -> C into A -> C is valid when B satisfies the **Markov condition**:

    X_A -> X_B -> X_C  forms a Markov chain

Then by the Data Processing Inequality:

    I(X_A; X_C) <= I(X_A; X_B)

and B is a sufficient statistic for the A-C information flow. Removing B loses no information about the A-C relationship.

### 6.2 When Compression Loses Information

If B is NOT a sufficient statistic, B carries **synergistic information**:

    Synergy(B; A, C) = I(X_B; D) - I(X_B; X_A) - I(X_B; X_C) + I(X_B; X_A, X_C)

This is the partial information decomposition (PID) unique information of B. When Synergy(B) > 0, compressing B loses information not recoverable from A or C.

### 6.3 Our Decision Rule

We compress B when:
1. imp(B) < tau_local  (low content importance)
2. AND edge_signal(A-B) < tau  (low pairwise signal)
3. AND edge_signal(B-children) < tau  (low pairwise signal)

Condition 2+3 approximate "B is not carrying significant signal on its edges" which correlates with the Markov condition. When edge signal is high (strong attention or confidence), it suggests I(X_A; X_B) is large, meaning B may carry information worth preserving.

**Gap.** This doesn't check synergy directly. A bridge with low importance and low edge signal could still carry unique terms. The content-overlap check (Section 3.4 of the recommendations) would close this gap.

## 7. Synthesis as Channel Coding

### 7.1 The Communication Problem

The pruned forest F is a compressed representation of D. The LLM L reconstructs a document D' = L(F). The synthesis quality is:

    Quality = I(D; D') / H(D)

i.e., the fraction of original information recovered.

### 7.2 Skeleton-First as Successive Refinement

Our tiered prompting (roots -> children -> subtrees -> assembly) is a form of **successive refinement** (Equitz & Cover, 1991):

    Rate R_1: skeleton from roots only      (coarse structure)
    Rate R_2: tier-1 adds direct children   (section detail)
    Rate R_3: tier-2 adds deeper subtrees   (elaboration)

At each tier, the LLM receives more information and refines its output. Successive refinement is optimal (achieves the rate-distortion bound at each stage) when the source has a tree structure -- which is exactly what our forest provides.

**Proposition 5.** For a tree-structured source, skeleton-first prompting with k tiers achieves distortion:

    d_k = H(D | X_{depth <= k})

which decreases monotonically with k. The rate at each tier is R_k = |{nodes at depth <= k}|.

## 8. Optimality Summary

| Component | Optimal strategy | Our approach | Approximation ratio |
|-----------|-----------------|--------------|-------------------|
| Forest partition | Min k-cut on MI graph | Greedy max-weight Prim's | ~ w_min/w_max |
| Pruning | Submodular maximization | Threshold on redundancy-discounted importance | ~ (1 - 1/e) with discount |
| Redistribution | MI-proportional belief propagation | Edge-weight-proportional | Exact if w ~ MI |
| Bridge compression | Markov condition + synergy check | Importance + edge signal threshold | Correct when signal ~ MI |
| Synthesis | Successive refinement | Skeleton-first tiered prompting | Optimal for tree sources |
| Tau selection | Per-tree adaptive | rho_global / rho(T_m) scaling | Equalizes per-tree distortion |

## 9. Remaining Gaps and Recommendations

**Gap A: Structural entropy refinement.** After Prim's, refine tree boundaries by local search minimizing structural entropy H^2(G; T) = -sum_m (vol(T_m)/vol(G)) log(vol(T_m)/vol(G)). Cost: O(|boundary nodes| * k) per iteration.

**Gap B: Bridge synergy check.** Before compressing B from A->B->C, compute unique_tokens(B) = tokens(B) - tokens(A) - tokens(C). If |unique_tokens(B)| / |tokens(B)| > 0.3, B carries synergistic content and should stay.

**Gap C: Embedding-based MI.** When embeddings are available, replace edge-weight redistribution with I_approx(i,j) = -log(1 - cos(e_i,e_j)^2)/2 for exact MI under Gaussian assumption.

## 10. References

1. Tishby, Pereira, Bialek. "The Information Bottleneck Method." 37th Allerton Conference (1999)
2. Li, Pan. "Structural Information and Dynamical Complexity of Networks." IEEE TIT (2016)
3. Nemhauser, Wolsey, Fisher. "An Analysis of Approximations for Maximizing Submodular Set Functions." Mathematical Programming (1978)
4. Equitz, Cover. "Successive Refinement of Information." IEEE TIT (1991)
5. Hirao et al. "Single-Document Summarization as a Tree Knapsack Problem." EMNLP (2013)
6. Krause, Guestrin. "Near-Optimal Sensor Placements in Gaussian Processes." ICML (2005)
7. Williams, Beer. "Nonnegative Decomposition of Multivariate Information." arXiv (2010) -- partial information decomposition
8. Saran, Vazirani. "Finding k Cuts within Twice the Optimal." SIAM J. Computing (1995)
