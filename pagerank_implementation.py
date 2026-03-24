"""
PageRank Implementation - Full Assignment Solution
Includes: Closed-form derivation, iterative power method, dataset evaluation,
         p-sensitivity analysis, and AI web crawling heuristic.

Author: Assignment 2 Submission
"""

import numpy as np
import scipy.sparse as sp
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os
import time
import urllib.request
import gzip
from collections import defaultdict

# ─────────────────────────────────────────────────────────────────────────────
# 1.  CLOSED-FORM PAGERANK
# ─────────────────────────────────────────────────────────────────────────────

def pagerank_closed_form(M, p):
    """
    Closed-form PageRank.

    The Google matrix is  G = (1-p)*M  +  p*(1/n)*ones(n,n)
    PageRank satisfies     r = G @ r    with  sum(r) = 1.

    Rearranging:
        r - (1-p)*M @ r  =  (p/n) * 1_vec
        [I - (1-p)*M] @ r  =  (p/n) * 1_vec
        r  =  (p/n) * inv[I - (1-p)*M] @ 1_vec

    Parameters
    ----------
    M : ndarray, shape (n, n)  – column-stochastic link matrix (dangling handled)
    p : float in (0,1]          – teleportation probability
    Returns
    -------
    r : ndarray, shape (n,)     – PageRank vector (sums to 1)
    """
    n = M.shape[0]
    A = np.eye(n) - (1 - p) * M
    ones = np.ones(n)
    r = (p / n) * np.linalg.solve(A, ones)
    r /= r.sum()                         # Normalize to be safe
    return r


def pagerank_power_method(M, p, tol=1e-10, max_iter=1000):
    """
    Iterative power-method PageRank.

    r^{(k+1)} = (1-p) * M @ r^{(k)}  +  p/n * 1_vec
    """
    n = M.shape[0]
    r = np.ones(n) / n
    teleport = np.ones(n) / n
    for it in range(max_iter):
        r_new = (1 - p) * (M @ r) + p * teleport
        err = np.linalg.norm(r_new - r, 1)
        r = r_new
        if err < tol:
            return r, it + 1
    return r, max_iter


# ─────────────────────────────────────────────────────────────────────────────
# 2.  GRAPH CONSTRUCTION UTILITIES
# ─────────────────────────────────────────────────────────────────────────────

def build_column_stochastic(edges, n):
    """
    Build a column-stochastic matrix M from a list of (src, dst) edges.
    Dangling nodes (no out-links) are given a uniform distribution.
    """
    out_degree = defaultdict(int)
    for src, dst in edges:
        out_degree[src] += 1

    rows, cols, data = [], [], []
    for src, dst in edges:
        cols.append(src)
        rows.append(dst)
        data.append(1.0 / out_degree[src])

    M = sp.csc_matrix((data, (rows, cols)), shape=(n, n))

    # Handle dangling nodes (columns of all zeros)
    dangling = np.array(M.sum(axis=0)).flatten() == 0
    dangling_col = np.ones(n) / n
    for j in range(n):
        if dangling[j]:
            M = M + sp.csc_matrix(
                (dangling_col, (np.arange(n), np.full(n, j, dtype=int))),
                shape=(n, n)
            )
    return M


def build_column_stochastic_dense(edges, n):
    M = build_column_stochastic(edges, n)
    return M.toarray()


# ─────────────────────────────────────────────────────────────────────────────
# 3.  SMALL ILLUSTRATIVE EXAMPLES
# ─────────────────────────────────────────────────────────────────────────────

def example_small_graph():
    """
    4-node example: A→B, A→C, B→C, C→A, D→C
    D is a dangling candidate if we imagine D has no out-links, but here D→C.
    """
    n = 4
    edges = [(0,1),(0,2),(1,2),(2,0),(3,2)]   # (src, dst)
    M = build_column_stochastic_dense(edges, n)
    return M, n, ["A","B","C","D"]


def example_star_graph(n=6):
    """Hub-and-spoke: node 0 is hub, all spokes point to hub."""
    edges = [(i, 0) for i in range(1, n)]   # spokes → hub
    edges += [(0, i) for i in range(1, n)]  # hub → spokes
    M = build_column_stochastic_dense(edges, n)
    return M, n


def example_chain_graph(n=5):
    """Linear chain: 0→1→2→…→(n-1)→0"""
    edges = [(i, (i+1) % n) for i in range(n)]
    M = build_column_stochastic_dense(edges, n)
    return M, n


# ─────────────────────────────────────────────────────────────────────────────
# 4.  p-SENSITIVITY ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────

def p_sensitivity_analysis(M, labels=None, p_values=None):
    if p_values is None:
        p_values = np.linspace(0.01, 0.99, 50)
    n = M.shape[0]
    if labels is None:
        labels = [f"Node {i}" for i in range(n)]

    results = np.zeros((len(p_values), n))
    for i, p in enumerate(p_values):
        r, _ = pagerank_power_method(M, p)
        results[i] = r
    return p_values, results


# ─────────────────────────────────────────────────────────────────────────────
# 5.  LARGE-SCALE DATASET – web-Google_10k
# ─────────────────────────────────────────────────────────────────────────────

def load_edge_list(filepath):
    """Load SNAP-format edge list (skip comment lines)."""
    edges, nodes = [], set()
    with open(filepath, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            src, dst = int(parts[0]), int(parts[1])
            edges.append((src, dst))
            nodes.add(src); nodes.add(dst)
    return edges, nodes


def create_synthetic_web_graph(n=500, seed=42):
    """
    Create a synthetic web-like graph using a Barabasi-Albert preferential
    attachment model (power-law degree distribution, similar to real web).
    """
    rng = np.random.default_rng(seed)
    G = nx.barabasi_albert_graph(n, m=3, seed=seed)
    # Make directed: keep original edges, add some reverse edges
    DG = nx.DiGraph()
    for u, v in G.edges():
        DG.add_edge(u, v)
        if rng.random() < 0.3:
            DG.add_edge(v, u)
    return list(DG.edges()), n


def pagerank_sparse_power(edges, n, p=0.15, tol=1e-10, max_iter=200):
    """Efficient sparse power-method for large graphs."""
    M = build_column_stochastic(edges, n)
    r = np.ones(n) / n
    teleport = p / n
    for it in range(max_iter):
        r_new = (1 - p) * M.dot(r) + teleport
        err = np.linalg.norm(r_new - r, 1)
        r = r_new
        if err < tol:
            return r, it + 1
    return r, max_iter


def validate_closed_vs_power(edges, n_nodes, p=0.15, max_nodes_for_dense=500):
    """Compare closed-form vs power method on small/medium graphs."""
    if n_nodes > max_nodes_for_dense:
        print(f"  Graph too large ({n_nodes} nodes) for dense closed-form; using NetworkX reference.")
        r_power, iters = pagerank_sparse_power(edges, n_nodes, p)

        # NetworkX reference
        G = nx.DiGraph()
        G.add_nodes_from(range(n_nodes))
        G.add_edges_from(edges)
        nx_pr = nx.pagerank(G, alpha=1-p, max_iter=200, tol=1e-10)
        r_nx = np.array([nx_pr.get(i, 1/n_nodes) for i in range(n_nodes)])

        l1_err = np.linalg.norm(r_power - r_nx, 1)
        return r_power, r_nx, l1_err, iters, "power vs networkx"
    else:
        M = build_column_stochastic_dense(edges, n_nodes)
        r_cf = pagerank_closed_form(M, p)
        r_pm, iters = pagerank_power_method(M, p)
        l1_err = np.linalg.norm(r_cf - r_pm, 1)
        return r_cf, r_pm, l1_err, iters, "closed-form vs power"


# ─────────────────────────────────────────────────────────────────────────────
# 6.  AI WEB CRAWLING STRATEGY
# ─────────────────────────────────────────────────────────────────────────────

ROBOTS_ALLOW_PROB = 0.75   # fraction of nodes that "allow" crawling

def simulate_robots_txt(nodes, seed=99):
    """Simulate robots.txt: each URL either permits or denies GPTBot."""
    rng = np.random.default_rng(seed)
    return {node: rng.random() < ROBOTS_ALLOW_PROB for node in nodes}


def crawl_priority_score(node, pagerank_score, out_degree, robots_allowed,
                          trust_score=None):
    """
    Composite crawl-priority heuristic:

        score = PageRank(u)
                × robots_penalty(u)
                × freshness_bonus(u)
                × out_degree_bonus(u)
                × trust_score(u)

    - robots_penalty : 0 if disallowed, 1 if allowed
    - out_degree_bonus : log(1 + out_degree) (hubs link to more content)
    - trust_score : e.g., domain reputation score ∈ [0,1]
    """
    if not robots_allowed:
        return 0.0
    freshness = 1.0          # placeholder (could use HTTP Last-Modified)
    od_bonus = np.log1p(out_degree)
    ts = trust_score if trust_score is not None else 1.0
    return pagerank_score * freshness * od_bonus * ts


def top_k_crawl_urls(url_graph, pagerank_scores, k=10, trust_scores=None):
    """
    Parameters
    ----------
    url_graph    : dict  {url: [outlink_url, ...]}
    pagerank_scores : dict {url: float}
    k            : int   – number of top URLs to return
    trust_scores : dict  {url: float} optional domain trust

    Returns
    -------
    ranked : list of (url, composite_score) sorted desc
    """
    robots = simulate_robots_txt(list(url_graph.keys()))
    scored = []
    for url, outlinks in url_graph.items():
        pr = pagerank_scores.get(url, 0.0)
        od = len(outlinks)
        allowed = robots.get(url, True)
        ts = trust_scores.get(url, 1.0) if trust_scores else 1.0
        score = crawl_priority_score(url, pr, od, allowed, ts)
        scored.append((url, score, allowed))

    scored.sort(key=lambda x: x[1], reverse=True)
    return [(url, sc) for url, sc, _ in scored[:k]]


def demo_crawl_strategy():
    """Small illustrative web graph for crawling demo."""
    url_graph = {
        "arxiv.org":        ["scholar.google.com", "github.com", "wikipedia.org"],
        "wikipedia.org":    ["arxiv.org", "scholar.google.com"],
        "github.com":       ["arxiv.org", "stackoverflow.com"],
        "scholar.google.com":["arxiv.org"],
        "stackoverflow.com":["github.com", "wikipedia.org"],
        "spam-site.com":    [],
        "low-quality.net":  ["spam-site.com"],
        "nature.com":       ["arxiv.org", "scholar.google.com", "wikipedia.org"],
        "openai.com":       ["arxiv.org", "github.com"],
        "huggingface.co":   ["arxiv.org", "github.com", "openai.com"],
    }

    # Map URLs to indices, compute PageRank
    urls = list(url_graph.keys())
    idx = {u: i for i, u in enumerate(urls)}
    n = len(urls)
    edges = [(idx[src], idx[dst])
             for src, outlinks in url_graph.items()
             for dst in outlinks if dst in idx]

    M = build_column_stochastic_dense(edges, n)
    r, _ = pagerank_power_method(M, p=0.15)
    pr_dict = {u: r[i] for u, i in idx.items()}

    # Domain trust heuristic (edu/org/well-known → higher trust)
    trust_map = {
        "arxiv.org": 0.95, "wikipedia.org": 0.90, "github.com": 0.85,
        "scholar.google.com": 0.95, "stackoverflow.com": 0.80,
        "spam-site.com": 0.05, "low-quality.net": 0.10,
        "nature.com": 0.98, "openai.com": 0.88, "huggingface.co": 0.85,
    }

    top_k = top_k_crawl_urls(url_graph, pr_dict, k=5, trust_scores=trust_map)
    return url_graph, pr_dict, top_k


# ─────────────────────────────────────────────────────────────────────────────
# 7.  FIGURE GENERATION
# ─────────────────────────────────────────────────────────────────────────────

def fig_small_graph_structure():
    """Visualize the 4-node example graph."""
    fig, ax = plt.subplots(figsize=(4, 3.5))
    G = nx.DiGraph()
    edges = [("A","B"),("A","C"),("B","C"),("C","A"),("D","C")]
    G.add_edges_from(edges)
    pos = {"A":(0,1),"B":(1,1),"C":(0.5,0),"D":(1.5,0)}
    nx.draw_networkx(G, pos=pos, ax=ax, node_color="#4C9BE8", node_size=900,
                     font_color="white", font_size=12, font_weight="bold",
                     edge_color="#555", arrows=True, arrowsize=18)
    ax.set_title("4-Node Example Web Graph", fontsize=11, fontweight='bold')
    ax.axis('off')
    plt.tight_layout()
    os.makedirs("/Users/kannaiyanishwaryaa/Downloads/figures", exist_ok=True)
    path = "/Users/kannaiyanishwaryaa/Downloads/figures/fig_small_graph.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return path


def fig_p_sensitivity():
    """Show how PageRank changes with p for small graph."""
    M, n, labels = example_small_graph()
    p_vals, results = p_sensitivity_analysis(M, labels)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    colors = ["#E74C3C","#3498DB","#2ECC71","#F39C12"]
    ax = axes[0]
    for i, label in enumerate(labels):
        ax.plot(p_vals, results[:, i], color=colors[i], lw=2, label=label)
    ax.set_xlabel("Teleportation probability p", fontsize=10)
    ax.set_ylabel("PageRank score", fontsize=10)
    ax.set_title("PageRank vs. p (4-node graph)", fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 1)

    # Star graph
    M2, n2 = example_star_graph(6)
    labels2 = ["Hub"] + [f"Spoke{i}" for i in range(1,6)]
    p_vals2, results2 = p_sensitivity_analysis(M2, labels2)
    ax2 = axes[1]
    ax2.plot(p_vals2, results2[:, 0], color="#E74C3C", lw=2.5, label="Hub (node 0)")
    for i in range(1, n2):
        ax2.plot(p_vals2, results2[:, i], color="#3498DB", lw=1, alpha=0.5,
                 label="Spoke" if i == 1 else None)
    ax2.set_xlabel("Teleportation probability p", fontsize=10)
    ax2.set_ylabel("PageRank score", fontsize=10)
    ax2.set_title("PageRank vs. p (Star graph)", fontsize=11, fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3)
    ax2.set_xlim(0, 1)

    plt.tight_layout()
    os.makedirs("/Users/kannaiyanishwaryaa/Downloads/figures", exist_ok=True)
    path = "/Users/kannaiyanishwaryaa/Downloads/figures/fig_p_sensitivity.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return path


def fig_closed_form_vs_power():
    """Bar chart comparing closed-form vs power-method for small graph."""
    M, n, labels = example_small_graph()
    p = 0.15
    r_cf = pagerank_closed_form(M, p)
    r_pm, iters = pagerank_power_method(M, p)

    x = np.arange(n)
    w = 0.35
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(x - w/2, r_cf, w, label="Closed Form", color="#3498DB", alpha=0.85)
    ax.bar(x + w/2, r_pm, w, label=f"Power Method ({iters} iters)", color="#E74C3C", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("PageRank score", fontsize=10)
    ax.set_title(f"Closed-Form vs Power Method (p={p})\nL1 error = {np.linalg.norm(r_cf-r_pm,1):.2e}",
                 fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    os.makedirs("/Users/kannaiyanishwaryaa/Downloads/figures", exist_ok=True)
    path = "/Users/kannaiyanishwaryaa/Downloads/figures/fig_cf_vs_power.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return path


def fig_large_graph_analysis():
    """Analysis on synthetic large web graph (BA model)."""
    edges, n = create_synthetic_web_graph(n=500)
    p_values = [0.05, 0.15, 0.30, 0.50]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # Rank distribution for p=0.15
    ax = axes[0]
    r, _ = pagerank_sparse_power(edges, n, p=0.15)
    sorted_r = np.sort(r)[::-1]
    ranks = np.arange(1, n+1)
    ax.loglog(ranks, sorted_r, 'o', ms=3, color="#3498DB", alpha=0.7)
    ax.set_xlabel("Rank (log scale)", fontsize=10)
    ax.set_ylabel("PageRank score (log scale)", fontsize=10)
    ax.set_title(f"PageRank Distribution (n={n}, p=0.15)\nBA Graph – Power-law tail", fontsize=11, fontweight='bold')
    ax.grid(alpha=0.3, which='both')

    # Convergence for different p
    ax2 = axes[1]
    for p in p_values:
        r_ref, _ = pagerank_sparse_power(edges, n, p=p, tol=1e-12, max_iter=500)
        M = build_column_stochastic(edges, n)
        r_cur = np.ones(n) / n
        errs = []
        for it in range(80):
            r_new = (1-p)*M.dot(r_cur) + p/n
            errs.append(np.linalg.norm(r_new - r_ref, 1))
            r_cur = r_new
        ax2.semilogy(errs, lw=2, label=f"p={p}")
    ax2.set_xlabel("Iteration", fontsize=10)
    ax2.set_ylabel("L1 error from converged", fontsize=10)
    ax2.set_title("Convergence Rate vs. p", fontsize=11, fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.3, which='both')

    plt.tight_layout()
    os.makedirs("/Users/kannaiyanishwaryaa/Downloads/figures", exist_ok=True)
    path = "/Users/kannaiyanishwaryaa/Downloads/figures/fig_large_graph.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return path


def fig_crawl_strategy():
    """Visualize crawl priority scores."""
    url_graph, pr_dict, top_k = demo_crawl_strategy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # PageRank bar chart
    ax = axes[0]
    urls = list(pr_dict.keys())
    scores = [pr_dict[u] for u in urls]
    short_labels = [u.split('.')[0] for u in urls]
    colors_pr = ["#3498DB"]*len(urls)
    top_urls = [u for u, _ in top_k]
    for i, u in enumerate(urls):
        if u in top_urls:
            colors_pr[i] = "#E74C3C"
    ax.barh(range(len(urls)), scores, color=colors_pr, alpha=0.85)
    ax.set_yticks(range(len(urls)))
    ax.set_yticklabels(short_labels, fontsize=9)
    ax.set_xlabel("PageRank score", fontsize=10)
    ax.set_title("PageRank Scores\n(Red = in top-k crawl list)", fontsize=11, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)

    # Composite score bar chart
    ax2 = axes[1]
    top_labels = [u.split('.')[0] for u, _ in top_k]
    top_scores = [s for _, s in top_k]
    ax2.bar(range(len(top_k)), top_scores, color="#2ECC71", alpha=0.85)
    ax2.set_xticks(range(len(top_k)))
    ax2.set_xticklabels(top_labels, fontsize=9, rotation=20)
    ax2.set_ylabel("Composite Crawl Score", fontsize=10)
    ax2.set_title("Top-k URLs to Crawl\n(PageRank × OutDegree × Trust × robots.txt)", fontsize=11, fontweight='bold')
    ax2.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    os.makedirs("/Users/kannaiyanishwaryaa/Downloads/figures", exist_ok=True)
    path = "/Users/kannaiyanishwaryaa/Downloads/figures/fig_crawl_strategy.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return path


def fig_p_effect_illustration():
    """Toy 3-node graph showing structural effect of p."""
    # Triangle: 0→1, 1→2, 2→0 – perfectly symmetric chain
    edges = [(0,1),(1,2),(2,0)]
    M = build_column_stochastic_dense(edges, 3)

    # Asymmetric case: add 0→2
    edges2 = [(0,1),(0,2),(1,2),(2,0)]
    M2 = build_column_stochastic_dense(edges2, 4)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    p_vals = np.linspace(0.01, 0.99, 60)

    ax = axes[0]
    results = np.array([pagerank_power_method(M, p)[0] for p in p_vals])
    for i, lbl in enumerate(["Node 0","Node 1","Node 2"]):
        ax.plot(p_vals, results[:,i], lw=2, label=lbl)
    ax.set_xlabel("p"); ax.set_ylabel("PageRank")
    ax.set_title("Symmetric Chain (uniform PR expected)", fontweight='bold')
    ax.legend(); ax.grid(alpha=0.3); ax.axhline(1/3, ls='--', color='gray', alpha=0.5)

    ax2 = axes[1]
    results2 = np.array([pagerank_power_method(M2, p)[0] for p in p_vals])
    for i, lbl in enumerate(["Node 0","Node 1","Node 2","Node 3"]):
        ax2.plot(p_vals, results2[:,i], lw=2, label=lbl)
    ax2.set_xlabel("p"); ax2.set_ylabel("PageRank")
    ax2.set_title("Asymmetric Graph (structure matters at low p)", fontweight='bold')
    ax2.legend(); ax2.grid(alpha=0.3); ax2.axhline(0.25, ls='--', color='gray', alpha=0.5)

    plt.tight_layout()
    os.makedirs("/Users/kannaiyanishwaryaa/Downloads/figures", exist_ok=True)
    path = "/Users/kannaiyanishwaryaa/Downloads/figures/fig_p_effect.png"
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    return path


# ─────────────────────────────────────────────────────────────────────────────
# 8.  MAIN – generate all figures and print numerical results
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("="*60)
    print("PageRank Assignment – Running All Experiments")
    print("="*60)

    # 1. Verify closed-form matches power method
    print("\n[1] Small 4-node graph (p=0.15)")
    M, n, labels = example_small_graph()
    p = 0.15
    r_cf = pagerank_closed_form(M, p)
    r_pm, iters = pagerank_power_method(M, p)
    for i, lbl in enumerate(labels):
        print(f"    {lbl}: CF={r_cf[i]:.6f}, PM={r_pm[i]:.6f}")
    print(f"    L1 error: {np.linalg.norm(r_cf - r_pm, 1):.2e} (converged in {iters} iters)")

    # 2. Various p values
    print("\n[2] Effect of p on 4-node graph")
    for p_test in [0.05, 0.15, 0.50, 0.85]:
        r, _ = pagerank_power_method(M, p_test)
        print(f"    p={p_test:.2f}: {np.round(r, 4)}")

    # 3. Large synthetic graph
    print("\n[3] Synthetic BA graph (n=500)")
    t0 = time.time()
    edges, n_large = create_synthetic_web_graph(500)
    r_large, iters_large = pagerank_sparse_power(edges, n_large, p=0.15)
    elapsed = time.time() - t0
    top5 = np.argsort(r_large)[::-1][:5]
    print(f"    n={n_large}, edges={len(edges)}, converged in {iters_large} iters ({elapsed:.3f}s)")
    print(f"    Top-5 nodes: {top5.tolist()} with scores {r_large[top5].round(5).tolist()}")

    # 4. Crawling demo
    print("\n[4] AI Crawling Strategy")
    _, pr_dict, top_k = demo_crawl_strategy()
    for url, score in top_k:
        print(f"    {url:<28} score={score:.5f}  PR={pr_dict[url]:.5f}")

    # Generate figures
    print("\n[5] Generating figures...")
    paths = {
        "small_graph": fig_small_graph_structure(),
        "p_sensitivity": fig_p_sensitivity(),
        "cf_vs_power": fig_closed_form_vs_power(),
        "large_graph": fig_large_graph_analysis(),
        "crawl": fig_crawl_strategy(),
        "p_effect": fig_p_effect_illustration(),
    }
    for k, v in paths.items():
        print(f"    {k}: {v}")

    print("\nDone.")
