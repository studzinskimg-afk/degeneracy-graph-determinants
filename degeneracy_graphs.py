"""
degeneracy_graphs.py

Companion code for
    S. Ramgoolam and M. Studzinski,
    "Degeneracy graph determinants and higher-dimensional Young diagrams" (QMUL-PH-26-35).

Every function follows a definition in the paper; the docstrings give the equation,
definition or section it implements.  All computations are exact (sympy rationals or
symbols).  Equation numbers follow ExtendedV5 and agree with the LMP ExtendedV6 manuscript.

Usage
-----
    python degeneracy_graphs.py        # checks the examples in PAPER_GRAPHS (~20 s)
or, in Python / Jupyter,
    from degeneracy_graphs import *
    G = DegeneracyGraph([[2], [2, 2], [2, 1, 2, 2]])     # D=(2,4,7) of the paper
    vals = G.symbols()
    G.M(vals), G.N(vals), G.kr_formula(vals), check_graph(G, verbose=True)
The notebook degeneracy_graph_computations.ipynb reproduces the computations of the paper
section by section.  Requirements: Python 3.9+, SymPy 1.12+.

Conventions (Section 2.1)
-------------------------
* A degeneracy graph with L layers is given by a list `counts` of child counts:
      counts[0] = [D_1]                      (the root has D_1 children),
      counts[1] = p_1                        (child counts of the nodes of V_1),
      counts[i] = c_i,  2 <= i <= L-1        (child counts of the nodes of V_i).
  Example: D=(2,4,7), p_1=[2,2], c_2=[2,1,2,2]  ->  counts = [[2],[2,2],[2,1,2,2]].
* The nodes of layer i are labelled 1,...,D_i, the children of each node carrying
  consecutive labels, assigned in successive blocks in the order of their parents.
  The order among siblings is the order of the labels.  The child counts may be in any
  order: the weakly increasing convention for p_1 of Kemp-Ramgoolam is not required.
* The root is node 0 of layer 0.
* The eigenvalue of C_i on node u of V_i is the symbol x^{(i)}_u.  For L <= 4 we use the
  names of the appendix of the paper:  x_u (layer 1), y_u (layer 2), z_u (layer 3),
  w_u (layer 4); for the final layer, the index u is the label k of T_k.
* Points of evaluation: a polynomial in C_1,...,C_L is evaluated at a final node T' by
  replacing C_i with the eigenvalue of the node v_i(T') on the path of T'.
"""

import itertools
import random
import re
from collections import Counter
from functools import lru_cache

import sympy as sp

# ---------------------------------------------------------------------------
# The graph
# ---------------------------------------------------------------------------


class DegeneracyGraph:
    """A layered rooted tree with ordered siblings (Section 2.1)."""

    def __init__(self, counts, name=None):
        counts = [list(c) for c in counts]
        if len(counts[0]) != 1:
            raise ValueError("counts[0] must be [D_1]")
        self.counts = counts
        self.L = len(counts)
        # children[i][u] : list of children in V_{i+1} of node u in V_i (i = 0..L-1)
        self.children = []
        sizes = [1]
        for i in range(self.L):
            if len(counts[i]) != sizes[i]:
                raise ValueError(f"layer {i}: expected {sizes[i]} child counts, got {len(counts[i])}")
            if min(counts[i]) < 1:
                raise ValueError("every non-final node needs at least one child")
            nodes = [0] if i == 0 else list(range(1, sizes[i] + 1))
            ch, nxt = {}, 1
            for u, c in zip(nodes, counts[i]):
                ch[u] = list(range(nxt, nxt + c))
                nxt += c
            self.children.append(ch)
            sizes.append(nxt - 1)
        self._sizes = sizes
        self.name = name or "D=" + str(tuple(self.D(i) for i in range(1, self.L + 1)))
        # parent[i][u] for u in V_i, i = 1..L
        self.parent = [None] + [
            {c: u for u, cs in self.children[i - 1].items() for c in cs} for i in range(1, self.L + 1)
        ]

    # --- basic data -------------------------------------------------------
    def D(self, i):
        """D_i = |V_i|."""
        return self._sizes[i]

    def layer(self, i):
        return [0] if i == 0 else list(range(1, self.D(i) + 1))

    def final_nodes(self):
        return self.layer(self.L)

    def nch(self, i, u):
        """Number of children of u in V_i (0 for final nodes)."""
        return 0 if i == self.L else len(self.children[i][u])

    def path(self, T):
        """The path v_0 -> v_1 -> ... -> v_L = T of eq. (2.6), as the list [v_0,...,v_L]."""
        p = [T]
        for i in range(self.L, 0, -1):
            p.append(self.parent[i][p[-1]])
        return p[::-1]

    def __repr__(self):
        return f"DegeneracyGraph({self.counts})"

    # --- eigenvalues --------------------------------------------------------
    def symbols(self):
        """Symbolic eigenvalues {(i,u): x^{(i)}_u}."""
        letters = "xyzw"
        out = {}
        for i in range(1, self.L + 1):
            for u in self.layer(i):
                nm = f"{letters[i-1]}_{u}" if self.L <= 4 else f"x^{{({i})}}_{u}"
                out[(i, u)] = sp.Symbol(nm)
        return out

    def random_values(self, rng, lo=-30, hi=30, coincide=True):
        """Random integer eigenvalues, distinct among siblings (Section 4.1).
        With coincide=True a small range is used, so that non-siblings often coincide."""
        vals = {}
        for i in range(1, self.L + 1):
            for u in self.layer(i - 1):
                kids = self.children[i - 1][u]
                pool = list(range(-len(kids) - 2, len(kids) + 3)) if coincide else list(range(lo, hi))
                for c, v in zip(kids, rng.sample(pool, len(kids))):
                    vals[(i, c)] = sp.Integer(v)
        return vals

    def C(self):
        return sp.symbols(f"C1:{self.L + 1}")

    def point(self, T, vals):
        """Substitution C_i -> eigenvalue of v_i(T)."""
        v = self.path(T)
        return {Ci: vals[(i + 1, v[i + 1])] for i, Ci in enumerate(self.C())}

    def evaluate(self, poly, T, vals):
        return sp.expand(poly.subs(self.point(T, vals), simultaneous=True))

    # -----------------------------------------------------------------------
    # Section 2.2: the sets S^{(i)}, admissible sets R_i, rank data
    # -----------------------------------------------------------------------
    def S(self, i, ds):
        """S^{(i)}_{[d_{i+1},...,d_L]} of eqs. (2.7)-(2.8); ds = (d_{i+1},...,d_L), 1 <= i <= L-1."""
        return self._S(i, tuple(ds))

    @lru_cache(maxsize=None)
    def _S(self, i, ds):
        assert len(ds) == self.L - i and 1 <= i <= self.L - 1
        if i == self.L - 1:
            return frozenset(u for u in self.layer(i) if self.nch(i, u) >= ds[0])
        deeper = self._S(i + 1, ds[1:])
        return frozenset(u for u in self.layer(i)
                         if sum(1 for c in self.children[i][u] if c in deeper) >= ds[0])

    def R(self, i, v_prev, ds):
        """Admissible set, eqs. (2.9)-(2.11), as an ordered list.
        i = 1: v_prev = 0 (the root), R_1(v_0; d_2..d_L) = R_1(d_2..d_L) = S^{(1)}.
        2 <= i <= L-1: Ch_i(v_prev) intersected with S^{(i)}.   i = L: ds = (), R_L = Ch_L(v_prev)."""
        kids = self.children[i - 1][v_prev]
        if i == self.L:
            return list(kids)
        Si = self.S(i, ds)
        return [c for c in kids if c in Si]

    def rank_data(self, T):
        """Rank data (a, d_2, ..., d_L) of a final node (Section 2.2), returned as the tuple
        d = (d_1, d_2, ..., d_L) with d_1 = a + 1, together with the admissible sets used."""
        v = self.path(T)
        d = [None] * (self.L + 1)
        Rs = {}
        for i in range(self.L, 0, -1):
            ds = tuple(d[i + 1:]) if i < self.L else ()
            Ri = self.R(i, v[i - 1], ds)
            d[i] = Ri.index(v[i]) + 1
            Rs[i] = Ri
        return tuple(d[1:]), Rs

    def exponent_vector(self, T):
        """Exponents (a, d_2-1, ..., d_L-1) of the graph monomial m_T."""
        d, _ = self.rank_data(T)
        return tuple(x - 1 for x in d)

    def node_from_rank(self, d):
        """The construction (2.14)-(2.16): from d = (a+1, d_2, ..., d_L) to a final node."""
        v = 0
        for i in range(1, self.L + 1):
            ds = tuple(d[i:]) if i < self.L else ()
            Ri = self.R(i, v, ds)
            if len(Ri) < d[i - 1]:
                return None
            v = Ri[d[i - 1] - 1]
        return v

    def graph_monomial_set(self):
        """The set S of graph monomials, eq. (2.13), as exponent vectors, built from the
        sizes |S^{(1)}_{[d_2..d_L]}| only (independently of the rank data)."""
        if self.L == 1:
            return {(a,) for a in range(self.D(1))}
        maxc = max(max(c) for c in self.counts[1:])
        out = set()
        for ds in itertools.product(range(1, maxc + 1), repeat=self.L - 1):
            for a in range(len(self.S(1, ds))):
                out.add((a,) + tuple(x - 1 for x in ds))
        return out

    # -----------------------------------------------------------------------
    # Section 2.3: graph monomials and graph Newton polynomials
    # -----------------------------------------------------------------------
    def monomial(self, T):
        """m_T = C_1^a C_2^{d_2-1} ... C_L^{d_L-1}, a polynomial in commuting variables."""
        return sp.prod([Ci ** e for Ci, e in zip(self.C(), self.exponent_vector(T))])

    def newton(self, T, vals):
        """Graph Newton polynomial N_T, eq. (2.20): a factor (C_i - x^{(i)}_w) for every
        w in the admissible set R_i that precedes v_i(T)."""
        v = self.path(T)
        _, Rs = self.rank_data(T)
        C = self.C()
        out = sp.Integer(1)
        for i in range(1, self.L + 1):
            for w in Rs[i]:
                if w == v[i]:
                    break
                out *= (C[i - 1] - vals[(i, w)])
        return out

    def M(self, vals):
        """Graph monomial evaluation matrix M_{T',T} = m_T(T'), eq. (2.24), path order."""
        F = self.final_nodes()
        return sp.Matrix([[self.evaluate(self.monomial(T), Tp, vals) for T in F] for Tp in F])

    def N(self, vals):
        """Newton evaluation matrix N_{T',T} = N_T(T'), eq. (2.25), path order."""
        F = self.final_nodes()
        polys = [self.newton(T, vals) for T in F]
        return sp.Matrix([[self.evaluate(P, Tp, vals) for P in polys] for Tp in F])

    def U(self, vals):
        """Change of basis N_T = sum_S U_{S,T} m_S, eq. (2.23).  Raises if a monomial of N_T
        is not a graph monomial (the monotonicity statement (2.22))."""
        F = self.final_nodes()
        index = {self.exponent_vector(S): k for k, S in enumerate(F)}
        U = sp.zeros(len(F))
        for j, T in enumerate(F):
            poly = sp.Poly(sp.expand(self.newton(T, vals)), *self.C())
            for mon, coeff in poly.terms():
                if mon not in index:
                    raise AssertionError(f"monomial {mon} of N_{T} is not a graph monomial")
                U[index[mon], j] = coeff
        return U

    def diagonal_product(self, vals):
        """Product of the diagonal entries (2.38) of N."""
        return sp.prod([self.evaluate(self.newton(T, vals), T, vals) for T in self.final_nodes()])

    # -----------------------------------------------------------------------
    # Section 2.4.3: final-layer-excised graphs and the Newton expansion among siblings
    # -----------------------------------------------------------------------
    def dmax(self):
        return max(self.counts[-1])

    def excise(self, d):
        """Gamma_[d] of Definition 2.3, 1 <= d <= dmax.  Returns (graph, origin) where
        origin[i][new label] = label in Gamma of the surviving node of layer i."""
        L = self.L
        assert L >= 2 and 1 <= d <= self.dmax()
        keep = {L - 1: [u for u in self.layer(L - 1) if self.nch(L - 1, u) >= d]}
        for i in range(L - 2, 0, -1):
            keep[i] = [u for u in self.layer(i) if any(c in keep[i + 1] for c in self.children[i][u])]
        keep[0] = [0]
        counts = []
        for i in range(0, L - 1):
            ks = set(keep[i + 1])
            counts.append([sum(1 for c in self.children[i][u] if c in ks) for u in keep[i]])
        G = DegeneracyGraph(counts, name=f"{self.name}_[{d}]")
        origin = {i: {k + 1: u for k, u in enumerate(keep[i])} for i in range(1, L)}
        return G, origin

    @staticmethod
    def transfer(vals, origin):
        """Eigenvalues of Gamma_[d], inherited from Gamma."""
        return {(i, new): vals[(i, old)] for i in origin for new, old in origin[i].items()}

    def newton_factorisation(self, vals):
        """N = W N' of eq. (2.48).
        W  : block diagonal, one Newton-Vandermonde block W_q (Lemma 2.6) per q in V_{L-1};
        N' : rows (q,d), entries Delta_{q,d} N_T = Newton coefficients of the columns.
        Rows of W / N' are ordered by q and then d (the path order); returns (W, Nprime, rows)."""
        L = self.L
        F = self.final_nodes()
        Nmat = self.N(vals)
        rows, blocks = [], []
        for q in self.layer(L - 1):
            kids = self.children[L - 1][q]
            xis = [vals[(L, b)] for b in kids]
            Wq = newton_vandermonde(xis)
            blocks.append(Wq)
            rows += [(q, d) for d in range(1, len(kids) + 1)]
        W = sp.diag(*blocks)
        Np = sp.zeros(len(rows), len(F))
        for j in range(len(F)):
            for r, (q, d) in enumerate(rows):
                kids = self.children[L - 1][q]
                xis = [vals[(L, b)] for b in kids[:d]]
                col = [Nmat[b - 1, j] for b in kids[:d]]
                Np[r, j] = divided_differences(xis, col)[-1]
        return W, Np, rows

    def label(self, T):
        """(q, d) with q = v_{L-1}(T) and T the d-th child of q (Corollary 2.5)."""
        q = self.parent[self.L][T]
        return q, self.children[self.L - 1][q].index(T) + 1

    def block_form(self, vals):
        """N' of (2.48) with rows (q,d) and columns T=(q',d') both ordered by d, then q, as in
        (2.35), (A.7), (A.23).  Returns (matrix, row labels, column labels, block sizes)."""
        W, Np, rows = self.newton_factorisation(vals)
        F = self.final_nodes()
        rorder = sorted(range(len(rows)), key=lambda r: (rows[r][1], rows[r][0]))
        corder = sorted(range(len(F)), key=lambda j: (self.label(F[j])[1], self.label(F[j])[0]))
        B = sp.Matrix(len(rows), len(F), lambda a, b: sp.factor(Np[rorder[a], corder[b]]))
        sizes = [sum(1 for q, d in rows if d == dd) for dd in range(1, self.dmax() + 1)]
        return B, [rows[r] for r in rorder], [F[j] for j in corder], sizes

    def det_N_blockwise(self, vals):
        """det N computed from the factorisation (2.48), without using Theorem 2.2:
        checks N = W N' and that N' (rows and columns reordered simultaneously by d) has zero
        blocks below the diagonal, then returns det W * prod det(diagonal blocks), each
        determinant computed directly.  Raises AssertionError if a check fails."""
        W, Np, rows = self.newton_factorisation(vals)
        assert sp.expand(W * Np - self.N(vals)) == sp.zeros(len(rows)), "N != W N'"
        B, _, _, sizes = self.block_form(vals)
        starts = [sum(sizes[:a]) for a in range(len(sizes))]
        for a in range(len(sizes)):
            for b in range(a):
                for r in range(starts[a], starts[a] + sizes[a]):
                    for c in range(starts[b], starts[b] + sizes[b]):
                        assert sp.cancel(B[r, c]) == 0, "N' is not block triangular"
        blocks = [B[s0:s0 + n, s0:s0 + n] for s0, n in zip(starts, sizes)]
        return sp.Mul(*[sp.factor(exact_det(W))] + [sp.factor(exact_det(Bk)) for Bk in blocks])

    # -----------------------------------------------------------------------
    # Section 2.5 and Section 3: exponents
    # -----------------------------------------------------------------------
    def sibling_pairs(self):
        """All (i, u, p, q): p < q children of u in V_{i-1}, in V_i."""
        for i in range(1, self.L + 1):
            for u in self.layer(i - 1):
                kids = self.children[i - 1][u]
                for p, q in itertools.combinations(kids, 2):
                    yield i, u, p, q

    def subtree_counts(self, i, nodes):
        """Child-count data of the graph whose root has children `nodes` in V_i, keeping
        all their descendants (used for the sibling-pair-truncated graph)."""
        counts = [[len(nodes)]]
        cur = list(nodes)
        for j in range(i, self.L):
            counts.append([self.nch(j, u) for u in cur])
            cur = [c for u in cur for c in self.children[j][u]]
        return counts

    def exp_truncated(self, i, p, q):
        """Exp(i,p,q) of eqs. (2.58)-(2.59), computed on the sibling-pair-truncated graph
        G_trunc(i,p,q), constructed explicitly."""
        if i == self.L:
            return 1
        G = DegeneracyGraph(self.subtree_counts(i, [p, q]))
        maxc = max(max(c) for c in G.counts[1:])
        return sum(1 for ds in itertools.product(range(1, maxc + 1), repeat=G.L - 1)
                   if len(G.S(1, ds)) == 2)

    def young(self, i, p):
        """Young diagram Y(p) of Definition 3.1, from the definition (3.1).
        For final nodes Y(T) = {()}."""
        if i == self.L:
            return frozenset({()})
        k = self.L - i
        maxc = max(max(c) for c in self.counts[1:])
        return frozenset(ds for ds in itertools.product(range(1, maxc + 1), repeat=k)
                         if p in self.S(i, ds))

    def young_stacked(self, i, p):
        """Y(p) built by stacking the diagrams of the children of p, eqs. (3.8)-(3.9)."""
        if i == self.L:
            return frozenset({()})
        child = [self.young_stacked(i + 1, c) for c in self.children[i][p]]
        floor = set().union(*child)
        return frozenset((t,) + c for c in floor
                         for t in range(1, sum(1 for Y in child if c in Y) + 1))

    def kr_formula(self, vals, exponent="young"):
        """Right-hand side of the Kemp-Ramgoolam formula, eq. (2.62) / (3.4)."""
        out = sp.Integer(1)
        for i, u, p, q in self.sibling_pairs():
            e = (len(self.young(i, p) & self.young(i, q)) if exponent == "young"
                 else self.exp_truncated(i, p, q))
            out *= (vals[(i, q)] - vals[(i, p)]) ** e
        return out

    def vandermonde_product(self, vals):
        """Right-hand side of Corollary 3.3, eq. (3.6): a product of Vandermonde
        determinants of the admissible sets R_i(v_{i-1}; d_{i+1},...,d_L)."""
        out = sp.Integer(1)
        maxc = max(max(c) for c in self.counts[1:]) if self.L > 1 else 1
        for i in range(1, self.L + 1):
            tuples = [()] if i == self.L else itertools.product(range(1, maxc + 1), repeat=self.L - i)
            for ds in tuples:
                for v in self.layer(i - 1):
                    A = self.R(i, v, tuple(ds))
                    for a, b in itertools.combinations(A, 2):
                        out *= vals[(i, b)] - vals[(i, a)]
        return out

    # -----------------------------------------------------------------------
    # Section 4.3: inversion of the Newton evaluation matrix
    # -----------------------------------------------------------------------
    def newton_coefficients_of(self, f, vals):
        """Solve sum_T c_T N_T(T') = f(T') for all T' by the recursive procedure of
        Section 4.3 (steps 1-3).  f: dict final node -> value.  Returns dict T -> c_T."""
        L = self.L
        if L == 1:
            V = self.layer(1)
            dd = divided_differences([vals[(1, b)] for b in V], [f[b] for b in V])
            return {b: dd[k] for k, b in enumerate(V)}
        # step 1: divided differences among siblings (the matrix Q = W^{-1})
        g = {}
        for q in self.layer(L - 1):
            kids = self.children[L - 1][q]
            dd = divided_differences([vals[(L, b)] for b in kids], [f[b] for b in kids])
            for d, val in enumerate(dd, start=1):
                g[(q, d)] = val
        Nmat = self.N(vals)
        c = {}
        # step 3: block back-substitution, d = dmax, ..., 1
        for d in range(self.dmax(), 0, -1):
            Sd = [q for q in self.layer(L - 1) if self.nch(L - 1, q) >= d]
            h = {}
            for q in Sd:
                kids = self.children[L - 1][q][:d]
                xis = [vals[(L, b)] for b in kids]
                corr = 0
                for T, cT in c.items():           # columns with larger d_L
                    # step 2: entries of N' above the diagonal blocks, Delta_{q,d} N_T
                    col = [Nmat[b - 1, T - 1] for b in kids]
                    corr += divided_differences(xis, col)[-1] * cT
                h[q] = sp.cancel(g[(q, d)] - corr)
            Gd, origin = self.excise(d)
            back = {old: new for new, old in origin[L - 1].items()}
            cd = Gd.newton_coefficients_of({back[q]: h[q] for q in Sd}, self.transfer(vals, origin))
            for new, val in cd.items():
                q = origin[L - 1][new]
                c[self.children[L - 1][q][d - 1]] = sp.cancel(val)
        return c

    def N_inverse(self, vals):
        F = self.final_nodes()
        out = sp.zeros(len(F))
        for j, T in enumerate(F):
            c = self.newton_coefficients_of({b: int(b == T) for b in F}, vals)
            for k, S in enumerate(F):
                out[k, j] = c[S]
        return out

    def projector(self, T, vals):
        """P_T as a polynomial in C_1..C_L, eq. (4.9): sum_S (N^{-1})_{S,T} N_S."""
        F = self.final_nodes()
        c = self.newton_coefficients_of({b: int(b == T) for b in F}, vals)
        return sp.expand(sum(c[S] * self.newton(S, vals) for S in F))


def young_array(Y):
    """Readable form of a Young diagram Y of points (d_{i+1},...,d_L), as in Section 3.4/3.5:
    k=1: the interval {1..n} as n;  k=2: the partition lambda_r = #{s : (s,r) in Y};
    k>=3: the array of heights above the floor point (d_{i+2},...,d_L), as a nested list
    (rows d_{i+2}, columns d_{i+3}, ...)."""
    if not Y or () in Y:
        return 1 if Y else 0
    k = len(next(iter(Y)))
    if k == 1:
        return max(p[0] for p in Y)
    floor = {p[1:] for p in Y}
    height = {c: sum(1 for p in Y if p[1:] == c) for c in floor}
    if k == 2:
        return tuple(height[(r,)] for r in range(1, max(c[0] for c in floor) + 1))
    def nest(prefix):
        if len(prefix) == k - 1:
            return height.get(prefix, 0)
        out, j = [], 1
        while any(c[:len(prefix) + 1] == prefix + (j,) for c in floor):
            out.append(nest(prefix + (j,)))
            j += 1
        return out
    return nest(())


# ---------------------------------------------------------------------------
# One-variable Newton tools (eq. (2.2), Lemma 2.6, Remark 2.8)
# ---------------------------------------------------------------------------


def exact_det(A):
    """Exact determinant via sympy's polynomial-domain arithmetic (fast for symbolic entries)."""
    A = sp.Matrix(A)
    try:
        dm = A.to_DM()
    except AttributeError:                       # sympy < 1.13
        from sympy.polys.matrices import DomainMatrix
        dm = DomainMatrix.from_Matrix(A)
    return dm.domain.to_sympy(dm.det())


def is_identity_product(A, B):
    """Exact check that A B = 1, with the entries regarded as rational functions of the
    eigenvalue symbols (fast: uses sympy's rational-function field arithmetic)."""
    from sympy.polys.matrices import DomainMatrix
    A, B = sp.Matrix(A), sp.Matrix(B)
    gens = sorted(A.free_symbols | B.free_symbols, key=str)
    K = sp.QQ.frac_field(*gens) if gens else sp.QQ
    dA = DomainMatrix.from_list_sympy(A.rows, A.cols, A.tolist()).convert_to(K)
    dB = DomainMatrix.from_list_sympy(B.rows, B.cols, B.tolist()).convert_to(K)
    return (dA * dB).to_Matrix() == sp.eye(A.rows)


def factored(expr):
    """Unique factorisation of a polynomial given as a product of factors: returns the
    constant and a Counter {normalised irreducible factor: multiplicity}."""
    const, cnt = sp.Integer(1), Counter()
    for fac in sp.Mul.make_args(expr):
        base, e = fac.as_base_exp()
        c, fl = sp.factor_list(base)
        const *= c ** e
        for g, m in fl:
            cnt[g] += m * e
    return const, cnt


def equal_polys(a, b):
    """Exact equality of two polynomials, compared through their factorisations
    (much faster than expanding products of many linear factors)."""
    return factored(a) == factored(b)


def newton_vandermonde(xis):
    """Newton-Vandermonde matrix (pi_d(x_k)), pi_d(x) = prod_{m<d} (x - x_m)."""
    n = len(xis)
    return sp.Matrix(n, n, lambda k, d: sp.prod([xis[k] - xis[m] for m in range(d)]))


def divided_differences(xis, vals):
    """[f[x_1], f[x_1,x_2], ..., f[x_1..x_n]] by the closed form (2.52)."""
    out = []
    for d in range(1, len(xis) + 1):
        s = 0
        for k in range(d):
            s += sp.S(vals[k]) / sp.prod([xis[k] - xis[m] for m in range(d) if m != k])
        out.append(sp.cancel(s))
    return out


# ---------------------------------------------------------------------------
# Triangularity and relabellings (Remarks 2.9, 2.10, 3.5)
# ---------------------------------------------------------------------------


def is_lower_triangular(A):
    return all(sp.expand(A[r, c]) == 0 for r in range(A.rows) for c in range(r + 1, A.cols))


def triangularisable(A):
    """True if some permutation of the rows and some (independent) permutation of the
    columns make A lower triangular with non-zero diagonal.  Entries are tested for being
    identically zero, so for symbolic eigenvalues this is the generic statement."""
    nz = {(r, c) for r in range(A.rows) for c in range(A.cols) if sp.expand(A[r, c]) != 0}
    rows, cols = set(range(A.rows)), set(range(A.cols))
    while rows:
        # a lower triangular matrix has a first row with a single non-zero entry
        pick = next(((r, c) for r in rows
                     for c in [cc for cc in cols if (r, cc) in nz]
                     if sum(1 for cc in cols if (r, cc) in nz) == 1), None)
        if pick is None:
            return False
        rows.discard(pick[0])
        cols.discard(pick[1])
    return True


def _subtrees(G, i, u):
    """The subtree below node u of V_i, as a nested tuple of child subtrees."""
    if i == G.L:
        return ()
    return tuple(_subtrees(G, i + 1, c) for c in G.children[i][u])


def _orderings(tree):
    """All re-orderings of the children at every node of a nested-tuple tree."""
    kids_opts = [list(_orderings(t)) for t in tree]
    seen = set()
    for perm in itertools.permutations(range(len(tree))):
        for choice in itertools.product(*[kids_opts[k] for k in perm]):
            if choice not in seen:
                seen.add(choice)
                yield choice


def _counts_of_tree(tree):
    counts, level = [], [tree]
    while level and any(level):
        counts.append([len(t) for t in level])
        level = [c for t in level for c in t]
    return counts


def relabellings(G):
    """Child-count data of every labelling of the same tree (every choice of order among
    the children of every node), without repetition."""
    out = []
    for t in _orderings(_subtrees(G, 0, 0)):
        c = _counts_of_tree(t)
        if c not in out:
            out.append(c)
    return out


def nested(G):
    """The nesting condition of Remark 3.5: Y(u) contains Y(u') for all siblings u < u'."""
    return all(G.young(i, p) >= G.young(i, q) for i, u, p, q in G.sibling_pairs() if i < G.L)


# ---------------------------------------------------------------------------
# Reading displays of the paper (to compare with the LaTeX source)
# ---------------------------------------------------------------------------


def _braced(s, i):
    """Content of the balanced {...} group starting at s[i] == '{', and the index after it."""
    depth, j = 0, i
    while True:
        depth += {"{": 1, "}": -1}.get(s[j], 0)
        if depth == 0:
            return s[i + 1:j], j + 1
        j += 1


def _expand_fracs(s):
    """\\frac{A}{B} and \\dfrac{A}{B} -> ((A)/(B))."""
    m = re.search(r"\\d?frac\s*(?=\{)", s)
    while m:
        A, k = _braced(s, m.end())
        B, k2 = _braced(s, k)
        s = s[:m.start()] + "((" + A + ")/(" + B + "))" + s[k2:]
        m = re.search(r"\\d?frac\s*(?=\{)", s)
    return s


def tex_expr(src):
    """Convert one entry of a display of the paper to a sympy expression.  Handles the
    notations used there: x^{(i)}_k and x^{(i)}_{T_k} (-> x_k, y_k, z_k for i = 1, 2, 3),
    x_{m,k} = x_m - x_k (likewise y, z), \\alpha = x_2 - x_1, C_i, powers and implicit products."""
    s = _expand_fracs(src)
    s = re.sub(r"\\(Sstrut|hline|left|right|bigl|bigr|Bigl|Bigr|displaystyle)", "", s)
    s = re.sub(r"\\[,;!: ]", "", s)
    letters = "xyzw"
    s = re.sub(r"x\^\{\((\d)\)\}_\{T_(\d+)\}", lambda m: f"{letters[int(m.group(1)) - 1]}_{m.group(2)}", s)
    s = re.sub(r"x\^\{\((\d)\)\}_\{?(\d+)\}?", lambda m: f"{letters[int(m.group(1)) - 1]}_{m.group(2)}", s)
    s = re.sub(r"([xyz])_\{(\d+),(\d+)\}", r"(\1_\2-\1_\3)", s)
    s = re.sub(r"([xyzC])_\{(\d+)\}", r"\1_\2", s)
    s = s.replace("\\alpha", "(x_2-x_1)")
    s = re.sub(r"\^\{(\d+)\}", r"**\1", s).replace("^", "**")
    s = s.replace("{", "(").replace("}", ")")
    s = re.sub(r"(\d)\s*(?=[A-Za-z(])", r"\1*", s)          # 2C -> 2*C, x_1( -> x_1*(
    s = re.sub(r"\)\s*(?=[A-Za-z0-9(])", ")*", s)            # )( -> )*(
    s = re.sub(r"(?<=[0-9])\*\*\*", "**", s)
    names = set(re.findall(r"[A-Za-z]_\d+", s))
    loc = {nm: (sp.Symbol(nm.replace("_", "")) if nm.startswith("C") else sp.Symbol(nm)) for nm in names}
    return sp.sympify(s.strip(), locals=loc)


def tex_matrix(body):
    """Convert the body of a pmatrix/array of the paper (rows separated by \\\\, entries by &)."""
    body = re.sub(r"\\\\\[\d+pt\]", r"\\\\", body)
    rows = [r for r in body.split("\\\\") if r.strip() and r.strip() != "\\hline"]
    return sp.Matrix([[tex_expr(e) for e in r.replace("\\hline", "").split("&")] for r in rows])


# ---------------------------------------------------------------------------
# The graphs of the paper
# ---------------------------------------------------------------------------

PAPER_GRAPHS = {
    "D=4 (Fig. 1)": [[4]],
    "D=(2,4) (Fig. 2)": [[2], [2, 2]],
    "D=(2,3) (Fig. 3)": [[2], [1, 2]],
    "D=(2,3,4) (Rem. 2.9)": [[2], [1, 2], [2, 1, 1]],
    "D=(2,4,7) (Fig. 5, App. A.1)": [[2], [2, 2], [2, 1, 2, 2]],
    "D=(4,10) (App. A.2)": [[4], [2, 2, 3, 3]],
    "D=(2,4,7,12) (Table 1)": [[2], [2, 2], [2, 1, 2, 2], [2, 3, 1, 2, 2, 1, 1]],
    "D=(2,5), p1=[2,3] (Sec. 4.3)": [[2], [2, 3]],
}


# ---------------------------------------------------------------------------
# A battery of checks for one graph
# ---------------------------------------------------------------------------


def vanishing_order(G, i, p, q, base_vals):
    """Order of vanishing of det M as x^{(i)}_q -> x^{(i)}_p, all other eigenvalues fixed at
    base_vals: set x^{(i)}_q = x^{(i)}_p + t and read off the lowest power of t."""
    t = sp.Symbol("t")
    vals = dict(base_vals)
    vals[(i, q)] = vals[(i, p)] + t
    d = sp.Poly(exact_det(G.M(vals)), t)
    return min(m[0] for m in d.monoms())


SYMBOLIC_LIMIT = 7   # graphs with at most this many final nodes get fully symbolic determinants


def check_graph(G, rng=None, n_points=3, verbose=False):
    """Run the statements of the paper on G.  Returns a dict of booleans.

    * Structural statements (Prop. 2.1, (2.23), (2.26), (2.48), Prop. 3.2, (3.9),
      Cor. 3.3 as an identity of products) are checked with symbolic eigenvalues.
    * Determinant identities (Thm 2.2, Thm 2.11) and the inversion of Sec. 4.3 are checked
      symbolically when D_L <= SYMBOLIC_LIMIT, and otherwise exactly at n_points random
      integer points (distinct among siblings, frequent coincidences among non-siblings).
      The exponents are then also checked exactly as orders of vanishing (Table 1).
    """
    rng = rng or random.Random(0)
    res = {}
    F = G.final_nodes()
    n = len(F)
    sym = G.symbols()
    # Proposition 2.1: bijection and |S| = D_L
    exps = [G.exponent_vector(T) for T in F]
    res["Prop 2.1 bijection"] = (
        len(set(exps)) == n
        and set(exps) == G.graph_monomial_set()
        and all(G.node_from_rank(G.rank_data(T)[0]) == T for T in F)
    )
    # (2.21)-(2.23): U unitriangular w.r.t. total degree;  (2.26): N = M U
    U = G.U(sym)
    deg = [sum(e) for e in exps]
    res["(2.23) U unitriangular"] = all(U[k, k] == 1 for k in range(n)) and all(
        U[k, j] == 0 or deg[k] < deg[j] for k in range(n) for j in range(n) if k != j)
    M, N = G.M(sym), G.N(sym)
    res["(2.26) N = M U"] = sp.expand(N - M * U) == sp.zeros(n)
    # (2.48): N = W N', block triangular, diagonal blocks = N(Gamma_[d])
    if G.L >= 2:
        W, Np, rows = G.newton_factorisation(sym)
        ok = sp.expand(W * Np - N) == sp.zeros(n)
        cache = {}
        for r, (q, d) in enumerate(rows):
            for j, T in enumerate(F):
                q2, d2 = G.label(T)
                if d > d2:
                    ok &= sp.cancel(Np[r, j]) == 0
                elif d == d2:
                    if d not in cache:
                        Gd, origin = G.excise(d)
                        cache[d] = (Gd, {old: new for new, old in origin[G.L - 1].items()},
                                    G.transfer(sym, origin))
                    Gd, back, v2 = cache[d]
                    want = Gd.evaluate(Gd.newton(back[q2], v2), back[q], v2)
                    ok &= sp.cancel(Np[r, j] - want) == 0
        res["(2.48) N = W N', block triangular"] = ok
    # Lemma 2.4 (S-sets restrict to Gamma_[d]) and Corollary 2.5 (factorisation of N_T)
    if G.L >= 2:
        ok24, ok25 = True, True
        maxc = max(max(c) for c in G.counts[1:])
        C = G.C()
        for d in range(1, G.dmax() + 1):
            Gd, origin = G.excise(d)
            for i in range(1, G.L - 1):
                for ds in itertools.product(range(1, maxc + 1), repeat=G.L - 1 - i):
                    ok24 &= {origin[i][u] for u in Gd.S(i, ds)} == set(G.S(i, ds + (d,)))
            back = {old: new for new, old in origin[G.L - 1].items()}
            v2 = G.transfer(sym, origin)
            for T in F:
                q, dT = G.label(T)
                if dT != d:
                    continue
                sib = G.children[G.L - 1][q][:dT - 1]
                rhs = Gd.newton(back[q], v2) * sp.prod([C[G.L - 1] - sym[(G.L, w)] for w in sib])
                ok25 &= sp.expand(G.newton(T, sym) - rhs) == 0
        res["Lemma 2.4 restriction"] = ok24
        res["Cor 2.5 factorisation of N_T"] = ok25
    # Remark 3.5: nested Young diagrams => N lower triangular in path order
    if nested(G):
        res["Rem 3.5 nested => triangular"] = is_lower_triangular(N)
    # Proposition 3.2, stacking (3.9), Corollary 3.3
    res["Prop 3.2 Exp = overlap"] = all(
        G.exp_truncated(i, p, q) == len(G.young(i, p) & G.young(i, q)) for i, u, p, q in G.sibling_pairs())
    res["(3.9) stacking"] = all(
        G.young(i, p) == G.young_stacked(i, p) for i in range(1, G.L) for p in G.layer(i))
    res["Cor 3.3 Vandermonde product"] = equal_polys(G.vandermonde_product(sym), G.kr_formula(sym))
    # Determinants, symbolic.  For small graphs det M and det N are computed directly; for
    # larger ones det N is computed from the verified factorisation N = W N' (det_N_blockwise),
    # and det M = det N follows from N = M U with U unitriangular, both checked above.
    if n <= SYMBOLIC_LIMIT:
        detN, detM = exact_det(N), exact_det(M)
    else:
        detN = G.det_N_blockwise(sym) if G.L >= 2 else exact_det(N)
        detM = detN
    res["Thm 2.2 det N = prod diag (symbolic)"] = equal_polys(detN, G.diagonal_product(sym))
    res["Thm 2.11 det M = KR formula (symbolic)"] = equal_polys(detM, G.kr_formula(sym))
    # Independent exact checks at random integer points (direct determinants of M), and the
    # inversion of Section 4.3 (symbolic for small graphs).
    points = [sym] if n <= SYMBOLIC_LIMIT else [G.random_values(rng) for _ in range(n_points)]
    okM = okInv = True
    for vals in points:
        Mv, Nv = G.M(vals), G.N(vals)
        okM &= equal_polys(exact_det(Mv), G.kr_formula(vals))
        okInv &= is_identity_product(G.N_inverse(vals), Nv)
    how = "symbolic" if n <= SYMBOLIC_LIMIT else f"{n_points} exact points"
    if n > SYMBOLIC_LIMIT:
        res[f"Thm 2.11 direct det M at {n_points} exact points"] = okM
    res[f"Sec 4.3 recursive inversion ({how})"] = okInv
    if n > SYMBOLIC_LIMIT:
        base = G.random_values(random.Random(rng.random()), coincide=False)
        res["Exponents = orders of vanishing"] = all(
            vanishing_order(G, i, p, q, base) == len(G.young(i, p) & G.young(i, q))
            for i, u, p, q in G.sibling_pairs())
    if verbose:
        for k, v in res.items():
            print(f"  {k:46s} {v}")
    return res


def random_counts(rng, L, max_children=3, max_final=14):
    """A random degeneracy graph with child counts in arbitrary order."""
    while True:
        counts = [[rng.randint(2, 3)]]
        size = counts[0][0]
        for _ in range(1, L):
            counts.append([rng.randint(1, max_children) for _ in range(size)])
            size = sum(counts[-1])
        if size <= max_final:
            return counts


if __name__ == "__main__":
    rng = random.Random(2026)
    for name, counts in PAPER_GRAPHS.items():
        G = DegeneracyGraph(counts, name)
        res = check_graph(G, rng)
        print(f"{name:32s}", "all passed" if all(res.values()) else res)
