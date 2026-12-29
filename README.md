# Degeneracy graph determinants and higher-dimensional Young diagrams

Companion computations for the paper by **Sanjaye Ramgoolam and Michał Studziński** (QMUL-PH-26-35).

The [executed notebook](degeneracy_graph_computations.ipynb) follows the paper section by section. It constructs graph monomials and Newton polynomials, computes determinant exponents from intersections of Young diagrams, and recovers spectral projectors by recursive inversion. To read the results offline, download the [HTML export](degeneracy_graph_computations.html) and open it in a browser.

## Reproduce the results

The computations use exact arithmetic in SymPy. All graph inputs are in [degeneracy_graphs.py](degeneracy_graphs.py) and the notebook. No external dataset is needed. The supplied versions were tested on Python 3.9.6 with SymPy 1.14.0.

Run these commands from the repository directory on macOS or Linux.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python degeneracy_graphs.py
python check_inverses.py
```

The first script reports results for the eight graphs in `PAPER_GRAPHS`. The [second script](check_inverses.py) independently evaluates the determinant and compares the recursive expression for the inverse with direct SymPy inversion at three exact inputs per graph, using seeds 11, 23 and 37.

For the full notebook, install the additional dependencies in the same environment. The following command executes every cell and writes a new HTML report to a temporary directory.

```sh
python -m pip install -r requirements-notebook.txt
jupyter nbconvert --execute --to html --ExecutePreprocessor.timeout=600 --output-dir=/tmp degeneracy_graph_computations.ipynb
```

Alternatively, open the notebook in Jupyter with the environment selected as the kernel. Keep the module in the same directory. Allow several minutes for all 37 code cells.

## Guide to the calculations

| Paper | Notebook | What is checked |
| --- | --- | --- |
| Section 1 | 0 | Spectral moments from cycle class sums |
| Section 2 | 1–6, 9 | Rank data, change of basis, Newton matrices, determinant signs and triangularity |
| Appendix A | 2, 5 | Rank tables and block reductions for (2, 4, 7) and (4, 10) |
| Section 3 and Table 1 | 7 | Young diagram overlaps, orders of vanishing and Vandermonde products |
| Section 4 | 8 | Recursive inversion and projector expansions |
| Additional checks | 10–11 | 60 seeded random graphs and negative controls |

For graphs with at most seven final nodes, the module computes determinants and tests inversion symbolically. For larger graphs, it uses the symbolic block decomposition and checks direct determinants and recursive inverses at exact integer inputs. The Table 1 check varies one eigenvalue at a time and measures the order of vanishing of the determinant.

The notebook compares computed expressions with LaTeX excerpts embedded in its cells. All 28 excerpts agree with the ExtendedV6 manuscript after whitespace normalisation. The numerical and symbolic examples accompany the general proofs in the paper.
