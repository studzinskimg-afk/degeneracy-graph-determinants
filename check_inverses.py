"""Compare the recursive projector coefficients with direct SymPy inversion."""

from random import Random

from degeneracy_graphs import DegeneracyGraph, PAPER_GRAPHS


def main():
    seeds = (11, 23, 37)
    for name, counts in PAPER_GRAPHS.items():
        graph = DegeneracyGraph(counts, name)
        for seed in seeds:
            values = graph.random_values(Random(seed))
            matrix = graph.M(values)
            recursive = graph.U(values) * graph.N_inverse(values)
            if recursive != matrix.inv():
                raise AssertionError(f"Inverse mismatch for {name}, seed {seed}")
            if matrix.det() != graph.kr_formula(values):
                raise AssertionError(f"Determinant mismatch for {name}, seed {seed}")
        print(f"PASS  {name}  ({len(seeds)} exact inputs)")


if __name__ == "__main__":
    main()
