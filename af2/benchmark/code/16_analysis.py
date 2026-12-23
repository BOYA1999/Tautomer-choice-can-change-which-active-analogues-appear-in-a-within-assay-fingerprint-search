"""Summarize the baseline and paired scaffold retrieval workload."""
import os
import pandas as pd
import itertools
import math
from scipy import stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT,"results")
SCHEMES = ['ecfp4', 'ecfp6', 'maccs', 'atompair', 'torsion', 'rdkit']

def scaffold_table(audit):
    identity = audit[audit.config.eq("baseline_identity")].set_index("scheme").loc[SCHEMES]
    raw = audit[audit.config.eq("B_std_lib_rawq") & audit.kind.eq("tautomer")].set_index("scheme").loc[SCHEMES]
    groups = pd.read_csv(os.path.join(RES,"paired_neighbour_summary.csv"))
    both = groups[groups.group.eq("unique_first_both")].set_index("scheme").loc[SCHEMES]
    table = identity[["scaffold_r10","scaffold_r10_full","scaffold_p10"]].copy()
    table["eligible_raw_pairs"] = raw["n"].astype(int)
    table["all_mean_replaced"] = raw["replaced"]
    table["both_unique_n"] = both["n"].astype(int)
    table["both_unique_mean_replaced"] = both["mean_replaced"]
    table.to_csv(os.path.join(RES,"table_S1_scaffold_and_neighbours.csv"))


def association(audit):
    base = audit[audit.config == 'baseline_identity'].set_index('scheme')
    taut = audit[(audit.config == 'B_std_lib_rawq') & (audit.kind == 'tautomer')].set_index('scheme')
    x = base.loc[SCHEMES, 'scaffold_r10'].values
    y = taut.loc[SCHEMES, 'recall@1'].values
    rho, _ = stats.spearmanr(x, y)
    # exact permutation test
    cnt = 0
    for perm in itertools.permutations(range(len(x))):
        r, _ = stats.spearmanr(x, y[list(perm)])
        if abs(r) >= abs(rho) - 1e-12:
            cnt += 1
    p_exact = cnt / math.factorial(len(x))
    return float(rho), float(p_exact)


if __name__ == "__main__":
    data = pd.read_csv(os.path.join(RES, "study1_audit.csv"))
    scaffold_table(data)
    print("Spearman correlation and exact permutation p-value:", association(data))
