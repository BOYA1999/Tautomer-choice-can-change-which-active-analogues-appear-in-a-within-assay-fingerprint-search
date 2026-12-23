"""Exploratory deletion of each of the patent panels, one at a time."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / 'external' / 'evidence'
SEED, DRAWS = 20261214, 10000


def main():
    source = pd.read_csv(EVIDENCE / 'per_panel.csv')
    patent = source.loc[source.series == 'patent']
    variables = {'top10': ['active_change', 'switch', 'U_extendC'],
                 'common': ['C_filter', 'C_equal']}
    data = {kind: patent.loc[patent.condition == kind, ['assay', 'n', *metrics]]
            .set_index('assay').sort_index() for kind, metrics in variables.items()}
    names = data['top10'].index
    assert len(names) > 1 and names.is_unique and names.equals(data['common'].index)
    # The same ordered multinomial samples as in external/06_stats.py for each
    # retained set. These are marginal intervals, not simultaneous bands.
    n = len(names) - 1
    weights = np.random.default_rng(SEED).multinomial(
        n, np.full(n, 1 / n), size=DRAWS).astype('float64')
    rows = []
    for omitted in names:
        for kind, metrics in variables.items():
            retained = data[kind].drop(index=omitted).to_numpy(dtype='float64')
            totals = retained.sum(axis=0)
            draws = weights @ retained
            assert np.all(draws[:, 0] > 0)
            lo, hi = np.quantile(100 * draws[:, 1:] / draws[:, :1], [.025, .975], axis=0)
            for j, metric in enumerate(metrics):
                rows.append(dict(omitted_assay=omitted, condition=kind, metric=metric,
                                 units='percent' if metric in ['active_change','switch'] else 'percentage_points',
                                 panels=n, queries=int(totals[0]), count_or_net=int(totals[j+1]),
                                 estimate=100 * totals[j+1] / totals[0], lo=lo[j], hi=hi[j],
                                 seed=SEED, draws=DRAWS))
    result = pd.DataFrame(rows)
    # Agreement with the separately generated results in Table S6 and with
    # the panel-specific point estimates in the sensitivity analysis.
    main_results = pd.read_csv(EVIDENCE / 'paired_results.csv')
    largest = data['top10'].active_change.idxmax()
    original = main_results.query("series == 'patent' and subset == 'omit_max'").set_index('metric')
    for r in result[result.omitted_assay == largest].itertuples():
        np.testing.assert_allclose([r.estimate, r.lo, r.hi],
                                   original.loc[r.metric, ['estimate', 'lo', 'hi']].to_numpy(float), atol=1.e-10)
    panel = pd.read_csv(ROOT / 'sensitivity' / 'panels.csv').query("series == 'patent'").set_index('assay')
    for metric, column in [('active_change','loo'),('C_filter','loo_cutoff')]:
        subset = result[result.metric == metric].set_index('omitted_assay')
        np.testing.assert_allclose(subset.loc[names, 'estimate'], panel.loc[names,column], atol=1.e-9)
    assert len(result) == len(names) * sum(map(len, variables.values()))
    result.to_csv(ROOT / 'sensitivity' / 'patent_loo_intervals.csv',
                  index=False, float_format='%.12g', lineterminator='\n')
    print('Verified',len(names),'patent deletions and five outcomes per deletion.')
    print(result.groupby('metric')[['estimate', 'lo', 'hi']].agg(['min','max']).round(5))


if __name__ == '__main__':
    main()
