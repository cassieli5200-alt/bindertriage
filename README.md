# bindertriage

**You have 10,000 designs and 96 wells. Which do you order?**

`bindertriage` answers that, but it answers a prior question first: *are your
scores worth anything on your data?* If the audit cannot show that a score
beats picking designs at random, the tool refuses to rank by it rather than
printing confident numbers the data does not support.

That refusal is the feature. Design pipelines routinely triage tens of
thousands of candidates down to one plate using an ipTM or pAE threshold copied
out of a methods section, and the published evidence that those thresholds
transfer is weaker than their use implies.

The audit is retrospective: it runs on designs whose experimental outcome is
already known, and asks whether a score would have picked the winners. Ranking
new candidates is a separate command, refused unless the audit supports it.

```console
$ bindertriage audit overath_binders
overath_binders: 3669 tested designs, 394 binders (10.7% base rate)

Score audit (2000 bootstrap resamples, 95% CI)
------------------------------------------------------------------------------
  OK af3_ipSAE_min: AUC=0.787 [0.761, 0.811], AP=0.350 (base=0.107), n=3669, positives=394 -> informative
  OK af3_LIS: AUC=0.780 [0.756, 0.804], AP=0.302 (base=0.107), n=3669, positives=394 -> informative
  OK boltz1_ipSAE_min: AUC=0.768 [0.742, 0.793], AP=0.323 (base=0.108), n=3665, positives=394 -> informative
  ...
  OK af3_pymol_delta_SASA: AUC=0.567 [0.539, 0.594], AP=0.124 (base=0.107), n=3669, positives=394 -> informative

Best usable score: af3_ipSAE_min
  top 96: precision 0.469 [0.365, 0.573], lift 4.37x over a base rate of 0.107
  expected binders in a 96-well plate: 45.0 vs 10.3 picking at random
```

## The pooled number hides the thing you need to know

![Per-target AUC of af3_ipSAE_min across 12 targets](docs/target_variation.png)

*AUC of the best pooled score, computed separately within each target. Blue
where the 95% interval excludes random ranking, orange where it does not. The
vertical line and band are the pooled estimate.*

Pooled across 3,669 designs, `af3_ipSAE_min` looks like a solid filter at AUC
0.787. Split by target, it runs from **0.573 on Mdm2 to 1.000 on LTK**, and on
Mdm2 its interval is [0.457, 0.689] — it does not beat random there at all.
Eleven of twelve targets clear random individually; one does not, and you would
never see that from the pooled figure.

Two things drive the gap. 58% of the designs come from a single target (FGFR2),
so the pooled estimate is largely FGFR2's. And Mdm2 is a different regime
entirely: 55 binders in 96 designs, a 57% base rate, where ranking has little
left to do.

```console
$ bindertriage audit overath_binders --by-target
  OK LTK                    AUC=1.000 [1.000, 1.000]  n=  33  binders=  3
  OK sntx                   AUC=0.973 [0.918, 1.000]  n=  49  binders=  7
  ...
  OK FGFR2                  AUC=0.753 [0.711, 0.794]  n=2123  binders=193
  -- Mdm2                   AUC=0.573 [0.457, 0.689]  n=  96  binders= 55

  pooled AUC 0.787; per-group 0.573 to 1.000 across 12 groups;
  11 of 12 clear random individually
```

**So: audit on your own target before trusting a threshold from a paper.** That
is the whole argument for this tool.

## What the bundled campaigns show

Three datasets ship with the package, all pairing candidate-level design scores
with real binding measurements. Everything below is reproducible with
`python analysis/reproduce_figure.py` and
`python analysis/target_variation_figure.py`.

**AF3 ipSAE_min is the strongest single score**, at AUC 0.787 [0.761, 0.811]
across 15 targets — independently reproducing the central finding of
[Overath et al. 2025](https://doi.org/10.1101/2025.08.14.670059). There is a
test asserting it (`test_af3_ipsae_min_is_the_best_single_score_on_overath`).

**Ranking is worth about 4x on a broad pool, and under 2x on a filtered one.**
Top-96 by `af3_ipSAE_min` on the Overath set gives 45.0 expected binders against
10.3 at random. On the Adaptyv EGFR round-2 pool the best score manages only
1.56x. The difference is mostly selection: Adaptyv's 400 tested designs were
*already chosen* using three of the four scores available for them, which
compresses their range (see Limitations).

**A score that was used to rank a competition can still show no signal.** On
Adaptyv round 2, ESM pseudo-log-likelihood audits at AUC 0.547 [0.449, 0.645]
despite being one of the three metrics the organizers ranked entries by.
`bindertriage rank --score esm_pll` exits non-zero and refuses. Read that
strictly: it is a statement about a pool already filtered on that score.

![Score audit on the Adaptyv EGFR campaigns](docs/score_audit.png)

*The two Adaptyv EGFR rounds, where the signal is much weaker and round 1 is too
small to conclude anything.*

## Install

```bash
pip install bindertriage          # or: pip install -e ".[plot,test]"
```

Python 3.10+, depends only on numpy and pandas. No GPU, no model weights, no
network. Auditing 3,669 designs with 2000 bootstrap resamples takes a few seconds.

## Use

Point it at a CSV with one row per tested design, a 0/1 outcome column, and any
number of score columns.

```bash
# What are my scores worth?
bindertriage audit my_campaign.csv --outcome bound --budget 96

# Does the best score hold up within each target?
bindertriage audit my_campaign.csv --by-target --target-column target

# Does a score point the same way in two campaigns?
bindertriage crosscheck round1.csv round2.csv --score iptm

# Shortlist new candidates, calibrated on a campaign with known outcomes
bindertriage rank candidates.csv --reference my_campaign.csv \
    --score af3_ipSAE_min --budget 96
```

```python
from bindertriage import audit_score, audit_by_group, rank_designs, load_adaptyv

ref = load_adaptyv("overath_binders")

a = audit_score(ref["y"], ref["af3_ipSAE_min"], name="af3_ipSAE_min")
print(a.auc, a.informative, a.verdict)

per_target = audit_by_group(ref, "af3_ipSAE_min", "target_id", "y")
for target, audit in per_target.items():
    print(target, round(audit.auc, 3), audit.informative)

result = rank_designs(
    my_candidates["af3_ipSAE_min"], budget=96,
    reference_y=ref["y"], reference_values=ref["af3_ipSAE_min"],
    name="af3_ipSAE_min",
)
if result.refused:
    print(result.reason)
else:
    shortlist = my_candidates.iloc[result.ranking]
```

Score direction is inferred from the column name
(`infer_lower_is_better`): `af3_rosetta_interface_dG`, `af2_pae_interaction`
and `boltz1_complex_ipde_avg` are read as lower-is-better, while `af3_ipSAE_min`
and `af3_LIS` are not. Pass `lower_is_better=` for anything ambiguous — notably
Rosetta's `*_binder_score`, which the inference deliberately leaves alone.

## Datasets

| name | designs | binders | targets | scores | source |
|---|---|---|---|---|---|
| `overath_binders` | 3,669 | 394 (10.7%) | 15 | 17 | [Overath 2025](https://doi.org/10.5281/zenodo.15722219), CC BY 4.0 |
| `adaptyv_egfr_r2` | 380 | 55 (14.5%) | 1 | 4 | [Adaptyv round 2](https://github.com/adaptyvbio/egfr_competition_2), ODbL |
| `adaptyv_egfr_r1` | 145 | 6 (4.1%) | 1 | 2 | [Adaptyv round 1](https://github.com/adaptyvbio/egfr_competition_1), ODbL |

## Design notes

**Everything carries an interval.** `informative` is False whenever the AUC
interval contains 0.5, whatever the point estimate. Note this is a statement
about *evidence*, not effect size: at n=3,669 every one of the 17 Overath
scores clears 0.5, including two with AUC below 0.57. Read the AUC alongside
the flag.

**Calibration is isotonic, and does not extrapolate.** Outside the fitted score
range `predict` returns the boundary value and `in_range` returns False, so
out-of-range candidates are counted and reported rather than silently assigned
a confident probability.

**Ties are handled explicitly.** ipTM is usually reported to two decimals, which
puts dozens of designs on one value. Average precision is computed at distinct
thresholds so the result does not depend on row order — there is a regression
test for that, and the metrics are checked against scikit-learn on randomized
tie-heavy inputs.

**`--force` exists**, because sometimes you have outside reason to trust a score.
It makes you type it, and you should then say so in your methods.

## Reproducing

```bash
pip install -e ".[plot,test]"
pytest                                        # 76 tests
python analysis/reproduce_figure.py docs/
python analysis/target_variation_figure.py docs/
```

`analysis/build_overath_dataset.py` rebuilds the bundled Overath subset from the
82 MB Zenodo release.

## Limitations

- **The campaigns overlap.** The Overath set includes 302 designs from the two
  Adaptyv rounds (`source` starting "Adaptyv binder comp"). They are kept so the
  dataset matches its published form, but drop them before using one dataset as
  a held-out test for the other. The package does not do it for you; there is a
  test pinning the overlap at 302 rows.
- **One target dominates.** FGFR2 is 2,123 of 3,669 Overath designs. Any pooled
  statistic is mostly a statement about FGFR2.
- **Selection effects throughout, and they are not estimable here.** Designs
  reach a lab because some filter liked them. Adaptyv's tested pool was selected
  using pAE interaction, ipTM and ESM2 PLL — three of the four scores audited
  for it — which restricts their range and biases those AUCs **downward**. The
  unselected designs' scores are not in either release. Every number here is a
  lower bound for a pre-filtered pool, not the performance of these scores on
  raw generator output. This applies to all retrospective triage studies,
  including the ones cited here.
- **Row count.** The Overath release contains 3,676 rows (3,669 with a binding
  call), while the paper's title says 3,766. We use the released file as-is.
- **Binding is binary.** Affinity is not modelled; a binder at 1 µM and one at
  1 nM count the same.
- **Expression is not modelled.** Designs that failed to express are excluded,
  so probabilities are conditional on expression.
- **No causal claim.** A score that ranks binders above non-binders is not
  thereby a cause of binding, or a thing worth optimizing against directly.

## Data and licence

Code is MIT. Bundled data keeps its original licence — see
[DATA_LICENSE.md](DATA_LICENSE.md). The Adaptyv CSVs are **ODbL** (attribution
to Adaptyv Biosystems Sàrl, share-alike); the Overath subset is **CC BY 4.0**
(attribution to Overath et al.). Using the library on your own data puts no
obligation on that data.

## Citing

Cite the datasets, not just this tool:

- Overath MD, Rygaard ASH, Jacobsen CP, Brasas V, Morell O, Sormanni P, Jenkins TP.
  *Predicting Experimental Success in De Novo Binder Design: A Meta-Analysis of
  3,766 Experimentally Characterised Binders.* bioRxiv 2025.
  [10.1101/2025.08.14.670059](https://doi.org/10.1101/2025.08.14.670059)
- Cotet T, Krawczuk I, Stocco F, et al. *Crowdsourced Protein Design: Lessons
  From the Adaptyv EGFR Binder Competition.* bioRxiv 2025.
  [10.1101/2025.04.17.648362](https://doi.org/10.1101/2025.04.17.648362)
