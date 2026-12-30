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

```console
$ bindertriage audit adaptyv_egfr_r2
adaptyv_egfr_r2: 380 tested designs, 55 binders (14.5% base rate)

Score audit (2000 bootstrap resamples, 95% CI)
------------------------------------------------------------------------------
  OK plddt: AUC=0.656 [0.586, 0.729], AP=0.217 (base=0.140), n=378, positives=53 -> informative
  OK iptm: AUC=0.636 [0.556, 0.716], AP=0.215 (base=0.140), n=378, positives=53 -> informative
  OK pae_interaction: AUC=0.612 [0.527, 0.696], AP=0.210 (base=0.140), n=378, positives=53 -> informative
  -- esm_pll: AUC=0.547 [0.449, 0.645], AP=0.212 (base=0.140), n=378, positives=53 -> no evidence it beats random

Best usable score: plddt
  top 96: precision 0.219 [0.135, 0.312], lift 1.56x over a base rate of 0.140
  expected binders in a 96-well plate: 21.0 vs 13.5 picking at random
```

![Score audit on the Adaptyv EGFR campaigns](docs/score_audit.png)

*Each score's AUC with a 95% bootstrap interval, in two independent EGFR binder
campaigns (binders/tested in the label). Blue where the interval excludes 0.5.
Right: the fraction of tested designs that bind as a function of plate size
when ranked by pLDDT, against the 14% base rate.*

## What the bundled data shows

Both panels come from Adaptyv Bio's public EGFR design competitions, which are
among the few datasets pairing candidate-level design scores with real binding
measurements. Three findings, all reproducible with
`python analysis/reproduce_figure.py`:

**Structure-confidence scores carry real but weak signal.** On round 2 (378
tested, 53 binders) pLDDT reaches AUC 0.656 [0.586, 0.729] and ipTM 0.636
[0.556, 0.716]. Real, and far from an oracle.

**Ranking a plate buys you less than 2x.** Taking the top 96 by pLDDT gives 21.0
expected binders against 13.5 at random, a precision of 0.219 [0.135, 0.312].
The top-24 point estimate looks better at 2.08x, but its interval runs from
0.083 to 0.458 — on 24 designs you cannot tell a 2x gain from nothing.

**ESM pseudo-log-likelihood shows no evidence of working here.** AUC 0.547
[0.449, 0.645]. It was one of the three metrics used to rank entries in the
competition itself. `bindertriage rank --score esm_pll` exits non-zero and
refuses.

A fourth observation is *not* a finding, and the tool says so. `pae_interaction`
scores AUC 0.612 on round 2 but 0.308 on round 1 — apparently backwards. Round 1
had only 5 binders among 144 tested, so its interval is [0.036, 0.573] and spans
0.5. `bindertriage crosscheck` reports this as **undetermined**, not as a sign
flip:

```console
$ bindertriage crosscheck adaptyv_egfr_r1 adaptyv_egfr_r2 --score pae_interaction
  verdict: undetermined in ['adaptyv_egfr_r1'] (interval spans 0.5); too few
           positives to confirm or rule out a sign change
  note: the point estimates fall on opposite sides of 0.5. Whether that is a
        real sign change or small-sample noise is not settled by these data;
        treat a fixed threshold on this score as unvalidated across campaigns.
```

That is the honest reading. It is also a reason not to carry a pAE threshold
from one campaign to the next without checking.

## Install

```bash
pip install bindertriage          # or: pip install -e ".[plot,test]"
```

Python 3.10+, depends only on numpy and pandas. No GPU, no model weights, no
network. Auditing 400 designs with 2000 bootstrap resamples takes about a second.

## Use

Point it at a CSV with one row per tested design, a 0/1 outcome column, and any
number of score columns.

```bash
# What are my scores worth?
bindertriage audit my_campaign.csv --outcome bound --budget 96

# Does a score point the same way in two campaigns?
bindertriage crosscheck round1.csv round2.csv --score iptm

# Shortlist new candidates, calibrated on a campaign with known outcomes
bindertriage rank candidates.csv --reference my_campaign.csv \
    --score iptm --budget 96
```

```python
from bindertriage import audit_score, rank_designs, load_adaptyv

ref = load_adaptyv("adaptyv_egfr_r2")

a = audit_score(ref["y"], ref["iptm"], name="iptm")
print(a.auc, a.informative, a.verdict)

result = rank_designs(
    my_candidates["iptm"], budget=96,
    reference_y=ref["y"], reference_values=ref["iptm"], name="iptm",
)
if result.refused:
    print(result.reason)          # exits here when the score has no signal
else:
    shortlist = my_candidates.iloc[result.ranking]
```

Scores named in `bindertriage.audit.LOWER_IS_BETTER` (`pae_interaction`, `rmsd`,
`ddg`, …) are oriented automatically; pass `lower_is_better=` for anything else.

## Design notes

**Everything carries an interval.** Binder campaigns have tens of positives, not
thousands. A point estimate of AUC from 5 binders is not a measurement, and the
API makes that hard to ignore: `informative` is False whenever the interval
contains 0.5, whatever the point estimate.

**Calibration is isotonic, and does not extrapolate.** Outside the fitted score
range `predict` returns the boundary value and `in_range` returns False, so
out-of-range candidates are counted and reported rather than silently assigned
a confident probability.

**Ties are handled explicitly.** ipTM is usually reported to two decimals, which
puts dozens of designs on one value. Average precision is computed at distinct
thresholds so the result does not depend on row order in your file — there is a
regression test for exactly that, and the metrics are checked against
scikit-learn on randomized tie-heavy inputs.

**`--force` exists**, because sometimes you have outside reason to trust a score.
It makes you type it, and you should then say so in your methods.

## Reproducing

```bash
pip install -e ".[plot,test]"
pytest                                   # 47 tests
python analysis/reproduce_figure.py docs/
```

## Limitations

Read these before using the bundled calibration on your own work.

- **Two campaigns, one target.** Everything here is EGFR. Binder-triage
  performance is known to vary substantially between targets, so these AUCs are
  not a prior for your target.
- **Round 1 is underpowered.** 5 binders among 144 tested. It is bundled to make
  the cross-campaign check possible and to show what an underpowered campaign
  looks like, not because anything can be concluded from it alone.
- **The two rounds are not score-compatible.** They used different
  structure-prediction settings, so a pLDDT of 85 does not mean the same thing
  in each. Calibrating on one and ranking the other is not supported.
- **Expression is not modelled.** Designs that failed to express are excluded,
  so the probabilities are conditional on expression. In round 2, 22 of 402
  designs did not express.
- **Binding is binary here.** `kd` is in the source data but is not used; a
  binder at 1 µM and one at 1 nM count the same.
- **No causal claim.** A score that ranks binders above non-binders is not
  thereby a cause of binding or a thing worth optimizing against directly.

## Data and licence

Code is MIT. The bundled CSVs are derived from Adaptyv Bio's competition result
packages and remain under the **ODbL**, with attribution to Adaptyv Biosystems
Sàrl — see [DATA_LICENSE.md](DATA_LICENSE.md). Using the library on your own data
puts no ODbL obligation on that data.

- Round 1 — https://github.com/adaptyvbio/egfr_competition_1
- Round 2 — https://github.com/adaptyvbio/egfr_competition_2

## Related reading

- Overath et al. (2025), *Predicting Experimental Success in De Novo Binder
  Design: A Meta-Analysis of 3,766 Experimentally Characterised Binders* —
  [10.1101/2025.08.14.670059](https://doi.org/10.1101/2025.08.14.670059). Finds
  AF3 ipSAE_min the best single feature, and that adding more structural
  features on top of it buys essentially nothing.
- Cotet et al. (2025), *Crowdsourced Protein Design: Lessons From the Adaptyv
  EGFR Binder Competition* —
  [10.1101/2025.04.17.648362](https://doi.org/10.1101/2025.04.17.648362). The
  source of the bundled data.
