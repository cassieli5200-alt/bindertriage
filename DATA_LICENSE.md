# Licence of the bundled datasets

The CSV files under `src/bindertriage/_datafiles/` come from two sources under
two different licences. Both are redistributed here with attribution.

## Adaptyv EGFR competitions — ODbL

`adaptyv_egfr_r1.csv` and `adaptyv_egfr_r2.csv` are derived from Adaptyv Bio's
public EGFR protein design competition result packages:

- Round 1 — https://github.com/adaptyvbio/egfr_competition_1
- Round 2 — https://github.com/adaptyvbio/egfr_competition_2

Those repositories licence their **data** under the
[Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/) and
their **code** under Apache 2.0.

The files here are a Derivative Database under the ODbL: rows for untested
designs and for designs with an unknown binding call have been dropped, the
binding call has been recoded as a 0/1 column named `y`, round 1 labels have
been collapsed from per-replicate measurements to one call per design, and
columns not used by this package have been removed. No measurement value has
been altered.

Accordingly **these two files are licensed under the ODbL**, and must stay
under the ODbL if you redistribute them, with attribution to Adaptyv
Biosystems Sàrl.

## Overath et al. meta-analysis — CC BY 4.0

`overath_binders.csv` is a subset of the dataset released with:

> Overath MD, Rygaard ASH, Jacobsen CP, Brasas V, Morell O, Sormanni P,
> Jenkins TP. *Predicting Experimental Success in De Novo Binder Design: A
> Meta-Analysis of 3,766 Experimentally Characterised Binders.* bioRxiv 2025.
> doi:[10.1101/2025.08.14.670059](https://doi.org/10.1101/2025.08.14.670059)

Data: <https://doi.org/10.5281/zenodo.15722219>, licensed
**[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)**.

The file here is an adaptation: from `final_dataset.csv` (3,676 rows,
312 columns) we keep the 3,669 rows carrying a true/false binding call, recode
that call as a 0/1 column named `y`, and retain `binder_id`, `target_id`,
`source` and a 17-feature panel. No measurement value has been altered.
`analysis/build_overath_dataset.py` performs exactly this transformation.

Under CC BY 4.0 you may reuse and adapt it, including commercially, with
attribution to the authors above and an indication that changes were made.

## Code

The source code of this package is licensed separately under the MIT License;
see `LICENSE`. Using the library against your own data puts no obligation on
that data.
