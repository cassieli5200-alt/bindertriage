# Licence of the bundled datasets

The CSV files under `src/bindertriage/_datafiles/` are derived from Adaptyv Bio's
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

Accordingly **the bundled data in `src/bindertriage/_datafiles/` is licensed under
the ODbL**, and must stay under the ODbL if you redistribute it, with
attribution to Adaptyv Biosystems Sàrl.

The source code of this package is licensed separately under the MIT License; see
`LICENSE`. Using the library against your own data puts no ODbL obligation on
that data.
