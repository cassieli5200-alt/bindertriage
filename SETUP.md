# Publishing this repo

Three edits, then four commands. Everything else is done.

## 1. Put your name in two files

- `LICENSE` — replace `YOUR NAME` on the copyright line.
- `CITATION.cff` — replace `YOUR-SURNAME`, `YOUR-GIVEN-NAME` and
  `YOUR-USERNAME`, and delete the `# TODO` comment. Add your ORCID if you have
  one. An invalid CITATION.cff shows an error banner on the repo page, so check
  it renders after the first push.

## 2. Set the commit author

The existing commit is authored by a placeholder identity. Either amend it:

```bash
git -c user.name="Your Name" -c user.email="you@example.com" \
    commit --amend --reset-author --no-edit
```

or start the history fresh:

```bash
rm -rf .git && git init && git add -A
git -c user.name="Your Name" -c user.email="you@example.com" \
    commit -m "bindertriage 0.1.0"
```

## 3. Create the repo and push

```bash
gh repo create bindertriage --public --source=. --remote=origin --push
```

Or make an empty repo on github.com and:

```bash
git remote add origin https://github.com/YOUR-USERNAME/bindertriage.git
git branch -M main && git push -u origin main
```

## 4. Check it landed

- The README figure renders (it is committed at `docs/score_audit.png`).
- The Actions tab shows the test workflow passing on Python 3.10 to 3.13.
- No CITATION.cff error banner.

Then add a description and topics on the repo page: `protein-design`,
`binder-design`, `calibration`, `alphafold`, `computational-biology`.

## Optional: publish to PyPI

The wheel already builds and installs clean with its data files.

```bash
python -m build
python -m twine upload dist/*
```

Check the name is free on PyPI first.
