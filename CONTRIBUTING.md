# Contributing to forecast-realtime

## 1. Set up your fork

Fork the repository on GitHub, then clone your fork:

```bash
git clone https://github.com/<your-github-user>/forecast-realtime.git
cd forecast-realtime
```

Git names your fork `origin`; this command names the main repository `upstream`, so you can fetch updates from it:

```bash
git remote add upstream https://github.com/bank-of-england/forecast-realtime.git
```

Install the package with development dependencies in editable mode:

```bash
pip install -e ".[dev]"
```

Install the pre-commit hooks:

```bash
pre-commit install
pre-commit install --hook-type commit-msg
```

The hooks run:

- Conventional Commit message checks for Release Please
- Ruff linting with automatic fixes
- Ruff formatting, including Python blocks in Markdown
- API documentation generation in `docs/api.md`
- Notebook documentation freshness checks
- Repository-wide NumPy docstring checks with `pydoclint --style=numpy .`
- A Zensical documentation build
- The full pytest suite in parallel

To run the same checks without making a commit:

```bash
pre-commit run --all-files
```

When the public API changes, update its exports and docstrings; the hooks generate `docs/api.md` from them.

## 2. Internal data architecture

`ModelData` is the private consolidation point for labelled observations,
provenance, conditioning paths, and archive selection. Keep the public
`fit()`, `forecast()`, and `ForecastContext` interfaces stable,
including the DataFrame-based preparation and model hooks
`_prepare_fit_inputs()`, `_prepare_forecast_inputs()`,
`_prepare_estimation_inputs()`, `_fit()`, `_forecast()`, and
`_forecast_decomp()`. New model code should use those hooks rather than
importing private `ModelData`.

`FittedModelConfiguration` with its reduced `FittedDataTransformation` stores
model policy; canonical long-labelled `ModelData` stores raw values and
provenance. `ModelInputRequirements` is the shared ordinary-model/tree report
of raw required `y` and `X` roles, including when no mapping is present. Trees
must label composition inputs with their actual synthetic columns and native
metrics; callable transforms keep the established levels convention.

`RealTimeModel` chooses vintages and horizons and schedules forecast tasks;
`ModelData` performs as-of selection for each task. A `ForecastTask` now carries
one `ModelData` payload instead of parallel frames and metadata, and
replacement-data counterfactual models are copied to isolate hook caches.

The following private removals are deliberate: `RawInputBundle`,
`InputMetricMapping`, `PreparedModelInputs`, and `ResolvedTransformationPlan`;
the changed `ForecastTask` shape; and the operation wrappers formerly on
`FittedDataTransformation`. Do not use these names as extension points.
The private `_data_transformation.py` module contains the pipeline and helpers;
they are internal implementation details, not extension points.

## 3. Behavioural decisions

The consolidated path rejects conflicting values or metadata for the same
series/date/vintage key, while collapsing exact duplicate archive rows. `y`
and `X` conditioning sources are selected independently. Published levels and
native conditioning inputs are converted before they are overlaid, and
multivariate synthetic metrics are resolved per column.

`parallel=True` with `decomp=True` remains rejected. Sequential execution uses
one complete vintage batch per model to retain revision continuity. Run tests in
the `forecast-realtime` conda environment with `pytest -n auto`; this work
does not add a runtime dependency.

Direct `ForecastModel.forecast()` calls return validated
`ForecastResult` objects. The constructor validates and orders the long
payload, which has a `RangeIndex` and the columns `date`, `variable`, and
`value`; quantile results add `quantile`. Point forecasts may use custom dates;
quantile forecasts require an explicit requested calendar. The original result
retains `.forecast`, `.forecast_origin`, and `.decomposition`, while slices and
copies return ordinary DataFrames without result metadata.

This change does not alter model hooks: `_fit()`, `_forecast()`, and
`_forecast_decomp()` keep their existing array and wide DataFrame contracts.
The existing preparation hooks remain supported as well. Fitting inputs,
conditioning inputs, fitted values, tree callables, and realtime storage remain
stable. Replacing public `forecast()` orchestration is not a supported model
extension point.

## 4. Code

Start each change from `upstream/dev`. Maintainers promote reviewed changes from `dev` to `main` by pull request.

```text
issue -> fork -> branch from upstream/dev -> develop and test -> push to fork -> PR to dev -> automatic checks and review -> squash into dev
```

Use branch names such as `feature/<issue>`, `fix/<issue>`, and `docs/<topic>`. Use [Conventional Commits](https://www.conventionalcommits.org/) for commit subjects; `fix:`, `feat:`, `deps:`, `docs:`, and `chore:` are the usual types.

Start a branch from the latest `dev`:

```bash
git fetch upstream
git switch -c fix/123-short-description upstream/dev
```

If you keep a local `dev`, update it without merging:

```bash
git switch dev
git pull --ff-only upstream dev
```

If `dev` has diverged, save uncommitted work and rename it as a backup before creating a fresh `dev` from `upstream/dev`.

When the change is ready, add or update its tests and run:

```bash
pre-commit run --all-files
```

After committing the changes, push the branch to your fork:

```bash
git push -u origin fix/123-short-description
```

## 5. Submit a pull request

Open a PR from your fork to `upstream/dev`. Two workflows run:

- **Package quality** builds the package and checks the code, documentation, and tests; it must pass before the pull request can merge.
- **Ecosystem** checks compatibility with the OPERA ecosystem packages; this check is optional.

Use a Conventional Commit subject for your PR title. Maintainers squash topic PRs into `dev`, so start your next change on a fresh branch.

## 6. How changes reach a release

Maintainers merge `dev` into `main` without squashing so both branches keep the original commits.

After each push to `main`, GitHub Actions opens or reuses a `main` to `dev` PR if `dev` is missing commits. It enables auto-merge with a merge commit to preserve history. Failed required checks or merge conflicts keep the PR open.

Release Please opens a PR for the version and changelog; GitHub squash-merges it after checks pass. To override the default patch bump, include `Release-As: x.y.z` in a commit footer that reaches `main`.

```text
Maintainer PR -> package-quality + ecosystem + review -> merge -> Release Please opens a release PR -> package-quality -> auto-merge -> GitHub Release
```

Publishing the GitHub Release starts the PyPI and documentation workflows. After PyPI publication succeeds, another workflow updates the `forecast_realtime` pin in `opera-eco`.

### The whole workflow

```text
------ Installation
-> fork and clone the repository
-> add the main repository as upstream
-> pip install -e ".[dev]"
-> pre-commit install

------ Development
-> branch from upstream/dev
-> develop and test
-> push the branch to your fork
-> open a PR from your fork to dev
-> package-quality and ecosystem run
-> review and squash the topic PR into dev

------ Release
-> a maintainer opens a PR from dev to main
-> package-quality, ecosystem, and review
-> create a merge commit on main
-> Release Please opens and auto-merges a release PR
-> GitHub creates the version tag and release
-> documentation deploys to GitHub Pages
-> publish-pypi publishes the package
-> update-ecosystem updates the forecast_realtime pin in opera-eco

------ Automatic sync after a push to main
-> if dev is missing commits, open or reuse a PR from main to dev
-> auto-merge with a merge commit after required checks pass
```

### Workflow summaries

- **Package quality** requires a Conventional Commit title for the PR and a Conventional Commit message for each non-merge commit. Editing the PR title reruns the check. It also checks code and documentation and runs tests against the built wheel with branch coverage. Open the run's **Summary** page in GitHub Actions to see coverage by file and the overall percentage.
- **Ecosystem** runs the OPERA ecosystem contract and pipeline tests for pull requests to `main` or `dev`, except Release Please pull requests.
- **Release Please** runs after changes reach `main`, then opens or updates the release pull request and enables auto-merge when appropriate.
- **Publish to PyPI** builds and publishes the package after a release, then starts the ecosystem pin update.
- **Deploy documentation** builds and deploys the documentation to GitHub Pages after a release.
- **Update opera-eco pin** updates the pinned package version and generated APIs, then opens or updates an auto-merged pull request in `opera-eco`.
