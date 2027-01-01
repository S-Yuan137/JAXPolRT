# Publish a release

English · [简体中文](releasing.zh-CN.md)

## Branches and milestones

Use two long-lived branches. Push each verified milestone to `extreme` for ongoing development. Keep `main` for production and promote a release candidate through a reviewed pull request. A milestone push alone does not publish a release.

Use a short-lived branch when a fix needs isolation. Bring the fix into the intended line, carry any production hotfix back to `extreme`, and remove the temporary branch after verifying that the target contains its changes. Preserve published releases with their tags.

## Release from a pull request

For a new stable version, update `[project].version` in [pyproject.toml](../pyproject.toml) to a higher `X.Y.Z` and describe the changes in the PR. Leave the version unchanged for routine merges. GitHub generates release notes from merged PRs.

1. The [regression workflow](../.github/workflows/numerical-regression.yml) runs CPU tests, precision checks, lint and scientific stress on PRs to `main`. The read-only packaging job builds the source distribution and wheel, checks metadata and versioned README links, installs the wheel and runs the CLI and a synthetic cloud example outside the checkout.
2. On a push to `main`, the packaging job waits for CPU and precision checks. An already published version ends the release process. A new version triggers a fresh build and the same checks on the merged commit. The job records SHA-256 checksums for both files. [Example datasets](../examples/data/README.md) stay in the repository.
3. Only the GitHub Release job has permission to write repository contents. It checks the artifacts and current `main` commit, then creates the `vX.Y.Z` tag and [GitHub Release](https://github.com/S-Yuan137/JAXPolRT/releases) with the wheel, source archive and `SHA256SUMS`. If `main` advances first, the newer push handles the release. Manual regression runs never publish.

## Approve PyPI publication

Review the GitHub Release. In [Publish a GitHub Release to PyPI](https://github.com/S-Yuan137/JAXPolRT/actions/workflows/publish-pypi.yml), select **Run workflow**, choose `main`, enter the published tag and confirm. This manual run authorizes PyPI publication. It checks the two files against `SHA256SUMS`, runs Twine and submits the same distributions through the `pypi` environment. Check [PyPI](https://pypi.org/project/JAXPolRT/) for the version and links. A README update on GitHub reaches PyPI with the next published version.

## Recover an interrupted release

Check [Actions](https://github.com/S-Yuan137/JAXPolRT/actions/workflows/numerical-regression.yml) and the release page first. If the upload failed before publication, inspect any draft and tag. The job stops on an unpublished tag or an existing draft to protect existing work. Remove only a confirmed abandoned draft or unpublished tag after checking its target. Re-run the failed job on the original `main` push, or re-run all jobs if its artifact has expired. Never retarget a published tag. If only the PyPI step failed, check which files are already on PyPI before retrying the manual workflow.

## Authorize PyPI publishing

In the GitHub repository, open **Settings → Environments → New environment**. Create an environment named `pypi` and set its deployment branch to `main`. [GitHub environments](https://github.com/S-Yuan137/JAXPolRT/settings/environments)

Sign in to PyPI with your own account. For the first publication, add a *pending publisher* in your account's publishing settings. For an existing project, a project owner adds the publisher in that project's settings. Select GitHub Actions and enter these values. [PyPI publishing settings](https://pypi.org/manage/account/publishing/) · [PyPI Trusted Publishing guide](https://docs.pypi.org/trusted-publishers/)

PyPI distributions are publicly downloadable. Check that the package description links to the matching Git tag. The project owner confirms the distribution terms before enabling PyPI publication.

| Field | Value |
| --- | --- |
| PyPI project name | `JAXPolRT` |
| GitHub owner | `S-Yuan137` |
| Repository | `JAXPolRT` |
| Workflow name | `publish-pypi.yml` |
| Environment | `pypi` |

The workflow exchanges GitHub's short-lived OIDC identity for PyPI upload access.
