# Publish a release

English · [简体中文](releasing.zh-CN.md)

Build the wheel and source distribution from the tested `main` commit. Match the `vX.Y.Z` GitHub tag to the version in `pyproject.toml` and attach both distributions to the published GitHub Release. Example datasets are distributed with the repository checkout. [Package metadata](../pyproject.toml) · [Example datasets](../examples/data/README.md)

## Authorize PyPI publishing

In the GitHub repository, open **Settings → Environments → New environment**. Create an environment named `pypi` and set its deployment branch to `main`. [GitHub environments](https://github.com/S-Yuan137/JAXPolRT/settings/environments)

Sign in to PyPI with your own account. For the first publication, add a *pending publisher* in your account's publishing settings. For an existing project, a project owner adds the publisher in that project's settings. Select GitHub Actions and enter these values. [PyPI publishing settings](https://pypi.org/manage/account/publishing/) · [PyPI Trusted Publishing guide](https://docs.pypi.org/trusted-publishers/)

PyPI distributions are publicly downloadable. Access to the private GitHub repository and its documentation requires GitHub authorization. The project owner confirms the distribution terms before enabling PyPI publication.

| Field | Value |
| --- | --- |
| PyPI project name | `JAXPolRT` |
| GitHub owner | `S-Yuan137` |
| Repository | `JAXPolRT` |
| Workflow name | `publish-pypi.yml` |
| Environment | `pypi` |

The workflow exchanges GitHub's short-lived OIDC identity for PyPI upload access.

## Publish the tested files

Open the workflow on GitHub Actions, choose `main`, and enter the published release tag. You can also run the workflow with the GitHub CLI. The workflow downloads the two artifacts from that GitHub Release and validates them with Twine before uploading those same files. [PyPI workflow](https://github.com/S-Yuan137/JAXPolRT/actions/workflows/publish-pypi.yml)

```sh
gh workflow run publish-pypi.yml --repo S-Yuan137/JAXPolRT --ref main -f tag=v0.1.0
```
