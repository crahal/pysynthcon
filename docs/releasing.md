# Publishing PySynthCon

The first 0.1 beta uses the Python version `0.1.0b1` and Git tag
`v0.1.0b1`. Readers install the distribution `pysynth-control` and import
`pysynth`. Charles Rahal, Anda Raluca Epure and Daniel Valdenegro are the
software authors. Their credit appears in the wheel metadata and
[software citation](https://github.com/crahal/pysynthcon/blob/main/CITATION.cff).

## Connect production PyPI

Sign in to PyPI with the account that should own the package. Open **Publishing**
in the account settings. Under **Add a new pending publisher**, select
**GitHub** and enter the following values. [PyPI account publishing settings](https://pypi.org/manage/account/publishing/) · [PyPI's first-project instructions](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)

| PyPI form field | Value |
| --- | --- |
| PyPI Project Name | `pysynth-control` |
| Owner | `crahal` |
| Repository name | `pysynthcon` |
| Workflow name | `release.yml` |
| Environment name | `pypi` |

Click **Add**. GitHub's `pypi` deployment environment accepts version tags
matching `v*`. The publish job requests a short-lived token from PyPI. Its
first successful use creates the project under the account that registered
the pending publisher. Future releases reuse that publisher. To change an
existing project's publishing configuration, use the project's **Manage →
Publishing** page. [Trusted Publishing](https://docs.pypi.org/trusted-publishers/)

If the first release ran before you added the publisher, open **Actions**,
select the run for the beta tag and choose **Re-run jobs → Re-run failed jobs**.
This reuses the verified distribution files from the successful build job.
The same operation is available from a terminal signed into GitHub:

```bash
gh run list --repo crahal/pysynthcon --workflow release.yml --limit 5
gh run rerun RUN_ID --failed --repo crahal/pysynthcon
gh run watch RUN_ID --repo crahal/pysynthcon --exit-status
```

Replace `RUN_ID` with the number for the release run. If the original build
artifacts have expired, an authorized maintainer can dispatch the workflow
against the existing published GitHub release tag:

```bash
gh workflow run release.yml --repo crahal/pysynthcon --ref v0.1.0b1
```

## Connect Read the Docs

1. Sign in to the Read the Docs Community dashboard with a GitHub-connected
   account that can administer `crahal/pysynthcon`. If the repository is missing
   from the selector, grant the Read the Docs GitHub App access to it.
   [Dashboard](https://app.readthedocs.org/dashboard/) · [GitHub App](https://github.com/apps/read-the-docs)
2. Choose **Add project**, select **crahal/pysynthcon**, then **Continue**.
   Use the project slug `pysynthcon`, default branch `main` and the root
   configuration file `.readthedocs.yaml`. Choose **Next** and **This file
   exists** to start the first build. The GitHub integration will trigger
   subsequent builds on push. [Import instructions](https://docs.readthedocs.com/platform/stable/intro/add-project.html)
3. Open the project’s **Versions** tab after the release tag is visible.
   Activate and build **v0.1.0b1**. Keep **latest** active for the main branch.
   Verify both manuals by opening the API reference and a worked example.
   An explicit beta URL gives readers a reproducible citation as the default
   documentation evolves. [Version management](https://docs.readthedocs.com/platform/stable/versions.html) · [Latest manual](https://pysynthcon.readthedocs.io/en/latest/) · [Beta manual](https://pysynthcon.readthedocs.io/en/v0.1.0b1/)

## Cut a subsequent release

1. Choose a Python version using PEP 440, such as `0.1.0b2` for the second
   beta or `0.1.0` for the final release. Update the package metadata,
   runtime version, citation version and release date, changelog, and the
   versioned install examples and links. [Python version specifiers](https://packaging.python.org/en/latest/specifications/version-specifiers/)
2. Run the tests and strict Sphinx build. Push the release commit, confirm
   its five CI jobs pass, and create an annotated tag on that exact commit.
   For example, from the clean checkout:

   ```bash
   VERSION=0.1.0b2
   git tag -a "v$VERSION" -m "PySynthCon $VERSION"
   git push origin "v$VERSION"
   gh release create "v$VERSION" --repo crahal/pysynthcon --verify-tag \
     --prerelease --title "PySynthCon $VERSION" --notes-file RELEASE_NOTES.md
   ```

   Prepare `RELEASE_NOTES.md` from that version's changelog entry. For a final
   release, omit `--prerelease`.
3. Publishing the GitHub release starts `release.yml`. Inspect the build
   summary for the SHA-256 digests of the wheel and source archive. The
   publish job verifies the registry files against those digests. Activate
   the release tag on Read the Docs.
4. Verify a public install from a fresh environment. For the first beta:

   ```bash
   python -m venv .venv-release-check
   source .venv-release-check/bin/activate
   python -m pip install --index-url https://pypi.org/simple 'pysynth-control[plot]==0.1.0b1'
   python -m pip check
   python -c 'import pysynth; from importlib.metadata import version; print(pysynth.__version__, version("pysynth-control"))'
   ```

   Both versions should read `0.1.0b1`. The release-specific PyPI JSON
   lists the wheel and source archive in `urls`, including each file's
   `digests.sha256`. Original-R examples additionally require the local
   reference dependencies documented in the setup guide.
   [PyPI release metadata](https://pypi.org/pypi/pysynth-control/0.1.0b1/json) · [Reference backends](reference_backends.md)

Once a distribution file is on PyPI its filename cannot be reused. If a
published file needs correction, increment the version and publish the
corrected release. [PyPI file policies](https://pypi.org/help/#file-name-reuse)
