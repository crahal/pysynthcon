# Publishing PySynthCon

This 0.1 beta uses the Python version `0.1.0b2` and Git tag
`v0.1.0b2`. Readers install the distribution `pysynthcon` and import
`pysynth`. Charles Rahal, Anda Raluca Epure and Daniel Valdenegro are the
software authors. Their credit appears in the wheel metadata and
[software citation](https://github.com/crahal/pysynthcon/blob/main/CITATION.cff).

## Connect production PyPI

This beta uses the existing GitHub trusted publisher on the production
PyPI project `pysynthcon`. Publishing the GitHub prerelease starts the
upload. If PyPI reports a publisher mismatch, the project owner can verify
the following four fields under **Manage → Publishing**.
[Project publishing settings](https://pypi.org/manage/project/pysynthcon/settings/publishing/) · [Existing-project instructions](https://docs.pypi.org/trusted-publishers/adding-a-publisher/)

| PyPI form field | Value |
| --- | --- |
| Owner | `crahal` |
| Repository name | `pysynthcon` |
| Workflow name | `release.yml` |
| Environment name | `pypi` |

If the matching entry is missing, add it from that project page. GitHub's `pypi` deployment environment accepts version tags
matching `v*`. The publish job exchanges its GitHub identity for a
short-lived PyPI token.
[Trusted Publishing](https://docs.pypi.org/trusted-publishers/)

For a future project whose name has never been registered, the account's
**Publishing → Add a new pending publisher** form also asks for the desired
project name. The first successful upload through that publisher creates the
project. A registered project can have zero release files and still use its
project-level publisher. [Pending publishers](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)

## Verify a release or recover a failed upload

The `0.1.0b2` wheel and source archive are live. Its tagged workflow reported
a failure after uploading because the checksum step also expected two local
signing attestations to appear in PyPI's list of distributions. The workflow
on `main` compares the wheel and source archive. To verify this beta from a
terminal, download the two original release assets into a new directory and
compare their SHA-256 digests with the production PyPI release metadata.
[PyPI release](https://pypi.org/project/pysynthcon/0.1.0b2/) · [GitHub release](https://github.com/crahal/pysynthcon/releases/tag/v0.1.0b2)

```bash
mkdir pysynthcon-beta-check && cd pysynthcon-beta-check
release_url=https://github.com/crahal/pysynthcon/releases/download/v0.1.0b2
curl -fLO "$release_url/pysynthcon-0.1.0b2-py3-none-any.whl"
curl -fLO "$release_url/pysynthcon-0.1.0b2.tar.gz"
curl -fsS https://pypi.org/pypi/pysynthcon/0.1.0b2/json -o release.json
jq -er '.urls | select(length == 2) | .[] | "\(.digests.sha256)  \(.filename)"' release.json > SHA256SUMS
sha256sum --check SHA256SUMS
```

For a future release with a publisher mismatch, correct the four fields above.
Then use **Actions → Publish to PyPI → Re-run failed jobs** on that release run.
GitHub reuses the original distribution files from the successful build job.
If those artifacts have expired after a partial upload, recover the original
release files and verify the already-published hashes before resuming.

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
   Activate and build **v0.1.0b2**. Keep **latest** active for the main branch.
   Verify both manuals by opening the API reference and a worked example.
   An explicit beta URL gives readers a reproducible citation as the default
   documentation evolves. [Version management](https://docs.readthedocs.com/platform/stable/versions.html) · [Latest manual](https://pysynthcon.readthedocs.io/en/latest/) · [Beta manual](https://pysynthcon.readthedocs.io/en/v0.1.0b2/)

## Cut a subsequent release

1. Choose a Python version using PEP 440, such as `0.1.0b3` for the next
   beta or `0.1.0` for the final release. Update the package metadata,
   runtime version, citation version and release date, changelog, and the
   versioned install examples and links. [Python version specifiers](https://packaging.python.org/en/latest/specifications/version-specifiers/)
2. Run the tests and strict Sphinx build. Push the release commit, confirm
   its five CI jobs pass, and create an annotated tag on that exact commit.
   For example, from the clean checkout:

   ```bash
   VERSION=0.1.0b3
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
4. Verify a public install from a fresh environment. For this beta:

   ```bash
   python -m venv .venv-release-check
   source .venv-release-check/bin/activate
   python -m pip install --index-url https://pypi.org/simple 'pysynthcon[plot]==0.1.0b2'
   python -m pip check
   python -c 'import pysynth; from importlib.metadata import version; print(pysynth.__version__, version("pysynthcon"))'
   ```

   Both versions should read `0.1.0b2`. The release-specific PyPI JSON
   lists the wheel and source archive in `urls`, including each file's
   `digests.sha256`. Original-R examples additionally require the local
   reference dependencies documented in the setup guide.
   [PyPI release metadata](https://pypi.org/pypi/pysynthcon/0.1.0b2/json) · [Reference backends](reference_backends.md)

Once a distribution file is on PyPI its filename cannot be reused. If a
published file needs correction, increment the version and publish the
corrected release. [PyPI file policies](https://pypi.org/help/#file-name-reuse)
