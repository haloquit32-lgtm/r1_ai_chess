"""Single source of truth for the app version (v3.9).

Bump this one line, commit, tag `vX.Y` and push the tag -- GitHub Actions builds the exe
and publishes the release; the running app sees the new tag via the GitHub Releases API.
"""

__version__ = "3.9.0"
