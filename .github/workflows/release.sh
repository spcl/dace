#!/bin/sh

set -e

# Release only a clean checkout of origin/main
git fetch origin main
test -z "$(git status --porcelain)" || { echo "release.sh: the working tree is not clean" >&2; exit 1; }
test "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)" || { echo "release.sh: HEAD is not origin/main" >&2; exit 1; }

# Release on GitHub first: HEAD must carry a v* tag that is pushed to origin
tag=$(git tag --points-at HEAD 'v*' | head -n 1)
test -n "$tag" || { echo "release.sh: HEAD has no v* tag, tag and push the GitHub release first" >&2; exit 1; }
git ls-remote --tags origin "$tag" | grep -q "^$(git rev-parse HEAD)" || { echo "release.sh: tag $tag is not on origin at HEAD" >&2; exit 1; }

# Synchronize submodules
git submodule update --init --recursive

# Erase old distribution, if exists
rm -rf dist dace.egg-info

# Make tarball
uv build --sdist --no-sources

# Upload to PyPI
uv publish dist/*
