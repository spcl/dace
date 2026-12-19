#!/bin/sh

set -e

# Release only a clean checkout of origin/main
git fetch origin main
test -z "$(git status --porcelain)" || { echo "release.sh: the working tree is not clean" >&2; exit 1; }
test "$(git rev-parse HEAD)" = "$(git rev-parse origin/main)" || { echo "release.sh: HEAD is not origin/main" >&2; exit 1; }

# Synchronize submodules
git submodule update --init --recursive

# Erase old distribution, if exists
rm -rf dist dace.egg-info

# Make tarball
uv build --sdist --no-sources

# Upload to PyPI
uv publish dist/*
