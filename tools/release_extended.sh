#!/usr/bin/env bash
# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
# SPDX-License-Identifier: GPL-3.0-or-later
# Patch release of DaCe extended as the PyPI package dace-extended (import dace), from the ThrudPrimrose/dace fork.
# The fork's main mirrors spcl/dace main exactly. Its extended is spcl/dace@extended plus ONE release commit that
# changes only the package metadata: dace.__version__ = X.Y.Z and dace.__commit__ = the released spcl/dace commit.
# The branch itself is named dace-extended, requires Python >=3.12, <3.15, and names no direct URL (PyPI refuses those). The tag extended-vX.Y.Z names that commit, so a git pin of the tag
# and the PyPI release are the same distribution. Each run releases the spcl/dace@extended head as the next patch
# (extended-vX.Y.(Z+1); the first is extended-v1.0.0): fork sync, release commit, tag, wheel + sdist, GitHub
# release, PyPI upload. The fork runs no CI (its Actions are off): the gate reads spcl/dace's own CI runs on the head.
# Versions are dace-extended's own line: each release bumps the patch (1.0.0, 1.0.1, ...); --minor bumps the minor
# and resets the patch (1.1.0), as all our packages do for a feature release or a new spcl/dace release. Each release's notes name the
# upstream DaCe version (dace/version.py at the released commit) it builds on.
#   tools/release_extended.sh [--minor] [--allow-running] [--skip-ci] [--notes FILE] [--outdir DIR] [--dry-run]
#     --notes FILE     written release notes in place of the commit list (GitHub lists at most 250 commits of a range)
#     --minor          bump the minor, not the patch
#     --allow-running  also take spcl/dace workflows still running on the head (never a failed one)
#     --outdir DIR     keep the wheel and sdist in DIR (default: a temporary folder)
#     --skip-ci        release without the CI gate (GitHub Actions down); the notes say CI did not run
#     --dry-run        gate, next tag, release commit, build + twine check, notes; push and upload nothing
# A head whose tag, GitHub release and PyPI files all exist is left alone; if a rerun follows a failure after the tag
# was pushed, it rebuilds the tagged commit and finishes any missing GitHub release or PyPI upload. Dependents move
# their pins to the newest PyPI release themselves.
set -euo pipefail
ulimit -c 0
FORK="ThrudPrimrose/dace"
UPSTREAM="spcl/dace"
REQUIRED_WORKFLOWS=(
    "Code Quality"
    "CPF Codegen"
    "General Tests"
    "Heterogeneous Tests"
    "Integration Tests"
    "NASA/NOAA pyFV3 repository build test"
    "dace-fortran"
)
die() { echo "release_extended.sh: $*" >&2; exit 1; }
dry=0
running=0
skipci=0
bump_minor=0
outdir=""
changes=""
while (($#)); do
    case "$1" in
        --dry-run) dry=1 ;;
        --allow-running) running=1 ;;
        --skip-ci) skipci=1 ;;
        --minor) bump_minor=1 ;;
        --outdir) outdir="$2"; shift ;;
        --notes) changes="$(realpath -e "$2")"; shift ;;
        *) echo "usage: $0 [--minor] [--allow-running] [--skip-ci] [--notes FILE] [--outdir DIR] [--dry-run]" >&2; exit 2 ;;
    esac
    shift
done
((dry)) || [[ -n "${TWINE_USER:-}" && -n "${TWINE_TOKEN:-}" ]] || die "TWINE_USER and TWINE_TOKEN must be set"

sha="$(git ls-remote "https://github.com/${UPSTREAM}.git" refs/heads/extended | cut -f1)"
[[ "${sha}" =~ ^[0-9a-f]{40}$ ]] || die "no extended head on ${UPSTREAM}"
echo "=== ${UPSTREAM}@extended head ${sha} ==="

work="$(mktemp -d "${TMPDIR:-/tmp}/dace-extended-release.XXXXXX")"
trap 'rm -rf "${work}"' EXIT
src="${work}/src"
git init -q "${src}"
git -C "${src}" remote add fork "https://github.com/${FORK}.git"
if git -C "${src}" ls-remote --exit-code --tags fork 'refs/tags/extended-v*' >/dev/null; then
    git -C "${src}" fetch -q --depth 2 fork '+refs/tags/extended-v*:refs/tags/extended-v*'
fi
# The released spcl/dace commit of each tag is its release commit's parent.
last=""
since=""
current=""
current_prev=""
current_since=""
while read -r name; do
    [[ -n "${name}" ]] || continue
    parent="$(git -C "${src}" rev-parse "${name}^{commit}^")"
    if [[ "${parent}" == "${sha}" ]]; then
        current="${name}"
        current_prev="${last}"
        current_since="${since}"
    fi
    last="${name}"
    since="${parent}"
done < <(git -C "${src}" tag -l 'extended-v*' | sort -V)

resuming=0
has_gh_release=0
has_pypi=0
if [[ -n "${current}" ]]; then
    tag="${current}"
    version="${current#extended-v}"
    release="$(git -C "${src}" rev-parse "${current}^{commit}")"
    last="${current_prev}"
    since="${current_since}"
    if gh release view "${tag}" -R "${FORK}" >/dev/null 2>&1; then
        has_gh_release=1
    fi
    pypi_rc=0
    python3 - "${version}" <<'EOF' || pypi_rc=$?
import json
import sys
import urllib.error
import urllib.request

version = sys.argv[1]
url = f"https://pypi.org/pypi/dace-extended/{version}/json"
try:
    with urllib.request.urlopen(url, timeout=15) as resp:
        data = json.load(resp)
except urllib.error.HTTPError as exc:
    if exc.code == 404:
        sys.exit(2)
    raise
types = {entry.get("packagetype") for entry in data.get("urls", [])}
sys.exit(0 if {"bdist_wheel", "sdist"} <= types else 2)
EOF
    if [[ "${pypi_rc}" -eq 0 ]]; then
        has_pypi=1
    elif [[ "${pypi_rc}" -ne 2 ]]; then
        die "could not query PyPI for dace-extended ${version}"
    fi
    if ((has_gh_release && has_pypi)); then
        echo "${sha:0:9} is already ${FORK} ${current} (GitHub release and PyPI), nothing to release"
        exit 0
    fi
    resuming=1
    echo "resuming ${FORK} ${current} (${release:0:9}): tag exists, GitHub release=${has_gh_release}, PyPI=${has_pypi}"
fi

if ((skipci)); then
    echo "CI: gate skipped (--skip-ci); ${UPSTREAM} CI has not run on ${sha:0:9}"
else
    runs="$(gh run list -R "${UPSTREAM}" -c "${sha}" -L 100 --json workflowName,status,conclusion,createdAt)"
    [[ "$(jq length <<<"${runs}")" -gt 0 ]] || die "no ${UPSTREAM} CI run on ${sha:0:9}"
    required_json="$(printf '%s\n' "${REQUIRED_WORKFLOWS[@]}" | jq -R . | jq -s .)"
    open="$(jq -r --argjson running "${running}" --argjson required "${required_json}" '
        def latest($runs; $name):
            [$runs[] | select(.workflowName == $name)] | sort_by(.createdAt // "") | last;
        . as $all
        | (
            $required[] as $w
            | (latest($all; $w)) as $r
            | if $r == null then
                "  \($w): missing"
              elif ($r.status != "completed" and $running == 0)
                   or ($r.status == "completed" and $r.conclusion != "success") then
                "  \($w): \($r.status) \($r.conclusion)"
              else
                empty
              end
          ),
          (
            [$all[].workflowName] | unique[] as $w
            | select(($required | index($w)) == null)
            | (latest($all; $w)) as $r
            | select(($r.status != "completed" and $running == 0)
                  or ($r.status == "completed" and $r.conclusion != "success" and $r.conclusion != "skipped"))
            | "  \($w): \($r.status) \($r.conclusion)"
          )
    ' <<<"${runs}")"
    [[ -z "${open}" ]] || die "${UPSTREAM} CI on ${sha:0:9} is not green:"$'\n'"${open}"
    unfinished="$(jq --argjson required "${required_json}" '
        . as $all
        | [($required + [$all[].workflowName]) | unique[] as $w
           | ([$all[] | select(.workflowName == $w)] | sort_by(.createdAt // "") | last)
           | select(. != null and .status != "completed")] | length
    ' <<<"${runs}")"
    echo "CI: ${#REQUIRED_WORKFLOWS[@]} required ${UPSTREAM} workflows checked, none failed, ${unfinished} still running"
fi

if ((resuming)); then
    echo "tag: ${tag} (resuming; previous: ${last:-none})"
    git -C "${src}" checkout -q --detach "${release}"
    base="$(git -C "${src}" show "${sha}:dace/version.py" | sed -n 's/^__version__ = "\(.*\)"$/\1/p')"
    [[ -n "${base}" ]] || die "no __version__ in ${sha:0:9}:dace/version.py"
    echo "upstream DaCe version: ${base}"
    python3 - "${src}" "${version}" "${sha}" <<'EOF'
import pathlib
import re
import sys

root, version, commit = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
text = (root / "pyproject.toml").read_text()
if re.search(r'"[^"]* @ (git\+|https?://)', text):
    sys.exit("pyproject.toml: a direct URL is left, which PyPI refuses")
source = (root / "dace" / "version.py").read_text()
if f'__version__ = "{version}"' not in source or f'__commit__ = "{commit}"' not in source:
    sys.exit("dace/version.py: tagged commit does not match expected version and commit")
EOF
else
    if [[ -z "${last}" ]]; then
        version="1.0.0"
    else
        IFS=. read -r major minor patch _ <<<"${last#extended-v}"  # 1.2.1.post1 counts as 1.2.1
        if ((bump_minor)); then
            version="${major}.$((minor + 1)).0"
        else
            version="${major}.${minor}.$((patch + 1))"
        fi
    fi
    tag="extended-v${version}"
    echo "tag: ${tag} (previous: ${last:-none})"

    # The release commit: the head plus the PyPI metadata, nothing else.
    git -C "${src}" fetch -q --depth 1 "https://github.com/${UPSTREAM}.git" "${sha}"
    git -C "${src}" checkout -q --detach "${sha}"
    base="$(sed -n 's/^__version__ = "\(.*\)"$/\1/p' "${src}/dace/version.py")"
    [[ -n "${base}" ]] || die "no __version__ in dace/version.py"
    echo "upstream DaCe version: ${base}"
    python3 - "${src}" "${version}" "${sha}" <<'EOF'
import pathlib
import re
import sys

root, version, commit = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
text = (root / "pyproject.toml").read_text()
if re.search(r'"[^"]* @ (git\+|https?://)', text):
    sys.exit("pyproject.toml: a direct URL is left, which PyPI refuses")
# setuptools reads the package version from dace.__version__, so the two always agree; __commit__ names the spcl/dace
# commit released, which a PyPI install has no direct_url.json for (dependents key their caches on it).
module = root / "dace" / "version.py"
source, count = re.subn(r'^__version__ = "[^"]*"$', f'__version__ = "{version}"\n__commit__ = "{commit}"',
                        module.read_text(), flags=re.MULTILINE)
if count != 1 or source.count("__commit__") != 1:
    sys.exit("dace/version.py: expected one __version__ line and no __commit__")
module.write_text(source)
EOF
    git -C "${src}" -c user.name="$(git config user.name)" -c user.email="$(git config user.email)" commit -q -am \
        "dace-extended ${version}: PyPI metadata for ${UPSTREAM}@extended ${sha:0:9}" \
        -m "Version ${version} (dace.__version__) and dace.__commit__ ${sha}. Nothing else changes."
    release="$(git -C "${src}" rev-parse HEAD)"
fi
git -C "${src}" submodule update -q --init --depth 1
dist="${outdir:-${work}/dist}"
mkdir -p "${dist}"
(cd "${src}" && uv build -q -o "${dist}")
uvx twine check --strict "${dist}"/dace_extended-"${version}"*

notes="${work}/notes.md"
{
    echo "dace-extended ${version}: DaCe's extended branch at [${UPSTREAM}@extended \`${sha:0:9}\`](https://github.com/${UPSTREAM}/commit/${sha}),"
    echo "built on upstream DaCe ${base} (dace-extended ${version%.*}.x follows DaCe ${base}),"
    echo "on PyPI as [\`dace-extended\`](https://pypi.org/project/dace-extended/${version}/). The import name stays \`dace\`."
    echo "The release commit \`${release:0:9}\` changes only the package metadata (version and the released commit as \`dace.__commit__\`)."
    echo
    echo '```'
    echo "pip install dace-extended==${version}"
    echo '```'
    echo
    if ((skipci)); then
        echo "Released without the CI gate: GitHub Actions created no ${UPSTREAM} CI run on \`${sha:0:9}\` (outage)."
    elif ((unfinished == 0)); then
        echo "Every required ${UPSTREAM} CI workflow passed on \`${sha:0:9}\`."
    else
        echo "No ${UPSTREAM} CI workflow failed on \`${sha:0:9}\`; workflows still running at release time: ${unfinished}."
    fi
    if [[ -n "${changes}" ]]; then
        echo
        cat "${changes}"
    elif [[ -n "${since}" ]]; then
        echo
        echo "## Changes since ${last}"
        echo
        gh api "repos/${UPSTREAM}/compare/${since}...${sha}" \
            -q '.commits[] | "- " + (.commit.message | split("\n")[0]) + " (" + .sha[0:9] + ")"'
    fi
} >"${notes}"
cat "${notes}"
if ((dry)); then
    if ((resuming)); then
        echo "dry run: would resume ${tag} (${release:0:9}); GitHub release=${has_gh_release}, PyPI=${has_pypi}"
    else
        echo "dry run: nothing pushed; rerun without --dry-run to release ${tag} (${release:0:9})"
    fi
    exit 0
fi

if ((!resuming)); then
    # Both branches first take spcl/dace's heads, so the fork holds the release commit's parent before the push.
    for branch in main extended; do
        gh repo sync "${FORK}" --source "${UPSTREAM}" --branch "${branch}" --force
    done
    git -C "${src}" push -q --force fork "${release}:refs/heads/extended"
    git -C "${src}" tag -a "${tag}" -m "dace-extended ${version}" "${release}"
    git -C "${src}" push -q fork "refs/tags/${tag}"
else
    fork_ext="$(git ls-remote "https://github.com/${FORK}.git" refs/heads/extended | cut -f1)"
    [[ "${fork_ext}" == "${release}" ]] || git -C "${src}" push -q --force fork "${release}:refs/heads/extended"
fi
if ((!has_gh_release)); then
    gh release create "${tag}" -R "${FORK}" --verify-tag --title "dace-extended ${version}" --notes-file "${notes}" \
        "${dist}"/dace_extended-"${version}"*
    echo "released https://github.com/${FORK}/releases/tag/${tag} (${release})"
else
    echo "GitHub release https://github.com/${FORK}/releases/tag/${tag} already exists"
fi
if ((!has_pypi)); then
    TWINE_USERNAME="${TWINE_USER}" TWINE_PASSWORD="${TWINE_TOKEN}" \
        uvx twine upload --skip-existing --non-interactive "${dist}"/dace_extended-"${version}"*
    echo "uploaded https://pypi.org/project/dace-extended/${version}/"
else
    echo "PyPI release https://pypi.org/project/dace-extended/${version}/ already exists"
fi
