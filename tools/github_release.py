#!/usr/bin/env python3
"""Upload a release zip to the GitHub Releases page.

    python tools/github_release.py <artifact> <feed> <token>

The release session's push runs this. <feed> is the repository's API URL
(https://api.github.com/repos/<owner>/<repo>) and <token> a token with
contents:write on it. The router passes the token only in argv; gh reads a
token only from its environment, and curl cannot chain the two calls a
release takes. This script, standard library only, makes both: it creates
the release v<version> (version.json) for the HEAD commit, GitHub making
the tag, or finds it when it already exists, then uploads the artifact.
Any failure exits 1 with GitHub's message. The token is never printed.
"""
import json
import os
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TIMEOUT_SECONDS = 120


class ReleaseError(Exception):
    """A step of the release failed; the message says which, and why."""


def release_version(root=ROOT):
    """The version in root/version.json."""
    with open(os.path.join(root, 'version.json'), encoding='utf-8') as f:
        return json.load(f)['version']


def head_commit(root=ROOT):
    """The full SHA of HEAD in root."""
    result = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root,
                            capture_output=True, text=True, timeout=60)
    if result.returncode != 0:
        raise ReleaseError(f"git rev-parse HEAD failed: {result.stderr.strip()}")
    return result.stdout.strip()


def call(method, url, token, data=None, content_type='application/json'):
    """Send one GitHub API request; return (status, parsed JSON body).

    Raises:
        ReleaseError: on an HTTP error, carrying its status and GitHub's message.
    """
    request = urllib.request.Request(url, data=data, method=method, headers={
        'Accept': 'application/vnd.github+json',
        'Authorization': f'Bearer {token}',
        'X-GitHub-Api-Version': '2022-11-28',
        'User-Agent': 'github-release-script',
        'Content-Type': content_type,
    })
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            return response.status, json.loads(response.read() or b'{}')
    except urllib.error.HTTPError as error:
        body = error.read().decode('utf-8', 'replace')
        try:
            message = json.loads(body).get('message', body)
        except ValueError:
            message = body
        raise ReleaseError(f"{method} {url.split('?')[0]} returned {error.code}: {message}") from None


def find_or_create_release(feed, token, tag, target):
    """The release for tag: created for target, or the existing one."""
    body = json.dumps({'tag_name': tag, 'target_commitish': target,
                       'name': f'Music Glyph Toolkit {tag.lstrip("v")}',
                       'body': 'See CHANGELOG.md for what changed.'}).encode('utf-8')
    try:
        return call('POST', f'{feed}/releases', token, body)[1]
    except ReleaseError as created:
        # 422: the release (or its tag) already exists; take that release
        if ' returned 422:' not in str(created):
            raise
        try:
            return call('GET', f'{feed}/releases/tags/{urllib.parse.quote(tag)}', token)[1]
        except ReleaseError:
            raise created from None


def upload_asset(release, artifact, token):
    """Upload artifact to release; return the asset's download URL."""
    upload = release['upload_url'].split('{')[0]
    name = os.path.basename(artifact)
    with open(artifact, 'rb') as f:
        data = f.read()
    url = f'{upload}?name={urllib.parse.quote(name)}'
    return call('POST', url, token, data, content_type='application/zip')[1]['browser_download_url']


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 3:
        print("usage: github_release.py <artifact> <feed> <token>", file=sys.stderr)
        return 2
    artifact, feed, token = args
    try:
        tag = f'v{release_version()}'
        release = find_or_create_release(feed.rstrip('/'), token, tag, head_commit())
        print(f"{tag}: {upload_asset(release, artifact, token)}")
    except (ReleaseError, OSError, KeyError, ValueError) as error:
        print(f"github_release: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
