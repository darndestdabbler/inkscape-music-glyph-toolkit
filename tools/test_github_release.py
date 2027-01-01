"""Tests for tools/github_release.py; urlopen is mocked, so nothing reaches GitHub.

RUN (from the repository root):
  python -X utf8 -m pytest -q tools/test_github_release.py
"""
import io
import json
import os
import sys
import urllib.error

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import github_release  # noqa: E402

FEED = 'https://api.github.com/repos/owner/repo'
TOKEN = 'ghp_secret-token-value'
UPLOAD = 'https://uploads.github.com/repos/owner/repo/releases/7/assets{?name,label}'


class Response:
    def __init__(self, status, body):
        self.status, self.body = status, json.dumps(body).encode('utf-8')

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def http_error(url, code, message):
    return urllib.error.HTTPError(url, code, 'error', {},
                                  io.BytesIO(json.dumps({'message': message}).encode('utf-8')))


@pytest.fixture
def github(monkeypatch):
    """Replace urlopen with a list of answers; record each request sent."""
    sent, answers = [], []

    def urlopen(request, timeout):
        assert timeout == github_release.TIMEOUT_SECONDS
        sent.append(request)
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(github_release.urllib.request, 'urlopen', urlopen)
    return sent, answers


class TestReleaseVersion:
    def test_reads_version_json(self, tmp_path):
        (tmp_path / 'version.json').write_text('{ "version": "9.8.7" }', encoding='utf-8')
        assert github_release.release_version(str(tmp_path)) == '9.8.7'

    def test_repository_version(self):
        with open(os.path.join(github_release.ROOT, 'version.json'), encoding='utf-8') as f:
            assert github_release.release_version() == json.load(f)['version']


class TestHeadCommit:
    def test_is_a_full_sha(self):
        sha = github_release.head_commit()
        assert len(sha) == 40 and all(c in '0123456789abcdef' for c in sha)

    def test_outside_a_repository_raises(self, tmp_path):
        with pytest.raises(github_release.ReleaseError, match='git rev-parse HEAD failed'):
            github_release.head_commit(str(tmp_path))


class TestCall:
    def test_sends_token_and_api_headers(self, github):
        sent, answers = github
        answers.append(Response(200, {'ok': True}))
        assert github_release.call('GET', f'{FEED}/releases', TOKEN) == (200, {'ok': True})
        request = sent[0]
        assert request.get_method() == 'GET'
        assert request.get_header('Authorization') == f'Bearer {TOKEN}'
        assert request.get_header('Accept') == 'application/vnd.github+json'

    def test_http_error_carries_status_and_message(self, github):
        github[1].append(http_error(f'{FEED}/releases', 401, 'Bad credentials'))
        with pytest.raises(github_release.ReleaseError,
                           match=r'POST .*/releases returned 401: Bad credentials'):
            github_release.call('POST', f'{FEED}/releases', TOKEN, b'{}')


class TestFindOrCreateRelease:
    def test_creates_the_release_for_the_commit(self, github):
        sent, answers = github
        answers.append(Response(201, {'id': 7, 'upload_url': UPLOAD}))
        release = github_release.find_or_create_release(FEED, TOKEN, 'v1.1.0', 'abc123')
        assert release['id'] == 7
        assert sent[0].full_url == f'{FEED}/releases'
        body = json.loads(sent[0].data)
        assert body['tag_name'] == 'v1.1.0' and body['target_commitish'] == 'abc123'
        assert body['name'] == 'Music Glyph Toolkit 1.1.0'

    def test_existing_release_is_found_by_tag(self, github):
        sent, answers = github
        answers.extend([http_error(f'{FEED}/releases', 422, 'Validation Failed'),
                        Response(200, {'id': 7, 'upload_url': UPLOAD})])
        assert github_release.find_or_create_release(FEED, TOKEN, 'v1.1.0', 'abc')['id'] == 7
        assert sent[1].get_method() == 'GET'
        assert sent[1].full_url == f'{FEED}/releases/tags/v1.1.0'

    def test_422_with_no_release_raises_the_create_error(self, github):
        github[1].extend([http_error(f'{FEED}/releases', 422, 'Validation Failed'),
                          http_error(f'{FEED}/releases/tags/v1.1.0', 404, 'Not Found')])
        with pytest.raises(github_release.ReleaseError, match='422: Validation Failed'):
            github_release.find_or_create_release(FEED, TOKEN, 'v1.1.0', 'abc')

    def test_other_failure_raises(self, github):
        sent, answers = github
        answers.append(http_error(f'{FEED}/releases', 403, 'Resource not accessible'))
        with pytest.raises(github_release.ReleaseError, match='403: Resource not accessible'):
            github_release.find_or_create_release(FEED, TOKEN, 'v1.1.0', 'abc')
        assert len(sent) == 1


class TestUploadAsset:
    def test_posts_the_zip_to_the_upload_url(self, github, tmp_path):
        sent, answers = github
        zip_path = tmp_path / 'inkscape-music-glyph-toolkit-1.1.0.zip'
        zip_path.write_bytes(b'PK\x03\x04zip')
        answers.append(Response(201, {'browser_download_url': 'https://github.com/dl/x.zip'}))
        url = github_release.upload_asset({'upload_url': UPLOAD}, str(zip_path), TOKEN)
        assert url == 'https://github.com/dl/x.zip'
        assert sent[0].full_url == ('https://uploads.github.com/repos/owner/repo/releases/7/assets'
                                    '?name=inkscape-music-glyph-toolkit-1.1.0.zip')
        assert sent[0].data == b'PK\x03\x04zip'
        assert sent[0].get_header('Content-type') == 'application/zip'


class TestMain:
    def test_creates_uploads_and_prints_the_url(self, github, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(github_release, 'head_commit', lambda: 'abc123')
        monkeypatch.setattr(github_release, 'release_version', lambda: '1.1.0')
        zip_path = tmp_path / 'a.zip'
        zip_path.write_bytes(b'zip')
        github[1].extend([Response(201, {'upload_url': UPLOAD}),
                          Response(201, {'browser_download_url': 'https://github.com/dl/a.zip'})])
        assert github_release.main([str(zip_path), FEED + '/', TOKEN]) == 0
        out = capsys.readouterr()
        assert out.out.strip() == 'v1.1.0: https://github.com/dl/a.zip'
        assert github[0][0].full_url == f'{FEED}/releases'

    def test_failure_exits_1_without_printing_the_token(self, github, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(github_release, 'head_commit', lambda: 'abc123')
        github[1].append(http_error(f'{FEED}/releases', 401, 'Bad credentials'))
        assert github_release.main([str(tmp_path / 'a.zip'), FEED, TOKEN]) == 1
        out = capsys.readouterr()
        assert 'Bad credentials' in out.err
        assert TOKEN not in out.out + out.err

    def test_wrong_arguments_exit_2(self, capsys):
        assert github_release.main(['only-one']) == 2
        assert 'usage' in capsys.readouterr().err
