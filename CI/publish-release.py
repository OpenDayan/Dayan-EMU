import json
import os
from pathlib import Path
import sys
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import Request, urlopen


def request(url, method='GET', data=None, allow_missing=False, headers=None):
    req = Request(url, data=data, headers=headers or {}, method=method)
    req.add_unredirected_header('JOB-TOKEN', os.environ['CI_JOB_TOKEN'])
    try:
        return urlopen(req, timeout=120)
    except HTTPError as error:
        with error:
            if error.code == 404 and allow_missing:
                return None
            detail = error.read(1024).decode(errors='replace').strip()
            raise RuntimeError(f'{method} {url}: HTTP {error.code} {detail}') from error


def post_json(url, payload):
    data = json.dumps(payload).encode()
    with request(url, 'POST', data, headers={'Content-Type': 'application/json'}):
        pass


def publish_file(path, url):
    with path.open('rb') as source:
        remote = request(url, allow_missing=True)
        if remote is None:
            headers = {'Content-Type': 'application/octet-stream',
                       'Content-Length': str(path.stat().st_size)}
            with request(url, 'PUT', source, headers=headers):
                print(f'Uploaded {path.name}')
            return

        # A retry can reuse an upload only when it matches the build artifact.
        with remote:
            while chunk := source.read(1024 * 1024):
                if chunk != remote.read(len(chunk)):
                    raise RuntimeError(f'Package already contains different content for {path.name}')
            if remote.read(1):
                raise RuntimeError(f'Package already contains different content for {path.name}')
        print(f'Reused {path.name}')


def publish_release(tag, releases, links):
    release_url = f'{releases}/{quote(tag, safe="")}'
    response = request(release_url, allow_missing=True)
    if response is None:
        post_json(releases, {
            'tag_name': tag,
            'name': f'Dayan Simulator {tag}',
            'description': ('Dayan functional and performance simulators for Linux, '
                            'SHA-256 checksums and performance profiles.'),
            'assets': {'links': links},
        })
        return

    with response:
        existing = {link['name']: link['url'] for link in json.load(response)['assets']['links']}
    for link in links:
        name = link['name']
        if name not in existing:
            post_json(f'{release_url}/assets/links', link)
        elif existing[name] != link['url']:
            raise RuntimeError(f'Release already links {name} to {existing[name]}')


def main(directory):
    tag = os.environ['CI_COMMIT_TAG']
    files = []
    for variant in ('', '-perf'):
        pattern = f'dayan-sim-{tag}{variant}-linux-*.tar.gz'
        archives = list(directory.glob(pattern))
        if len(archives) != 1:
            raise RuntimeError(f'Expected one archive matching {pattern} in {directory}')
        archive = archives[0]
        checksum = archive.with_name(f'{archive.name}.sha256')
        if not checksum.is_file():
            raise RuntimeError(f'Missing checksum {checksum}')
        files.extend((archive, checksum))

    profiles = sorted((directory / 'perf-profiles').glob('*.json'))
    for name in ('small-1c2t.json', 'profile.schema.json'):
        if not any(path.name == name and path.is_file() for path in profiles):
            raise RuntimeError(f'Missing performance profile asset {name}')
    files.extend(profiles)

    project = f'{os.environ["CI_API_V4_URL"]}/projects/{os.environ["CI_PROJECT_ID"]}'
    package = f'{project}/packages/generic/dayan-sim/{quote(tag, safe="")}'
    links = []
    for path in files:
        url = f'{package}/{quote(path.name, safe="")}'
        publish_file(path, url)
        links.append({'name': path.name, 'url': url, 'direct_asset_path': f'/{path.name}',
                      'link_type': 'package'})

    publish_release(tag, f'{project}/releases', links)
    print(f'Published {os.environ["CI_PROJECT_URL"]}/-/releases/{quote(tag, safe="")}')


if __name__ == '__main__':
    try:
        main(Path(sys.argv[1]))
    except (OSError, RuntimeError) as error:
        sys.exit(str(error))
