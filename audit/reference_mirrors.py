#!/usr/bin/env python
"""Which version of the 15 LOLv1 test references do public copies of LOLv1 carry?

Downloads the 15 test references from public Hugging Face copies of LOLv1 (single files, or only the needed members
of a zip archive, read by HTTP range requests) into --work, and compares each, by the SHA-256 of its decoded RGB
pixels, with the two versions of audit/reference_versions.py: LOLv1's own (our copy, the official release) and
LOLv2-Real's version of the same image.

    python audit/reference_mirrors.py --data <LLIE_DATASETS> --work <empty folder> --output audit/reference_mirrors.json
"""
import argparse
import hashlib
import io
import json
import os
import urllib.request
import zipfile

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HF = 'https://huggingface.co/datasets/{}/resolve/main/{}'
# (repository, kind, location): 'files' = folder of the 15 references, 'zip' = archive and folder inside it
MIRRORS = [('ishicode/low-light-dataset', 'files', 'test/high'),
           ('bainianzzz/lolv1', 'files', 'val/target'),
           ('okita-souji/LOLv1', 'zip', ('test.zip', 'test/high/')),
           ('geekyrakshit/LoL-Dataset', 'zip', ('lol_dataset.zip', 'lol_dataset/eval15/high/'))]


class HttpFile(io.RawIOBase):
    """read-only seekable file over HTTP range requests"""
    def __init__(self, url):
        r = urllib.request.urlopen(urllib.request.Request(url, method='HEAD'))
        self.url, self.size, self.pos = r.geturl(), int(r.headers['Content-Length']), 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size or not len(b):
            return 0
        end = min(self.size, self.pos + len(b)) - 1
        data = urllib.request.urlopen(urllib.request.Request(self.url, headers={'Range': f'bytes={self.pos}-{end}'})).read()
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def pixel_hash(path):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(Image.open(path).convert('RGB'))).tobytes()).hexdigest()


def fetch(repo, kind, where, names, out):
    os.makedirs(out, exist_ok=True)
    if kind == 'files':
        for n in names:
            urllib.request.urlretrieve(HF.format(repo, f'{where}/{n}'), os.path.join(out, n))
    else:
        archive, prefix = where
        z = zipfile.ZipFile(io.BufferedReader(HttpFile(HF.format(repo, archive)), 1 << 16))
        for n in names:
            with open(os.path.join(out, n), 'wb') as fh:
                fh.write(z.read(prefix + n))


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--data', required=True)
    p.add_argument('--work', required=True)
    p.add_argument('--output', required=True)
    a = p.parse_args()
    images = json.load(open(os.path.join(ROOT, 'audit', 'reference_versions.json')))['images']
    names = [x['file'] for x in images]
    v1 = {x['file']: pixel_hash(os.path.join(a.data, 'LOLdataset', 'eval15', 'high', x['file'])) for x in images}
    v2 = {x['file']: pixel_hash(os.path.join(a.data, 'LOL-v2', 'Real_captured', x['v2_reference'])) for x in images}
    out = {}
    for repo, kind, where in MIRRORS:
        folder = os.path.join(a.work, repo.replace('/', '__'))
        fetch(repo, kind, where, names, folder)
        version = {n: 'LOLv1' if pixel_hash(os.path.join(folder, n)) == v1[n]
                   else 'LOLv2-Real' if pixel_hash(os.path.join(folder, n)) == v2[n] else 'other' for n in names}
        counts = {k: sum(v == k for v in version.values()) for k in ('LOLv1', 'LOLv2-Real', 'other')}
        out[repo] = {'source': HF.format(repo, where if kind == 'files' else where[0]), 'counts': counts, 'per_image': version}
        print(f'{repo:30s} {counts}')
    json.dump(out, open(a.output, 'w'), indent=1)


if __name__ == '__main__':
    main()
