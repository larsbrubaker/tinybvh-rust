"""Prepare public-domain Thingi10K presets for Pages or a local preview."""
from pathlib import Path
from time import sleep
from urllib.error import HTTPError
from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO


def download(url):
    # Concurrent Pages and WebGPU builds can hit the raw host's connection cap.
    for attempt in range(4):
        try:
            with urlopen(url, timeout=90) as response:
                return response.read()
        except HTTPError as error:
            error.close()
            if error.code not in (429, 500, 502, 503, 504) or attempt == 3:
                raise
            delay = 2 ** (attempt + 1)
            print(f"HTTP {error.code} for {url}, retrying in {delay}s", flush=True)
            sleep(delay)


site = Path(__file__).resolve().parent / "site"
site.mkdir(exist_ok=True)
for repo, revision, ids in [
    (1, "2d6f82c6f7934f23b051daf2b19e918c62d30d7b", [41909, 80105, 40261, 45809]),
    (3, "626090c1a0bca7e31fe6c1cb5aede8541b16a7b7", [1716279]),
]:
    for model in ids:
        name = f"{model}.stl"
        project = f"Thingi10K-meshes-{repo}"
        archive = f"meshes/{name}.zip"
        local = site.parents[2] / "Thingi10K/meshes" / project / archive
        url = f"https://raw.githubusercontent.com/larsbrubaker/{project}/{revision}/{archive}"
        data = local.read_bytes() if local.exists() else download(url)
        with ZipFile(BytesIO(data)) as z:
            (site / name).write_bytes(z.read(name))
