"""Prepare public-domain Thingi10K presets for Pages or a local preview."""
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile
from io import BytesIO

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
        data = local.read_bytes() if local.exists() else urlopen(url, timeout=90).read()
        with ZipFile(BytesIO(data)) as z:
            (site / name).write_bytes(z.read(name))
