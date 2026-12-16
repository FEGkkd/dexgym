"""Write resolution variants of relation_dino_v1's renderer (tagged_view N, mesh_render) with absolute data paths.
Rendering logic is unchanged; only the pixel count of the fixed 0.20 m window differs."""
from pathlib import Path
E = Path("/home/ubuntu/dexgym/tools/s0_rgb_qz_20261216/relation_dino_v1/entry"); B = Path(__file__).resolve().parent
for n in (224, 160, 112, 96, 64):
    tv = (E/"tagged_view.py").read_text()
    assert "N = 224\n" in tv and 'Path(__file__).with_name("tags.npy")' in tv
    tv = tv.replace("N = 224\n", f"N = {n}\n").replace('Path(__file__).with_name("tags.npy")', f'Path("{E}/tags.npy")')
    (B/f"tv{n}.py").write_text(tv)
    mr = (E/"mesh_render.py").read_text()
    assert "from tagged_view import" in mr and 'Path(__file__).resolve().parents[1]/"data/scene.mjb"' in mr
    mr = mr.replace("from tagged_view import", f"from tv{n} import").replace('Path(__file__).resolve().parents[1]/"data/scene.mjb"', f'Path("{E.parent}/data/scene.mjb")')
    # The rasteriser clips to the hard-coded 224 image (wp.min(223, ...)); at other sizes that writes outside
    # the depth buffer (wraps into neighbouring rows/images). Clip to this size instead.
    assert mr.count("wp.min(223,") == 2
    mr = mr.replace("wp.min(223,", f"wp.min({n - 1},")
    (B/f"mr{n}.py").write_text(mr)
print("ok")
