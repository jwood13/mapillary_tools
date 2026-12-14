# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD license found in the
# LICENSE file in the root directory of this source tree.

import shutil
import subprocess
from pathlib import Path

import pytest

from mapillary_tools import gopro360
from mapillary_tools.ffmpeg import Probe


def _streams(*sizes):
    return [
        {"index": i, "codec_type": "video", "width": w, "height": h}
        for i, (w, h) in enumerate(sizes)
    ]


def test_probe_gopro_eac_streams():
    pair = Probe({"streams": _streams((4096, 1344), (4096, 1344))})
    found = pair.probe_gopro_eac_streams()
    assert found is not None
    assert [s["index"] for s in found] == [0, 1]

    assert Probe({"streams": _streams((4096, 1344))}).probe_gopro_eac_streams() is None
    assert (
        Probe(
            {"streams": _streams((3840, 2160), (3840, 2160))}
        ).probe_gopro_eac_streams()
        is None
    )


def test_equirect_size():
    # MAX 5.6K and MAX2 timelapse tracks
    assert gopro360.equirect_size(1344) == (5376, 2688)


def test_stitch_filter_graph_drops_the_lens_overlap():
    graph = gopro360.stitch_filter_graph(0, 5, 4096, 1344, pre_filter="fps=1/2")
    assert graph.startswith("[0:0]fps=1/2,")
    assert "[0:5]fps=1/2," in graph
    # side face 1376 wide, 2 * 32 duplicated columns about its middle
    assert "crop=656:1344:0:0" in graph
    assert "crop=656:1344:720:0" in graph
    assert "crop=1344:1344:1376:0" in graph
    assert "v360=input=eac:output=e:interp=cubic:w=5376:h=2688" in graph
    assert graph.rstrip().endswith("[equirect]")


def test_add_gpano_xmp(tmp_path: Path):
    from PIL import Image

    image_path = tmp_path / "x.jpg"
    Image.new("RGB", (16, 8)).save(image_path)
    gopro360.add_gpano_xmp(image_path, 16, 8)
    data = image_path.read_bytes()
    assert gopro360.XMP_HEADER in data
    assert b'GPano:ProjectionType="equirectangular"' in data
    assert b'GPano:FullPanoWidthPixels="16"' in data
    # still a readable JPEG
    assert Image.open(image_path).size == (16, 8)


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_stitch_runs_in_ffmpeg(tmp_path: Path):
    # two small synthetic EAC tracks (3K layout) -> one 2:1 frame
    graph = gopro360.stitch_filter_graph(0, 1, 2272, 736)
    graph = graph.replace("[0:1]", "[1:0]")
    out = tmp_path / "eq.png"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=2272x736:duration=0.1",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=2272x736:duration=0.1",
            "-filter_complex",
            graph,
            "-map",
            "[equirect]",
            "-frames:v",
            "1",
            str(out),
        ],
        check=True,
    )
    from PIL import Image

    assert Image.open(out).size == (2944, 1472)
