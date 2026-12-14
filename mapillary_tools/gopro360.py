# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the BSD license found in the
# LICENSE file in the root directory of this source tree.

"""
Stitch GoPro MAX / MAX2 ``.360`` videos to equirectangular frames.

A ``.360`` file stores the six faces of an equi-angular cubemap (EAC) in two
video tracks of the same size::

    track A:  [ LEFT | FRONT | RIGHT ]   (upright)
    track B:  [ DOWN | BACK  | TOP   ]   (each face rotated 90 degrees)

Sampling only one track (the highest resolution stream, as before) gives a 3:1
strip with a third of the sphere missing. Each track is ``side | height | side``
pixels wide, and each side face carries ``2 * blend`` duplicated columns in its
middle where the two lenses meet. Geometry from trek-view/max2sphere:

* 5.6K: 4096x1344 per track, blend 32 -> 5376x2688 equirectangular
  (GoPro MAX 5.6K and MAX2 timelapse .360 files both use this size)
* 3K:   2272x736 per track,  blend 16 -> 2944x1472 equirectangular

Other sizes (e.g. GoPro MAX2) fall back to ``blend = (side - height) / 2``.
The graph drops the overlap (a hard cut at the lens stitch line), rebuilds the standard 3x2 EAC layout, which
ffmpeg's v360 filter reads as it is (no face needs turning), and reprojects.
"""

from __future__ import annotations

import struct
import typing as T
from pathlib import Path

# (width, height) of a track -> blend width, from max2sphere's frame templates
KNOWN_BLEND = {
    (4096, 1344): 32,
    (2272, 736): 16,
}

XMP_HEADER = b"http://ns.adobe.com/xap/1.0/\x00"


def is_eac_pair(streams: T.Sequence[T.Mapping[str, T.Any]]) -> bool:
    """
    Whether the video streams are the two EAC tracks of a GoPro .360 video:
    exactly two streams of the same size, about 3:1

    >>> s = {"width": 4096, "height": 1344}
    >>> is_eac_pair([s, dict(s)])
    True
    >>> is_eac_pair([s, {"width": 1920, "height": 1080}])
    False
    >>> is_eac_pair([{"width": 3840, "height": 1920}] * 2)
    False
    """
    if len(streams) != 2:
        return False
    a, b = streams
    w, h = a.get("width") or 0, a.get("height") or 0
    if not w or not h or (w, h) != (b.get("width"), b.get("height")):
        return False
    return 2.8 <= w / h <= 3.2 and (w - h) % 2 == 0


def blend_width(width: int, height: int) -> int:
    """
    >>> blend_width(4096, 1344)
    32
    >>> blend_width(6016, 2000)
    4
    """
    known = KNOWN_BLEND.get((width, height))
    if known is not None:
        return known
    return max(0, ((width - height) // 2 - height) // 2)


def equirect_size(height: int) -> tuple[int, int]:
    return 4 * height, 2 * height


def _side_face(
    src1: str, src2: str, x0: int, side: int, face: int, blend: int, tag: str
) -> list[str]:
    """
    One side face: the duplicated columns about the lens stitch line are
    dropped and the two lenses joined with a hard cut, then scaled to a square
    """
    half = side // 2 - blend
    resume = side // 2 + blend
    return [
        f"{src1}crop={half}:{face}:{x0}:0[{tag}l]",
        f"{src2}crop={side - resume}:{face}:{x0 + resume}:0[{tag}r]",
        f"[{tag}l][{tag}r]hstack=inputs=2,scale={face}:{face}[{tag}]",
    ]


def stitch_filter_graph(
    stream_a: int | str,
    stream_b: int | str,
    width: int,
    height: int,
    pre_filter: str = "",
    out: str = "equirect",
) -> str:
    """
    A filter_complex graph from the two tracks of input 0 to one
    equirectangular output pad. pre_filter (fps=... or select=...) is applied to
    each track before stitching so that only the sampled frames are stitched;
    it selects the same frames in both, whose frame numbers and timestamps are
    the same.
    """
    side = (width - height) // 2
    face = height
    blend = blend_width(width, height)
    pre = f"{pre_filter}," if pre_filter else ""
    lines: list[str] = []
    for name, stream in (("A", stream_a), ("B", stream_b)):
        n = [f"[{name}{i}]" for i in range(5)]
        lines.append(f"[0:{stream}]{pre}format=yuv420p,split=5{''.join(n)}")
        lines += _side_face(n[0], n[1], 0, side, face, blend, f"{name}L")
        lines.append(f"{n[2]}crop={face}:{face}:{side}:0[{name}C]")
        lines += _side_face(n[3], n[4], side + face, side, face, blend, f"{name}R")
        lines.append(f"[{name}L][{name}C][{name}R]hstack=inputs=3[{name}row]")
    ew, eh = equirect_size(height)
    lines.append(
        "[Arow][Brow]vstack=inputs=2,"
        f"v360=input=eac:output=e:interp=cubic:w={ew}:h={eh},setsar=1[{out}]"
    )
    return ";\n".join(lines)


def gpano_xmp(width: int, height: int) -> bytes:
    xml = (
        '<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>\n'
        '<x:xmpmeta xmlns:x="adobe:ns:meta/">\n'
        ' <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">\n'
        '  <rdf:Description rdf:about=""\n'
        '   xmlns:GPano="http://ns.google.com/photos/1.0/panorama/"\n'
        '   GPano:ProjectionType="equirectangular"\n'
        '   GPano:UsePanoramaViewer="True"\n'
        f'   GPano:FullPanoWidthPixels="{width}"\n'
        f'   GPano:FullPanoHeightPixels="{height}"\n'
        f'   GPano:CroppedAreaImageWidthPixels="{width}"\n'
        f'   GPano:CroppedAreaImageHeightPixels="{height}"\n'
        '   GPano:CroppedAreaLeftPixels="0"\n'
        '   GPano:CroppedAreaTopPixels="0"/>\n'
        " </rdf:RDF>\n"
        "</x:xmpmeta>\n"
        '<?xpacket end="w"?>'
    )
    return xml.encode("utf-8")


def add_gpano_xmp(image_path: Path, width: int, height: int) -> None:
    """
    Mark a stitched sample as an equirectangular panorama, inserting an XMP
    APP1 segment after the JPEG's APP0/APP1 headers. The EXIF written later
    by ExifEdit (piexif) replaces only the EXIF segment and keeps this one.
    """
    data = image_path.read_bytes()
    if data[:2] != b"\xff\xd8":
        return
    payload = XMP_HEADER + gpano_xmp(width, height)
    segment = b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload
    pos = 2
    while pos + 4 <= len(data) and data[pos] == 0xFF and data[pos + 1] in (0xE0, 0xE1):
        (length,) = struct.unpack(">H", data[pos + 2 : pos + 4])
        pos += 2 + length
    image_path.write_bytes(data[:pos] + segment + data[pos:])
