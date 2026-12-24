"""Makes the hex sticker in two colour versions, from one drawing: a skip
connection, two layers in a row and a line that goes around them.

    python data-raw/make-logo.py

Writes logo.svg and logo.png (1036 x 1200) of the version in PACKAGE to
man/figures/, for the README and the site, and the other one next to this
script. Its favicons go to pkgdown/favicon/: without them, pkgdown sends the
logo to an outside web service that makes them.

Needs fontTools, Pillow, the Bahnschrift font (it comes with Windows), and R's
rsvg. After targetfy's make-logo.py.
"""
import json
import math
import shutil
import subprocess
from pathlib import Path

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer
from PIL import Image

PACKAGE = "family"
COLOURS = {
    # As targetsboard and targetfy
    "family": dict(top="#26354F", bottom="#141C2B", accent="#3CC8B4", ink="#EEF3F9"),
    # As torch and luz
    "torchverse": dict(top="#5E1E91", bottom="#782185", accent="#EE4C2C", ink="#FFFFFF"),
}

HERE = Path(__file__).parent
FIGURES = HERE.parent / "man/figures"
FAVICONS = HERE.parent / "pkgdown/favicon"
W, H = 518, 600


def hexagon(r):
    """Pointy-top hexagon around the centre, as SVG points."""
    angles = [math.radians(60 * k - 90) for k in range(6)]
    return " ".join(f"{W / 2 + r * math.cos(a):.2f},{H / 2 + r * math.sin(a):.2f}" for a in angles)


def text_path(text, size, baseline, tracking):
    """The text in Bahnschrift SemiBold as one path, centred. tracking is in em."""
    font = instancer.instantiateVariableFont(TTFont("C:/Windows/Fonts/bahnschrift.ttf"), {"wght": 600})
    upem, widths, glyphs = font["head"].unitsPerEm, font["hmtx"], font.getGlyphSet()
    scale = size / upem
    names = [font.getBestCmap()[ord(c)] for c in text]
    x = W / 2 / scale - (sum(widths[n][0] for n in names) + tracking * upem * (len(names) - 1)) / 2
    parts = []
    for n in names:
        pen = SVGPathPen(glyphs)
        # Fonts have y upwards: flip.
        glyphs[n].draw(TransformPen(pen, (scale, 0, 0, -scale, x * scale, baseline)))
        parts.append(pen.getCommands())
        x += widths[n][0] + tracking * upem
    return " ".join(parts)


def sticker(top, bottom, accent, ink):
    y = 265
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
  <defs>
    <linearGradient id="bg" x1="0" y1="0" x2="0.35" y2="1">
      <stop offset="0" stop-color="{top}"/>
      <stop offset="1" stop-color="{bottom}"/>
    </linearGradient>
    <radialGradient id="glow" cx="0.5" cy="0.4" r="0.55">
      <stop offset="0" stop-color="{accent}" stop-opacity="0.18"/>
      <stop offset="1" stop-color="{accent}" stop-opacity="0"/>
    </radialGradient>
  </defs>

  <!-- Hexagon: rim, glow behind the drawing, and a faint line inside the rim -->
  <polygon points="{hexagon(282)}" fill="url(#bg)" stroke="{accent}" stroke-width="16" stroke-linejoin="round"/>
  <polygon points="{hexagon(262)}" fill="url(#glow)"/>
  <polygon points="{hexagon(262)}" fill="none" stroke="#FFFFFF" stroke-opacity="0.09" stroke-width="2" stroke-linejoin="round"/>

  <!-- The way through the layers, and the one around them -->
  <path d="M105,{y}H413M105,{y}C130,{y - 150} 388,{y - 150} 413,{y}" fill="none" stroke="{ink}" stroke-width="9" stroke-linecap="round" stroke-linejoin="round"/>
  <g fill="{accent}" stroke="{ink}" stroke-width="7">
    <rect x="181" y="{y - 37}" width="62" height="74" rx="12"/>
    <rect x="281" y="{y - 37}" width="62" height="74" rx="12"/>
  </g>
  <g fill="{accent}" stroke="{ink}" stroke-width="6">
    <circle cx="105" cy="{y}" r="22"/>
    <circle cx="413" cy="{y}" r="22"/>
  </g>

  <!-- The name, as outlines -->
  <path d="{text_path("torchviewr", size=70, baseline=440, tracking=0.02)}" fill="{ink}"/>
</svg>
"""


for version, colours in COLOURS.items():
    svg = FIGURES / "logo.svg" if version == PACKAGE else HERE / f"logo-{version}.svg"
    svg.write_text(sticker(**colours), encoding="utf-8", newline="\n")
    png = svg.with_suffix(".png")
    subprocess.run(
        ["Rscript", "-e", f"rsvg::rsvg_png('{svg.as_posix()}', '{png.as_posix()}', width = 1036, height = 1200)"],
        check=True,
    )

# The files that pkgdown's pages link to
FAVICONS.mkdir(exist_ok=True)
shutil.copy(FIGURES / "logo.svg", FAVICONS / "favicon.svg")
logo = Image.open(FIGURES / "logo.png").convert("RGBA")
square = Image.new("RGBA", (logo.height, logo.height))
square.paste(logo, ((logo.height - logo.width) // 2, 0))
square.resize((96, 96), Image.LANCZOS).save(FAVICONS / "favicon-96x96.png")
square.resize((180, 180), Image.LANCZOS).save(FAVICONS / "apple-touch-icon.png")
square.save(FAVICONS / "favicon.ico", sizes=[(16, 16), (32, 32), (48, 48)])
(FAVICONS / "site.webmanifest").write_text(json.dumps({"name": "torchviewr"}) + "\n", encoding="utf-8", newline="\n")
