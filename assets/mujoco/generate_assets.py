from pathlib import Path
import math
from PIL import Image, ImageDraw


OUT = Path(__file__).parent
S = 3


def canvas(size):
    return Image.new("RGBA", (size[0] * S, size[1] * S), (0, 0, 0, 0))


def rounded(draw, box, radius, color):
    draw.rounded_rectangle(tuple(int(v * S) for v in box), radius * S, fill=color)


def line(draw, points, fill, width):
    pts = [(int(x * S), int(y * S)) for x, y in points]
    draw.line(pts, fill=fill, width=width * S, joint="curve")
    r = width * S // 2
    for x, y in (pts[0], pts[-1]):
        draw.ellipse((x-r, y-r, x+r, y+r), fill=fill)


def circle(draw, xy, radius, fill):
    x, y = xy
    draw.ellipse(((x-radius)*S, (y-radius)*S, (x+radius)*S, (y+radius)*S), fill=fill)


def save(im, name):
    im.resize((im.width // S, im.height // S), Image.Resampling.LANCZOS).save(OUT / name, optimize=True)


# Side elevation inspired by the sketch; colors mark the same joints/sensors.
im = canvas((1024, 1024))
d = ImageDraw.Draw(im)
BLACK = (24, 28, 34, 255)
BLUE = (35, 98, 255, 255)
RED = (255, 49, 54, 255)
YELLOW = (255, 203, 36, 255)
GREEN = (41, 219, 76, 255)
MAGENTA = (225, 35, 211, 255)

# Mobile base with open central panel, two wheels, and front camera marker.
rounded(d, (90, 686, 590, 870), 32, BLACK)
rounded(d, (137, 724, 544, 817), 10, (238, 243, 248, 255))
rounded(d, (193, 825, 269, 955), 36, MAGENTA)
rounded(d, (415, 825, 491, 955), 36, MAGENTA)
circle(d, (554, 760), 28, BLUE)

# Shoulder, upright link, and upper arm with colored joint markers.
line(d, [(290, 686), (301, 478), (306, 274), (584, 254), (681, 254)], BLACK, 48)
circle(d, (302, 478), 22, RED)
circle(d, (584, 254), 22, YELLOW)
circle(d, (624, 254), 22, RED)
circle(d, (665, 254), 22, GREEN)

# Wrist and two finger pads.
rounded(d, (690, 114, 743, 408), 25, BLACK)
line(d, [(716, 164), (786, 183), (839, 231), (895, 244)], BLACK, 46)
line(d, [(716, 350), (775, 315), (835, 306), (887, 319)], BLACK, 46)
save(im, "fishingbot_side.png")

# Separate cat teaser: flexible dark rod, cyan handle, and a small soft lure.
im = canvas((1024, 1024))
d = ImageDraw.Draw(im)
curve = []
for i in range(101):
    t = i / 100
    # Cubic curve from the handle tip toward the raised rod tip.
    u = 1 - t
    x = u**3*372 + 3*u*u*t*405 + 3*u*t*t*448 + t**3*772
    y = u**3*739 + 3*u*u*t*604 + 3*u*t*t*303 + t**3*157
    curve.append((x, y))
line(d, curve, (28, 32, 38, 255), 13)
rounded(d, (326, 710, 419, 925), 40, (66, 205, 239, 255))
# Fine cord and a simple feather tuft at the end.
line(d, [(772, 157), (813, 120), (842, 91)], (54, 58, 64, 255), 5)
for angle in (-55, -25, 0, 27, 53):
    rad = math.radians(angle)
    start = (842, 91)
    end = (842 + 52*math.cos(rad), 91 - 58*math.sin(rad))
    line(d, [start, end], (255, 106, 178, 255), 8)
circle(d, (842, 91), 9, (255, 211, 66, 255))
save(im, "cat_teaser_rod.png")
