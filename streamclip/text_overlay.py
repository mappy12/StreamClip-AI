from dataclasses import asdict, dataclass
from math import ceil, floor

from .settings import AppError


MAX_LENGTH = 240
DEFAULT_X = 50
DEFAULT_Y = 20
DEFAULT_SIZE = 100
MIN_SIZE = 50
MAX_SIZE = 200
VERSION = 2


@dataclass(frozen=True)
class TextOverlay:
    text: str = ''
    x: int = DEFAULT_X
    y: int = DEFAULT_Y
    size: int = DEFAULT_SIZE

    def __post_init__(self):
        if not isinstance(self.text, str) or len(self.text) > MAX_LENGTH:
            raise AppError(f'Введите надпись длиной до {MAX_LENGTH} символов.')
        text = self.text.replace('\r\n', '\n').replace('\r', '\n').replace('\t', ' ').strip()
        if any(not char.isprintable() and char != '\n' for char in text):
            raise AppError('Удалите управляющие символы из надписи.')
        object.__setattr__(self, 'text', text)
        for field, minimum, maximum in (('x', 0, 100), ('y', 0, 100), ('size', MIN_SIZE, MAX_SIZE)):
            value = getattr(self, field)
            if type(value) not in (int, float) or not minimum <= value <= maximum or value != int(value):
                raise AppError('Проверьте положение и размер надписи.')
            object.__setattr__(self, field, int(value))

    def image(self, width, height):
        from PIL import Image, ImageDraw, ImageFont

        size = max(8, round(width * .055 * self.size / 100))
        for name in ('arialbd.ttf', 'DejaVuSans-Bold.ttf'):
            try:
                font = ImageFont.truetype(name, size)
                break
            except OSError:
                continue
        else:
            raise AppError('Для надписи нужен системный шрифт Arial Bold или DejaVu Sans Bold.')
        stroke = max(1, round(size * .08))
        spacing = round(size * .15)
        draw = ImageDraw.Draw(Image.new('RGBA', (1, 1)))
        left, top, right, bottom = draw.multiline_textbbox(
            (0, 0), self.text, font=font, stroke_width=stroke, spacing=spacing, align='center')
        left, top = floor(left), floor(top)
        image = Image.new('RGBA', (ceil(right) - left, ceil(bottom) - top))
        ImageDraw.Draw(image).multiline_text((-left, -top), self.text, font=font, fill='white',
                                            stroke_width=stroke, stroke_fill='black', spacing=spacing, align='center')
        image.thumbnail((int(width * .94), int(height * .65)), Image.Resampling.LANCZOS)
        return image


def cache_options(overlays):
    return ['text-overlays', VERSION, [asdict(item) for item in overlays]] if overlays else []


def write_overlay(path, width, height, overlays):
    from PIL import Image

    image = Image.new('RGBA', (width, height))
    for overlay in overlays:
        layer = overlay.image(width, height)
        x = round(width * .03 + (width * .94 - layer.width) * overlay.x / 100)
        y = round(height * .025 + (height * .95 - layer.height) * overlay.y / 100)
        image.alpha_composite(layer, (x, y))
    image.save(path, compress_level=1)
