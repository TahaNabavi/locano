"""Generate the Locano AI Studio application icon (assets/icon.png + icon.ico).

Pure Qt painting (QPainter) so no Pillow or other imaging dependency is needed.
The ICO container embeds multi-resolution PNG images, which Windows Vista and
later (including Windows 11) read natively for the taskbar, Explorer and exe
resources.

Usage:
    .venv\\Scripts\\python.exe tools\\make_icon.py
"""

from __future__ import annotations

import math
import os
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Rendering is offscreen by default so the script never flashes a window.
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QPointF, QRectF, Qt  # noqa: E402
from PySide6.QtGui import (  # noqa: E402
    QColor,
    QGuiApplication,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QRadialGradient,
)

ICON_SIZES = (16, 24, 32, 48, 64, 128, 256)
MASTER_SIZE = 1024


def _draw_icon(size: int) -> QImage:
    """Paint the icon at pixel ``size`` using a 256-unit logical canvas."""
    image = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)

    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
    painter.scale(size / 256.0, size / 256.0)

    # ---- rounded dark tile ----------------------------------------------------------
    tile = QPainterPath()
    tile.addRoundedRect(QRectF(12, 12, 232, 232), 56, 56)
    bg = QLinearGradient(24, 16, 232, 240)
    bg.setColorAt(0.0, QColor("#242C3D"))
    bg.setColorAt(0.55, QColor("#151B28"))
    bg.setColorAt(1.0, QColor("#0B0D12"))
    painter.fillPath(tile, bg)

    # Soft top highlight for depth.
    sheen = QRadialGradient(QPointF(96, 58), 150)
    sheen.setColorAt(0.0, QColor(255, 255, 255, 26))
    sheen.setColorAt(0.55, QColor(255, 255, 255, 6))
    sheen.setColorAt(1.0, QColor(255, 255, 255, 0))
    painter.fillPath(tile, sheen)

    # Subtle accent border.
    border = QLinearGradient(20, 20, 240, 240)
    border.setColorAt(0.0, QColor("#8B7CFF"))
    border.setColorAt(0.5, QColor(139, 124, 255, 70))
    border.setColorAt(1.0, QColor("#5B9BFF"))
    pen = QPen(border, 4.0)
    painter.setPen(pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawPath(tile)

    # ---- violet glow behind the mark -------------------------------------------------
    glow = QRadialGradient(QPointF(128, 128), 104)
    glow.setColorAt(0.0, QColor(139, 124, 255, 150))
    glow.setColorAt(0.45, QColor(139, 124, 255, 55))
    glow.setColorAt(1.0, QColor(139, 124, 255, 0))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(glow)
    painter.drawEllipse(QPointF(128, 128), 104, 104)

    # ---- orbit ring with a live status dot -------------------------------------------
    ring_rect = QRectF(38, 38, 180, 180)
    ring = QLinearGradient(38, 38, 218, 218)
    ring.setColorAt(0.0, QColor("#B7ACFF"))
    ring.setColorAt(0.55, QColor("#8B7CFF"))
    ring.setColorAt(1.0, QColor("#5B9BFF"))
    ring_pen = QPen(ring, 9.0)
    ring_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(ring_pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawArc(ring_rect, 28 * 16, 286 * 16)

    dot_angle = math.radians(28.0)
    dot_x = 128 + 90 * math.cos(dot_angle)
    dot_y = 128 - 90 * math.sin(dot_angle)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#39C98A"))
    painter.drawEllipse(QPointF(dot_x, dot_y), 12.0, 12.0)
    painter.setBrush(QColor(57, 201, 138, 70))
    painter.drawEllipse(QPointF(dot_x, dot_y), 19.0, 19.0)

    # ---- central four-point spark ----------------------------------------------------
    spark = QPainterPath()
    spark.moveTo(128, 52)
    spark.quadTo(143, 113, 204, 128)
    spark.quadTo(143, 143, 128, 204)
    spark.quadTo(113, 143, 52, 128)
    spark.quadTo(113, 113, 128, 52)
    spark.closeSubpath()

    spark_grad = QLinearGradient(70, 60, 190, 200)
    spark_grad.setColorAt(0.0, QColor("#F2F5FF"))
    spark_grad.setColorAt(0.35, QColor("#C9BFFF"))
    spark_grad.setColorAt(0.75, QColor("#8B7CFF"))
    spark_grad.setColorAt(1.0, QColor("#6E5CF5"))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(spark_grad)
    painter.drawPath(spark)

    # Small inner glint.
    glint = QRadialGradient(QPointF(112, 104), 46)
    glint.setColorAt(0.0, QColor(255, 255, 255, 190))
    glint.setColorAt(1.0, QColor(255, 255, 255, 0))
    painter.setBrush(glint)
    painter.drawEllipse(QPointF(112, 104), 46, 46)

    # Secondary tiny spark for a sense of motion (kept inside the tile).
    small = QPainterPath()
    small.moveTo(190, 52)
    small.quadTo(195, 67, 210, 72)
    small.quadTo(195, 77, 190, 92)
    small.quadTo(185, 77, 170, 72)
    small.quadTo(185, 67, 190, 52)
    small.closeSubpath()
    painter.setBrush(QColor("#39C98A"))
    painter.drawPath(small)

    painter.end()
    return image


def _png_bytes(image: QImage) -> bytes:
    array = QByteArray()
    buffer = QBuffer(array)
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    if not image.save(buffer, "PNG"):
        raise RuntimeError("Qt could not encode the icon as PNG")
    buffer.close()
    return bytes(array)


def _ico_container(images: list[tuple[int, bytes]]) -> bytes:
    """Build an ICO file with PNG-compressed entries."""
    count = len(images)
    header = struct.pack("<HHH", 0, 1, count)
    offset = 6 + 16 * count
    directory = bytearray()
    payload = bytearray()
    for size, data in images:
        width = 0 if size >= 256 else size
        height = 0 if size >= 256 else size
        directory += struct.pack("<BBBBHHII", width, height, 0, 0, 1, 32, len(data), offset)
        payload += data
        offset += len(data)
    return header + bytes(directory) + bytes(payload)


def main() -> int:
    out_dir = ROOT / "assets"
    out_dir.mkdir(parents=True, exist_ok=True)
    app = QGuiApplication.instance() or QGuiApplication([sys.argv[0]])  # noqa: F841

    master = _draw_icon(MASTER_SIZE)
    png_256 = master.scaled(
        256, 256, Qt.AspectRatioMode.IgnoreAspectRatio, Qt.TransformationMode.SmoothTransformation
    )
    png_path = out_dir / "icon.png"
    if not png_256.save(str(png_path), "PNG"):
        raise RuntimeError(f"Could not write {png_path}")

    entries: list[tuple[int, bytes]] = []
    for size in ICON_SIZES:
        render = _draw_icon(size)
        entries.append((size, _png_bytes(render)))

    ico_path = out_dir / "icon.ico"
    ico_path.write_bytes(_ico_container(entries))

    print(f"Wrote {png_path} ({png_path.stat().st_size:,} bytes)")
    print(f"Wrote {ico_path} ({ico_path.stat().st_size:,} bytes, sizes {', '.join(map(str, ICON_SIZES))})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
