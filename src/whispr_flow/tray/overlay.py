"""Small click-through waveform for Wayland. Runs under the system Python."""

import math
import socket
import time
from collections import deque

_WIDTH, _HEIGHT = 86, 34
_BARS = 10
_CAPTION_HEIGHT = 78


def main() -> None:
    import cairo
    import gi

    gi.require_version("Gtk", "3.0")
    gi.require_version("Gdk", "3.0")
    gi.require_version("GtkLayerShell", "0.1")
    gi.require_version("PangoCairo", "1.0")
    from gi.repository import GLib, Gtk, GtkLayerShell, Pango, PangoCairo

    if not GtkLayerShell.is_supported():
        return
    channel = socket.socket(fileno=0)
    window = Gtk.Window()
    window.set_title("Whispr Flow")
    window.set_decorated(False)
    window.set_app_paintable(True)
    window.set_visual(window.get_screen().get_rgba_visual())
    window.set_size_request(540, _HEIGHT + _CAPTION_HEIGHT)
    GtkLayerShell.init_for_window(window)
    GtkLayerShell.set_namespace(window, "whispr-flow")
    GtkLayerShell.set_layer(window, GtkLayerShell.Layer.OVERLAY)
    GtkLayerShell.set_keyboard_mode(window, GtkLayerShell.KeyboardMode.NONE)
    GtkLayerShell.set_anchor(window, GtkLayerShell.Edge.BOTTOM, True)
    GtkLayerShell.set_margin(window, GtkLayerShell.Edge.BOTTOM, 28)

    levels = deque([0.0] * _BARS, maxlen=_BARS)
    state = "idle"
    caption = ""
    layout = window.create_pango_layout("")
    layout.set_font_description(Pango.FontDescription("Sans Medium 16px"))
    layout.set_wrap(Pango.WrapMode.WORD_CHAR)
    layout.set_alignment(Pango.Alignment.CENTER)
    layout.set_spacing(3 * Pango.SCALE)

    def set_caption(text):
        # Pango's start ellipsis on a multi-line label drops the middle of a
        # sentence. Scroll by complete lines instead, using Pango's UTF-8 offsets.
        layout.set_width((window.get_allocated_width() - 40) * Pango.SCALE)
        layout.set_text(text, -1)
        count = layout.get_line_count()
        if count > 2:
            start = layout.get_line_readonly(count - 2).start_index
            layout.set_text(text.encode()[start:].decode(), -1)

    def draw_caption(cr, width):
        w, h = layout.get_pixel_size()
        x = round((width - w) / 2)
        y = _CAPTION_HEIGHT - h - 20
        radius = 15
        cr.new_sub_path()
        for cx, cy, angle in (
            (x + w + 16 - radius, y - 10 + radius, -1),
            (x + w + 16 - radius, y + h + 10 - radius, 0),
            (x - 16 + radius, y + h + 10 - radius, 1),
            (x - 16 + radius, y - 10 + radius, 2),
        ):
            cr.arc(cx, cy, radius, angle * math.pi / 2, (angle + 1) * math.pi / 2)
        cr.close_path()
        cr.set_source_rgba(0.025, 0.025, 0.03, 0.96)
        cr.fill_preserve()
        cr.set_source_rgba(1, 1, 1, 0.16)
        cr.set_line_width(1)
        cr.stroke()
        cr.set_source_rgb(1, 1, 1)
        cr.move_to(20, y)
        PangoCairo.show_layout(cr, layout)

    def draw(widget, cr) -> bool:
        y = _HEIGHT / 2
        cr.set_operator(cairo.OPERATOR_CLEAR)
        cr.paint()
        cr.set_operator(cairo.OPERATOR_OVER)
        width = widget.get_allocated_width()
        if caption:
            draw_caption(cr, width)
        cr.translate((width - _WIDTH) / 2, _CAPTION_HEIGHT)
        cr.set_line_cap(cairo.LINE_CAP_ROUND)
        cr.set_source_rgb(0, 0, 0)
        cr.set_line_width(_HEIGHT)
        cr.move_to(y, y)
        cr.line_to(_WIDTH - y, y)
        cr.stroke()

        if state == "command":
            cr.set_source_rgb(0.59, 0.84, 1)
        else:
            cr.set_source_rgb(1, 1, 1)
        cr.set_line_width(2.5)
        for i, level in enumerate(levels):
            x = _WIDTH / 2 + (i - (_BARS - 1) / 2) * 4.8
            height = 1.3 + 7.5 * level
            if state == "processing":
                height = 2.3 + 1.5 * math.sin(time.monotonic() * 8 - i * 0.65)
            cr.move_to(x, y - height)
            cr.line_to(x, y + height)
            cr.stroke()
        return True

    def update(_, condition) -> bool:
        nonlocal state, caption
        packet = channel.recv(2048)
        if not packet:
            Gtk.main_quit()
            return False
        mode, volume, text = packet.decode().split(" ", 2)
        if text != caption:
            caption = text
            set_caption(text)
        if mode == "idle":
            window.hide()
            levels.extend([0.0] * _BARS)
        else:
            if state == "idle":
                window.show()
                window.input_shape_combine_region(cairo.Region())
            levels.append(min(1, math.sqrt(float(volume) * 8)))
            window.queue_draw()
        state = mode
        return True

    window.connect("draw", draw)
    GLib.io_add_watch(0, GLib.IO_IN | GLib.IO_HUP, update)
    channel.send(b"ready")
    Gtk.main()


if __name__ == "__main__":
    main()
