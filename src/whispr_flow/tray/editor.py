"""Small window for fixing the last dictation. Runs under the system Python."""

import json
import sys


def main() -> None:
    import gi

    gi.require_version("Gtk", "3.0")
    gi.require_version("Gdk", "3.0")
    from gi.repository import Gdk, GLib, Gtk

    request = json.load(sys.stdin)
    GLib.set_prgname("whispr-flow")
    if not Gtk.init_check(None)[0]:
        raise SystemExit("No display")

    window = Gtk.Window(title="Fix last dictation")
    # Compositors float fixed-size windows instead of tiling them.
    window.set_resizable(False)
    window.set_type_hint(Gdk.WindowTypeHint.DIALOG)
    window.set_position(Gtk.WindowPosition.CENTER)
    window.connect("destroy", Gtk.main_quit)

    view = Gtk.TextView(wrap_mode=Gtk.WrapMode.WORD_CHAR)
    for side in ("left", "right", "top", "bottom"):
        getattr(view, f"set_{side}_margin")(10)
    text = view.get_buffer()
    text.set_text(request["text"])
    text.place_cursor(text.get_start_iter())
    scroll = Gtk.ScrolledWindow(shadow_type=Gtk.ShadowType.IN)
    scroll.set_size_request(600, 170)
    scroll.add(view)

    def save(*_) -> None:
        result = text.get_text(text.get_start_iter(), text.get_end_iter(), False)
        print(json.dumps({"text": result}), flush=True)
        window.destroy()

    def key(_, event) -> bool:
        if event.keyval == Gdk.KEY_Escape:
            window.destroy()
        elif event.keyval in (Gdk.KEY_Return, Gdk.KEY_KP_Enter) and (
            event.state & Gdk.ModifierType.CONTROL_MASK
        ):
            save()
        else:
            return False
        return True

    window.connect("key-press-event", key)
    note = Gtk.Label(label=request["note"], xalign=0, wrap=True, max_width_chars=48)
    note.get_style_context().add_class("dim-label")
    cancel_button = Gtk.Button(label="Cancel", tooltip_text="Esc")
    cancel_button.connect("clicked", lambda _: window.destroy())
    save_button = Gtk.Button(label="Save", tooltip_text="Ctrl+Enter")
    save_button.get_style_context().add_class("suggested-action")
    save_button.connect("clicked", save)

    row = Gtk.Box(spacing=8)
    row.pack_start(note, True, True, 0)
    row.pack_end(save_button, False, False, 0)
    row.pack_end(cancel_button, False, False, 0)
    for button in (save_button, cancel_button):
        button.set_valign(Gtk.Align.CENTER)
    box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12, border_width=14)
    box.pack_start(scroll, True, True, 0)
    box.pack_start(row, False, False, 0)
    window.add(box)
    window.show_all()
    view.grab_focus()
    window.present()
    Gtk.main()


if __name__ == "__main__":
    main()
