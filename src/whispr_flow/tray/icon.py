"""System tray icon via pystray — works with i3bar on X11."""

from __future__ import annotations

import threading
from collections.abc import Callable
from enum import Enum
from typing import TYPE_CHECKING

from PIL import Image, ImageDraw

if TYPE_CHECKING:
    from pystray import Icon, MenuItem


class TrayState(Enum):
    """Visual states for the tray icon."""

    IDLE = "idle"
    RECORDING = "recording"
    HANDS_FREE = "hands_free"
    COMMAND = "command"
    PROCESSING = "processing"


# State → (fill color, outline color, label)
_STATE_COLORS: dict[TrayState, tuple[str, str, str]] = {
    TrayState.IDLE: ("#4a9", "#333", "Idle"),
    TrayState.RECORDING: ("#e44", "#900", "Recording"),
    TrayState.HANDS_FREE: ("#49e", "#236", "Hands-free"),
    TrayState.COMMAND: ("#e9e", "#636", "Command"),
    TrayState.PROCESSING: ("#ea4", "#960", "Processing"),
}


def _create_icon_image(state: TrayState, size: int = 64) -> Image.Image:
    """Generate a simple colored circle icon for the given state."""
    fill, outline, _ = _STATE_COLORS[state]
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    margin = 4
    draw.ellipse(
        [margin, margin, size - margin, size - margin],
        fill=fill,
        outline=outline,
        width=3,
    )
    return img


class TrayIcon:
    """System tray icon that reflects the current app state.

    Runs pystray in its own thread so it doesn't block the main loop.
    State updates are thread-safe via pystray's update mechanism.
    """

    def __init__(
        self,
        output_method: str = "xdotool",
        on_toggle_output: Callable[[str], None] | None = None,
        on_quit: Callable[[], None] | None = None,
    ) -> None:
        self._state = TrayState.IDLE
        self._output_method = output_method
        self._on_toggle_output = on_toggle_output
        self._on_quit = on_quit
        self._icon: Icon | None = None
        self._thread: threading.Thread | None = None

    @property
    def state(self) -> TrayState:
        return self._state

    def set_state(self, state: TrayState) -> None:
        """Update the tray icon to reflect a new state. Thread-safe."""
        self._state = state
        if self._icon is not None:
            _, _, label = _STATE_COLORS[state]
            self._icon.icon = _create_icon_image(state)
            self._icon.title = f"Whispr Flow - {label}"

    def set_output_method(self, method: str) -> None:
        """Update the tracked output method (for menu display)."""
        self._output_method = method
        if self._icon is not None:
            self._icon.update_menu()

    def start(self) -> None:
        """Start the tray icon in a daemon thread."""
        from pystray import Icon, Menu, MenuItem

        self._icon = Icon(
            name="whispr-flow",
            icon=_create_icon_image(self._state),
            title="Whispr Flow - Idle",
            menu=Menu(
                MenuItem(
                    lambda _: f"State: {_STATE_COLORS[self._state][2]}",
                    action=None,
                    enabled=False,
                ),
                Menu.SEPARATOR,
                MenuItem(
                    lambda _: f"Output: {self._output_method}",
                    action=self._toggle_output,
                ),
                Menu.SEPARATOR,
                MenuItem("Quit", action=self._quit),
            ),
        )
        self._thread = threading.Thread(target=self._icon.run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop the tray icon."""
        if self._icon is not None:
            self._icon.stop()
            self._icon = None

    def _toggle_output(self, icon: Icon, item: MenuItem) -> None:
        new_method = "xclip" if self._output_method == "xdotool" else "xdotool"
        self._output_method = new_method
        if self._on_toggle_output is not None:
            self._on_toggle_output(new_method)

    def _quit(self, icon: Icon, item: MenuItem) -> None:
        if self._on_quit is not None:
            self._on_quit()
