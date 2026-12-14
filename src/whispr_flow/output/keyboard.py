"""Wayland paste and Enter with standard Linux keycodes, including for raw-key clients."""

import os
import time

from pywayland.client import Display
from pywayland.protocol.wayland import WlSeat, WlSeatProxy
from pywayland.protocol_core import Argument, ArgumentType, Interface, Proxy

# pywayland does not ship the two client interfaces for virtual-keyboard-unstable-v1.
_UINT = Argument(ArgumentType.Uint)
_KEYMAP = b"""xkb_keymap {
    xkb_keycodes { include "evdev+aliases(qwerty)" };
    xkb_types { include "complete" };
    xkb_compatibility { include "complete" };
    xkb_symbols { include "pc+us" };
};
\0"""


class _Keyboard(Interface):
    name = "zwp_virtual_keyboard_v1"
    version = 1


class _Manager(Interface):
    name = "zwp_virtual_keyboard_manager_v1"
    version = 1


class _KeyboardProxy(Proxy[_Keyboard]):
    interface = _Keyboard

    @_Keyboard.request(_UINT, Argument(ArgumentType.FileDescriptor), _UINT)
    def keymap(self, fd: int) -> None:
        self._marshal(0, 1, fd, len(_KEYMAP))

    @_Keyboard.request(_UINT, _UINT, _UINT)
    def key(self, code: int, pressed: bool) -> None:
        self._marshal(1, int(time.monotonic() * 1000) & 0xFFFFFFFF, code, int(pressed))

    @_Keyboard.request(_UINT, _UINT, _UINT, _UINT)
    def modifiers(self, depressed: int) -> None:
        self._marshal(2, depressed, 0, 0, 0)

    @_Keyboard.request()
    def destroy(self) -> None:
        self._marshal(3)
        self._destroy()


class _ManagerProxy(Proxy[_Manager]):
    interface = _Manager

    @_Manager.request(
        Argument(ArgumentType.Object, interface=WlSeat),
        Argument(ArgumentType.NewId, interface=_Keyboard),
    )
    def create_virtual_keyboard(self, seat: WlSeatProxy) -> _KeyboardProxy:
        return self._marshal_constructor(0, _Keyboard, seat)


_Keyboard._gen_c()
_Keyboard.proxy_class = _KeyboardProxy
_Manager._gen_c()
_Manager.proxy_class = _ManagerProxy


def shortcut(action: str) -> None:
    """Send one shortcut. 'check' discovers protocol support without typing."""
    with Display() as display:
        registry = display.get_registry()
        globals_by_name = {}

        def on_global(registry, name, interface, version) -> None:
            globals_by_name[interface] = name

        registry.dispatcher["global"] = on_global
        display.roundtrip()
        if _Manager.name not in globals_by_name or WlSeat.name not in globals_by_name:
            raise RuntimeError("The compositor does not support Wayland virtual keyboards")
        if action == "check":
            return
        seat = registry.bind(globals_by_name[WlSeat.name], WlSeat, 1)
        manager = registry.bind(globals_by_name[_Manager.name], _Manager, 1)
        keyboard = manager.create_virtual_keyboard(seat)
        fd = os.memfd_create("whispr-keymap")
        try:
            os.write(fd, _KEYMAP)
            keyboard.keymap(fd)
        finally:
            os.close(fd)

        # XKB depressed modifier masks for Control and Shift. Linux KEY_V=47, KEY_ENTER=28.
        mask, code = {"paste": (4, 47), "terminal": (5, 47), "enter": (0, 28)}[action]
        keyboard.modifiers(mask)
        keyboard.key(code, True)
        keyboard.key(code, False)
        keyboard.modifiers(0)
        keyboard.destroy()
        if display.roundtrip() < 0:
            raise RuntimeError("Wayland rejected the keyboard request")
