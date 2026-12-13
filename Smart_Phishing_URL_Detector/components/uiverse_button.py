# From Uiverse.io by doniaskima - https://uiverse.io/doniaskima/happy-turtle-32
# MIT License, Copyright (c) doniaskima (doniaskima)
"""Reusable Uiverse animated button as a real Streamlit custom component.

The frontend is a single static ``index.html`` (inline CSS/JS, no CDN, no
build step) served by Streamlit's supported custom-component mechanism
(``streamlit.components.v1.declare_component``).  It preserves the original
happy-turtle-32 design: black/white pill, bold uppercase text, and the
letter-by-letter hover animation (original label slides away, individual
letters fade/slide in with staggered delays, cubic-bezier(0.87, 0, 0.13, 1)).

Click protocol
--------------
The frontend sends a unique click identifier (incrementing count plus a
timestamp, so an iframe remount cannot replay an old count) through
``Streamlit.setComponentValue``.  :func:`uiverse_button` compares that value
with the last value it saw for the same ``key`` in ``st.session_state`` and
returns ``True`` exactly once per click -- ``False`` on first render, on
plain reruns, and while disabled.  This mirrors ``st.button`` semantics, so
callers can use it as a drop-in replacement::

    if uiverse_button("SCAN URL", key="scanner_scan"):
        run_existing_workflow()
"""

from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

_FRONTEND_DIR = Path(__file__).resolve().parent / "uiverse_button_frontend"

# Declared once at import time; the path is resolved relative to this file,
# so the component works whatever the current working directory is.
_component = components.declare_component(
    "phg_uiverse_button", path=str(_FRONTEND_DIR)
)

# Visual variants: "default" is the original black/white design,
# "primary" is the PHISHGUARD red-orange (active navigation / primary
# actions), "danger" is the destructive-action red (delete / clear
# confirmations).  All keep the same letter-by-letter animation.
VARIANTS = ("default", "primary", "danger")


def _is_new_click(current, last_seen):
    """Return True only for a fresh click value.

    ``current`` is the raw component value (``0``/``None`` before any click,
    otherwise the unique click identifier sent by the frontend).
    ``last_seen`` is the previous value recorded for this button's key.
    """
    if current is None or current == 0 or current == "":
        return False
    return current != last_seen


def uiverse_button(label, key, disabled=False, *, height=56, variant="default"):
    """Render the animated button and return True exactly once per click.

    Parameters
    ----------
    label:
        Button text.  Rendered uppercase by the frontend; dynamic labels are
        supported (the frontend re-renders its letter spans on change).
    key:
        Unique Streamlit key for this button instance.  Required, so
        multiple buttons never interfere with each other.
    disabled:
        When True the frontend disables the button (no click events are
        sent) and this function always returns False.
    height:
        Component frame height in pixels (button fills it minus a small
        margin so the hover animation is never clipped).
    variant:
        "default" (original black/white), "primary" (PHISHGUARD
        red-orange, e.g. the active sidebar page), or "danger"
        (destructive confirmations).  Unknown values raise ValueError.
    """
    if not key or not str(key).strip():
        raise ValueError("uiverse_button requires a unique non-empty key")
    if label is None or not str(label).strip():
        raise ValueError("uiverse_button requires a non-empty label")
    if variant not in VARIANTS:
        raise ValueError(
            f"uiverse_button variant must be one of {VARIANTS}, "
            f"got {variant!r}")
    height = max(int(height), 44)

    value = _component(
        label=str(label),
        disabled=bool(disabled),
        variant=variant,
        height=height,
        key=key,
        default=0,
    )

    last_seen_key = f"{key}__last_click"
    last_seen = st.session_state.get(last_seen_key)
    clicked = _is_new_click(value, last_seen)
    # Always record the latest value (even while disabled) so a click can
    # never fire late, e.g. after re-enabling or on a plain rerun.
    st.session_state[last_seen_key] = value
    if disabled:
        return False
    return clicked
