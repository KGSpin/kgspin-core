"""Compile-time library code that core owns (FLEET-ADR-114).

``kgspin_core.compile.includes`` resolves a bundle source's ``include:`` files and ``{ref}`` / ``{not}`` records
into plain compiled lists with per-entry origins. Blueprint's compiler imports it from a pinned core; nothing in this
package runs during an extraction.
"""
