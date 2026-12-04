# Deprecated: legacy Flask UI

This Flask application is retired as an operator interface. Do not use it to
operate replay sessions or as a trading control surface. Its implementation is
retained temporarily because existing compatibility tests import its module.

The legacy startup scripts and direct `app.py` entry point are disabled. Use
the authenticated, paper/replay-only React and FastAPI console described in
[`console/README.md`](../console/README.md).

Do not install this directory's old dependency list as a substitute for the
console requirements. The new console has separate Python and Node dependency
sets at the repository root and `console/ui/`.
