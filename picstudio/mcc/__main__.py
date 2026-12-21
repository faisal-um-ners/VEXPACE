"""python -m picstudio.mcc [--check FOLDER]: list the installed MCC gases or check a gas folder."""
from .gas import main

raise SystemExit(main())
