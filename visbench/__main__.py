"""Allow ``python -m visbench`` to run the same CLI as the console script.

``[project.scripts]`` maps ``visbench`` to ``visbench.cli:main``. Calling that
same function here keeps ``python -m visbench`` identical to the installed
command, including when several environments are installed side by side.
"""

from visbench.cli.main import main

if __name__ == "__main__":
    raise SystemExit(main())
