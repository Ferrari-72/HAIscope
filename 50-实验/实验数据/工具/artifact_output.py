"""Commit staged HAIscope artifacts with a bounded Windows lock retry."""

from time import sleep


def commit_artifact(staged, destination):
    for delay in (0.05, 0.1, 0.2, 0.4):
        try:
            staged.rename(destination)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33) or destination.exists():
                raise
            # Windows can briefly deny a rename after files are closed.
            sleep(delay)
    staged.rename(destination)
