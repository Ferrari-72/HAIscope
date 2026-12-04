from pathlib import Path
import unittest
from unittest.mock import patch

from artifact_output import commit_artifact


class CommitArtifactTests(unittest.TestCase):
    def test_retries_transient_windows_error(self):
        error = PermissionError("directory temporarily locked")
        error.winerror = 5
        with patch.object(Path, "rename", side_effect=[error, None]) as rename:
            with patch.object(Path, "exists", return_value=False):
                with patch("artifact_output.sleep") as sleep:
                    commit_artifact(Path("stage"), Path("output"))
        self.assertEqual(rename.call_count, 2)
        sleep.assert_called_once()

    def test_does_not_retry_if_destination_exists(self):
        error = PermissionError("destination exists")
        error.winerror = 5
        with patch.object(Path, "rename", side_effect=error) as rename:
            with patch.object(Path, "exists", return_value=True):
                with self.assertRaises(PermissionError):
                    commit_artifact(Path("stage"), Path("output"))
        rename.assert_called_once()
