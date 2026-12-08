"""NCCL selection remains independent of GPU hardware discovery."""

import os
import unittest
from unittest.mock import patch

from jkep.integration.transport import resolve_transport


class TransportTests(unittest.TestCase):
    def test_default_and_auto_use_nccl(self):
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(resolve_transport()[0], "nccl")
        for value in ("auto", "nccl"):
            with patch.dict(os.environ, JKEP_TRANSPORT=value):
                self.assertEqual(resolve_transport()[0], "nccl")

    def test_removed_transports_fail_explicitly(self):
        for value in ("peer", "peer_dedup", "unknown"):
            with patch.dict(os.environ, JKEP_TRANSPORT=value):
                with self.assertRaisesRegex(ValueError, "only supports nccl"):
                    resolve_transport()
