from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import jax
import numpy as np
from exp_code.baselines import model_loading
from exp_code.common.sc_sampler import SCSampler
from exp_code.positional_intervention.analyze import read_json
from scripts.direction2_constructs_decode import host_batch_decode, install_after_restore


class DecodeTransportTests(unittest.TestCase):
    def setUp(self):
        self.ids = jax.device_put(np.arange(12, dtype=np.int32).reshape(3, 4))
        self.state = SimpleNamespace(predicted_tokens=self.ids, cache_info=SimpleNamespace(is_full=np.bool_(False)))
        self.sampler = SimpleNamespace(tokenizer=SimpleNamespace(decode=lambda row: str(list(map(int, row)))))

    def decode(self):
        return SCSampler._decode_state(self.sampler, self.state, self.ids, has_batch_dim=True, return_state=True)

    def test_batched_host_conversion_eliminates_jax_unstack(self):
        baseline = self.decode()
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'transport'
            with patch.object(type(self.ids), '_unstack', side_effect=RuntimeError('device unstack dispatched')):
                with self.assertRaisesRegex(RuntimeError, 'device unstack dispatched'):
                    self.decode()
                with host_batch_decode(SCSampler, folder):
                    result = self.decode()
            self.assertIs(result.state, self.state)
            self.assertIs(result.tokens, self.ids)
            self.assertEqual(result.text, baseline.text)
            self.assertEqual(read_json(folder / 'calls.json')[0]['stage'], 'verified')
            np.testing.assert_array_equal(np.load(folder / 'tokens-01.npy'), np.asarray(self.ids))

    def test_prior_native_failure_is_reported_before_decode(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'transport'
            with host_batch_decode(SCSampler, folder), patch.object(jax, 'block_until_ready', side_effect=RuntimeError('native error')):
                with self.assertRaisesRegex(RuntimeError, 'native error'):
                    self.decode()
            self.assertEqual(read_json(folder / 'calls.json')[0]['stage'], 'waiting_for_tokens')
            self.assertFalse((folder / 'tokens-01.npy').exists())

    def test_installation_preserves_restore_result_and_releases_hook(self):
        old = SCSampler._decode_state
        marker = object()
        with TemporaryDirectory() as tmp, patch.object(model_loading, 'load_model', return_value=marker) as restore:
            with install_after_restore(Path(tmp) / 'transport'):
                self.assertIs(SCSampler._decode_state, old)
                self.assertIs(model_loading.load_model('checkpoint', 2), marker)
                restore.assert_called_once_with('checkpoint', 2)
                self.assertIsNot(SCSampler._decode_state, old)
                self.decode()
            self.assertIs(SCSampler._decode_state, old)


if __name__ == '__main__':
    unittest.main()
