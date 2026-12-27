"""Synthetic preset regression tests. Do not open the live model directory."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import configure


class InklingPresets(unittest.TestCase):
    def test_text_and_vision_are_distinct(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            text = root / 'Inkling-2-Mini-AD-IQ2_XXS.gguf'
            text.touch()
            vision = root / 'inkling-2-mini'
            vision.mkdir()
            (vision / 'Inkling-2-Mini-UD-Q2_K_XL.gguf').touch()
            (vision / 'mmproj-F16.gguf').touch()
            with patch.dict(os.environ, {'LLAMA_INKLING_IQ2_LOW_VRAM': '0'}):
                models = configure.presets(root)
            self.assertEqual(set(models), {'inkling-2-mini-ad-256k', 'inkling-2-mini'})
            ad = models['inkling-2-mini-ad-256k']
            self.assertEqual(ad['alias'], 'inkling-2-mini-ad-256k')
            self.assertEqual(ad['model'], str(text.resolve()))
            self.assertNotIn('mmproj', ad)
            for key, value in {
                'ctx-size': '262144', 'fit-ctx': '262144', 'fit': 'off',
                'cache-type-k': 'q4_0', 'cache-type-v': 'q4_0',
                'batch-size': '2048', 'ubatch-size': '2048', 'context-shift': 'false',
                'hkv-mode': 'ram-only', 'hkv-policy': 'full', 'hkv-layers': '1',
                'hkv-pin-mib': '320', 'hkv-ram-mib': '1792',
            }.items():
                self.assertEqual(ad[key], value, key)
            mm = models['inkling-2-mini']
            self.assertEqual(mm['ctx-size'], '131072')
            self.assertIn('mmproj', mm)
            self.assertFalse(any(key.startswith('hkv-') for key in mm))
            with patch.dict(os.environ, {'LLAMA_INKLING_IQ2_LOW_VRAM': '1'}):
                low = configure.presets(root)
            self.assertEqual(low['inkling-2-mini-ad-256k'], dict(ad, **{'ubatch-size': '1024'}))
            self.assertEqual(low['inkling-2-mini'], mm)


if __name__ == '__main__':
    unittest.main()
