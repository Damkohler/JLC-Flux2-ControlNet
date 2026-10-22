"""CPU-only admission tests; ComfyUI estimators are mocked, models never load."""
import ast
import importlib.util
import json
from pathlib import Path
import sys
import types
import unittest
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
comfy = types.ModuleType('comfy')
comfy.__path__ = []
management = types.ModuleType('comfy.model_management')
helpers = types.ModuleType('comfy.sampler_helpers')
helpers.convert_cond = lambda value: [dict(item[1]) for item in value]
helpers.estimate_memory = mock.Mock()
helpers.get_additional_models = mock.Mock()
comfy.model_management = management
comfy.sampler_helpers = helpers
with mock.patch.dict(sys.modules, {'comfy': comfy, 'comfy.model_management': management,
                                  'comfy.sampler_helpers': helpers}):
    spec = importlib.util.spec_from_file_location('gate_under_test', ROOT / 'nodes/jlc_runtime_vram_safety_gate_node.py')
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)


class GateTests(unittest.TestCase):
    def test_admission_boundaries(self):
        self.assertEqual(gate._status_from_estimates(full_estimate=100, minimum_estimate=90, budget=100)[0], 'GREEN')
        self.assertEqual(gate._status_from_estimates(full_estimate=101, minimum_estimate=100, budget=100)[0], 'AMBER')
        self.assertEqual(gate._status_from_estimates(full_estimate=120, minimum_estimate=101, budget=100)[0], 'RED')

    def test_additional_inference_memory_is_in_both_estimates(self):
        model = mock.Mock()
        helpers.estimate_memory.return_value = (100, 50)
        helpers.get_additional_models.return_value = (['controlnet'], 25)
        self.assertEqual(gate._estimate_sampling_memory(model, [1, 4, 8, 8], {}), (125, 75, 25, ['controlnet']))
        model.model_dtype.assert_called_once_with()

    def test_reference_stripping_preserves_original_and_other_metadata(self):
        ref = torch.zeros(1, 4, 2, 3)
        original = {'positive': [{'reference_latents': [ref], 'reference_latents_method': 'index', 'control': object()}]}
        stripped = gate._strip_reference_latents(original)
        self.assertNotIn('reference_latents', stripped['positive'][0])
        self.assertIn('reference_latents', original['positive'][0])
        self.assertIs(stripped['positive'][0]['control'], original['positive'][0]['control'])

    def test_shared_reference_is_counted_once_without_changing_tensors(self):
        ref = torch.zeros(1, 4, 2, 3)
        model = types.SimpleNamespace(model=types.SimpleNamespace(latent_format=types.SimpleNamespace(spacial_downscale_ratio=8)))
        summary = gate._reference_summary(model, [[None, {'reference_latents': [ref]}]], [[None, {'reference_latents': ref}]])
        self.assertEqual(summary['unique_reference_count'], 1)
        self.assertEqual(summary['unique_reference_spatial_units'], 6)
        self.assertEqual(summary['effective_reference_spatial_units_across_conditioning'], 12)
        self.assertEqual(summary['unique_reference_latent_storage_bytes'], ref.numel() * ref.element_size())

    def test_resize_uses_reference_area_and_reports_impossible_baseline(self):
        result = gate._resize_recommendation(current_estimate=500, no_reference_estimate=100, budget=200)
        self.assertAlmostEqual(result['linear_scale'], 0.5)
        self.assertFalse(gate._resize_recommendation(current_estimate=500, no_reference_estimate=250, budget=200)['possible'])
        self.assertIsNone(gate._resize_recommendation(current_estimate=100, no_reference_estimate=50, budget=200))

    def evaluate(self, full, minimum, action, total=100, multiplier=1):
        model = object(); positive = []; negative = []; latent = {'samples': torch.zeros(1, 4, 2, 2)}
        snapshot = dict(device='cpu', total_vram_bytes=total, free_vram_bytes=0,
                        currently_used_vram_bytes=total, model_loaded_weight_bytes=0,
                        model_size_cached_bytes=0, system_ram_total_bytes=None,
                        system_ram_available_bytes=None)
        with mock.patch.object(gate, '_estimate_sampling_memory', return_value=(full, minimum, 0, [])), mock.patch.object(gate, '_memory_snapshot', return_value=snapshot):
            result = gate.JLCRuntimeVRAMSafetyGate().evaluate(model, positive, negative, latent,
                      action=action, reserve_vram_mb=0, estimate_multiplier=multiplier, diagnostics=False)
        for actual, expected in zip(result[:4], (model, positive, negative, latent)):
            self.assertIs(actual, expected)
        return json.loads(result[-1])

    def test_every_action_mode_at_each_pressure_level(self):
        for full, minimum, status in [(90, 80, 'GREEN'), (110, 80, 'AMBER'), (120, 110, 'RED')]:
            for action in gate.ACTION_MODES:
                blocks = action == 'block_amber_or_red' and status != 'GREEN' or action == 'block_red' and status == 'RED'
                with self.subTest(status=status, action=action):
                    if blocks:
                        with self.assertRaisesRegex(RuntimeError, 'STATUS: ' + status):self.evaluate(full, minimum, action)
                    else:self.assertEqual(self.evaluate(full, minimum, action)['status'], status)

    def test_free_now_does_not_block_a_fitting_estimate(self):
        self.assertEqual(self.evaluate(90, 80, 'block_amber_or_red')['status'], 'GREEN')

    def test_estimate_multiplier_changes_admission(self):
        with self.assertRaisesRegex(RuntimeError, 'STATUS: RED'):self.evaluate(60, 55, 'block_red', multiplier=2)

    def test_unknown_total_memory_fails_closed(self):
        with self.assertRaisesRegex(RuntimeError, 'could not determine total'):self.evaluate(1, 1, 'block_red', total=None)

    def test_invalid_latent_fails_before_estimation(self):
        node = gate.JLCRuntimeVRAMSafetyGate()
        with self.assertRaises(ValueError):node.evaluate(None, [], [], {})
        with self.assertRaises(TypeError):node.evaluate(None, [], [], {'samples': 'invalid'})

    def test_registration_and_passthrough_contract(self):
        source = (ROOT / '__init__.py').read_text(encoding='utf-8')
        tree = ast.parse(source)
        mappings = {n.targets[0].id: n.value for n in tree.body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
        self.assertIn('JLCRuntimeVRAMSafetyGate', [k.value for k in mappings['NODE_CLASS_MAPPINGS'].keys])
        self.assertEqual(gate.JLCRuntimeVRAMSafetyGate.RETURN_TYPES[:4], ('MODEL', 'CONDITIONING', 'CONDITIONING', 'LATENT'))


if __name__ == '__main__':unittest.main()
