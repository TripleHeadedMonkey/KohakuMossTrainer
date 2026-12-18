"""CPU tests for the saved training-attention policy."""
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from kohakumoss.training.checkpoint.manager import CheckpointManager
from kohakumoss.training.drivers.common import Parts

from kohakumoss_kernels.reference_attention import (
    ATTENTION_POLICY_KEY,
    attention_policy,
    check_checkpoint_attention,
    checkpoint_attention_tag,
)


class AttentionResumePolicyTests(unittest.TestCase):
    def test_legacy_presets_and_matching_resume(self):
        self.assertEqual(attention_policy({}), 'auto')
        self.assertEqual(attention_policy({'OPTIMIZER': 'adafactor_bf16_full', 'STREAM': 'swap'}), 'math')
        self.assertIsNone(check_checkpoint_attention({}, {}))
        self.assertIsNone(check_checkpoint_attention({'TRAIN_ATTENTION_BACKEND': 'math'}, {ATTENTION_POLICY_KEY: 'math'}))

    def test_mismatch_requires_explicit_boolean(self):
        saved = {ATTENTION_POLICY_KEY: 'math'}
        for value in (False, 'true', 1):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'explicitly allow'):
                check_checkpoint_attention({'TRAIN_ATTENTION_BACKEND': 'efficient', 'ALLOW_RESUME_ATTENTION_CHANGE': value}, saved)
        self.assertEqual(check_checkpoint_attention({'TRAIN_ATTENTION_BACKEND': 'efficient',
                                                     'ALLOW_RESUME_ATTENTION_CHANGE': True}, saved),
                         ('math', 'efficient'))
        self.assertEqual(check_checkpoint_attention({'ALLOW_RESUME_ATTENTION_CHANGE': True}, saved), ('math', 'preset'))



    def test_checkpoint_round_trip_keeps_parameters_optimizer_and_rng(self):
        def live(backend):
            model = torch.nn.Linear(2, 1)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            generator = torch.Generator().manual_seed(42)
            loader = torch.Generator().manual_seed(52)
            model.state_metadata = dict
            stage = SimpleNamespace(rng_state=lambda: {'training': generator.get_state()},
                                    load_rng_state=lambda d: generator.set_state(d['training']))
            data = SimpleNamespace(state_dict=lambda: {'seed': int(loader.initial_seed())},
                                   load_state_dict=lambda d: loader.manual_seed(d['seed']))
            ema = SimpleNamespace(state_dict=dict, load_state_dict=lambda _: None)
            policy = {'TRAIN_ATTENTION_BACKEND': backend}
            parts = Parts(model, ema, optimizer, stage, data,
                          lambda: {ATTENTION_POLICY_KEY: checkpoint_attention_tag(policy)})
            return model, optimizer, generator, parts

        def state(step):
            return SimpleNamespace(step=step, tokens=0, samples=0, joint_sq=0, text_tokens=0)

        with TemporaryDirectory(prefix='kohaku-attention-checkpoint-') as scratch:
            mgr = CheckpointManager(scratch, keep_last=0, final=False)
            model, opt, rng, parts = live('math')
            model(torch.rand((1, 2), generator=rng)).sum().backward()
            opt.step()
            path = mgr.save(1, parts(state(1)))
            self.assertIsNotNone(path)
            resume, new_opt, resumed_rng, new_parts = live('auto')
            target = {'TRAIN_ATTENTION_BACKEND': 'auto', 'ALLOW_RESUME_ATTENTION_CHANGE': True}
            payload = mgr.load(path)
            with self.assertRaisesRegex(ValueError, 'explicitly allow'):
                check_checkpoint_attention({'TRAIN_ATTENTION_BACKEND': 'auto'}, payload['state'])
            self.assertEqual(check_checkpoint_attention(target, payload['state']), ('math', 'auto'))
            progress = state(0)
            new_parts.restore(payload, progress)
            del payload  # Release mapped safetensors before Windows removes the fixture.
            self.assertEqual(progress.step, 1)
            torch.testing.assert_close(model.weight, resume.weight, rtol=0, atol=0)
            torch.testing.assert_close(opt.state[model.weight]['exp_avg'],
                                       new_opt.state[resume.weight]['exp_avg'], rtol=0, atol=0)
            torch.testing.assert_close(rng.get_state(), resumed_rng.get_state(), rtol=0, atol=0)
            resume(torch.rand((1, 2), generator=resumed_rng)).sum().backward()
            new_opt.step()
            second = mgr.save(2, new_parts(state(2)))
            self.assertEqual(mgr.load(second)['state'][ATTENTION_POLICY_KEY], 'auto')
            self.assertEqual(new_opt.state[resume.weight]['step'].item(), 2)


if __name__ == '__main__':
    unittest.main()
