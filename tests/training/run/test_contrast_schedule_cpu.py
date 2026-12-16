"""CPU checks of the exact native train/preview/checkpoint methods, without a model.

Read only the relevant AST definitions to avoid importing the CUDA stack. These
tests execute the native method bodies against CPU tensors and minimal fixtures.
"""
import ast
import importlib.util
from contextlib import nullcontext
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[3] / 'src/kohakumoss/training'
spec = importlib.util.spec_from_file_location('contrast_schedule_fixture',ROOT / 'contrast_schedule.py')
contrast_schedule = importlib.util.module_from_spec(spec)
with patch.dict(sys.modules,{spec.name:contrast_schedule}):
    spec.loader.exec_module(contrast_schedule)
ContrastSchedule = contrast_schedule.ContrastSchedule


def definitions(relative, nested, names, **scope):
    source = ROOT / relative
    body = ast.parse(source.read_text()).body
    if nested:
        body = next(x.body for x in body if isinstance(x, ast.ClassDef) and x.name == nested)
    chosen = [n for n in body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert set(names) == {n.name for n in chosen}
    module = ast.parse('from __future__ import annotations')
    module.body.extend(chosen)
    scope.update(torch=torch)
    exec(compile(module, str(source), 'exec'), scope)
    return [scope[name] for name in names]


class TestAbsoluteContrastSchedule(unittest.TestCase):
    def setUp(self):
        self.schedule = ContrastSchedule([[0, 1.5], [4, 1.]])
        self.raw = torch.tensor([-.25, -.73, 0., .225, 1.7], dtype=torch.bfloat16)
        self.transform, = definitions('step.py', None, ['comfy_positive_conditioning'])

    def test_keyframes_and_fail_closed_scope(self):
        assert [self.schedule.at(i) for i in range(7)] == [1.5, 1.375, 1.25, 1.125, 1., 1., 1.]
        for bad in ([], [[1, 1]], [[0, 1], [0, 1]], [[0, float('nan')]], [[0, True]],
                    [[0, 11]], [[0, 1], [2., 2]], [[0]], [[0, 1], [2, -1]]):
            with self.assertRaises(ValueError):
                ContrastSchedule(bad)
        self.assertEqual(contrast_schedule.schedule_problems({}), [])
        self.assertTrue(contrast_schedule.schedule_problems({'POSITIVE_CONTRAST_SCHEDULE': False}))
        k = dict(VARIANT='base', ALGO='lora', OPTIMIZER='adamw', PRECISION='bf16', LOSS='mse',
                 DEVICES=[0], PARALLEL='none', COMPILE='off', POSITIVE_CONTRAST_ENABLED=True,
                 POSITIVE_CONTRAST_SCHEDULE=self.schedule.points)
        self.assertEqual(contrast_schedule.schedule_problems(k), [])
        for changed in ({'DEVICES': [0,1]}, {'VARIANT': 'sft'}, {'SDA_ENABLED': True}, {'DOP_ENABLED': True},
                        {'VALIDATE_EVERY': 1}, {'EDIT_TRAINING': True}, {'FUSED_STEP': True}, {'COMPILE':'block'},
                        {'CAPTION_PRIORITY_SCHEDULE': [[0, {'full': 1}]]}):
            self.assertTrue(contrast_schedule.schedule_problems(k | changed), changed)
        # Strength 1.0 still passes through normalization/blending; it is not Off.
        self.assertFalse(torch.equal(self.transform(self.raw,1.,.25), self.raw))

    def train(self, schedule, step):
        contrast_at, noise = definitions('step.py', 'TrainStep', ['contrast_at','noise'],
            _move=lambda x, d:x, noise_latents=lambda z, n, s, q:(z,n),
            comfy_positive_conditioning=self.transform, Prepared=lambda z,t,*args:t)
        ns = NS(positive_contrast_schedule=schedule,positive_contrast=1.5,positive_contrast_enabled=True,
                positive_contrast_blend=.25,positive_contrast_blend_left=.15,positive_contrast_blend_right=.35,
                sample_sigma=lambda *args:torch.ones(1),sigma_gen=None,device='cpu',static_noise=None,
                fixed_image_noise=False,noise_gen=torch.Generator().manual_seed(7),
                weighting=lambda sigma,w:w,mask_of=lambda b:None)
        ns.contrast_at = lambda n:contrast_at(ns,n)
        batch = NS(seq=NS(batch=1),latents=torch.zeros(3),text=self.raw,weight=torch.ones(1))
        return noise(ns,batch,step)

    def preview(self, schedule, step):
        later, = definitions('build/loop.py', 'PipelineImages', ['_later'],
                             comfy_positive_conditioning=self.transform)
        end, = definitions('callbacks/evaluate.py', 'SampleGrid', ['on_step_end'])
        generated, written = {}, []
        pipe = NS(generate=lambda **kw:(generated.update(kw) or NS(images=[])))
        renderer = NS(static_noise=None,live_text=None,positive_contrast=(1.5,.25,.15,.35),
                      positive_contrast_schedule=schedule,pipe=pipe,autocast=nullcontext)
        settings = {'prompts':['one'],'prompt_embeds':[self.raw],'negative_embeds':[self.raw.clone()]}
        sample = NS(settings=settings,pipeline=lambda **kw:later(renderer,**kw),
                    contrast_schedule=schedule,model=NS(training=True,eval=lambda:None,train=lambda x:None),
                    eval_mode=lambda:None,train_mode=lambda:None,write=lambda n,images:written.append(n),
                    columns=0,logger=NS(log_images=lambda *a:None))
        end(sample,NS(step=step),None)
        self.assertEqual(written, [step])
        self.assertNotIn('_positive_contrast_checkpoint_step', settings)
        self.assertNotIn('_positive_contrast_checkpoint_step', generated)
        self.assertTrue(torch.equal(generated['negative_embeds'][0],self.raw))
        return generated['prompt_embeds'][0]

    def test_training_and_actual_preview_agree_across_resume(self):
        original=self.raw.clone()
        for k in (0,1,3,4,5,8):
            with self.subTest(step=k):
                training=self.train(self.schedule,k)
                preview=self.preview(self.schedule,k)
                expected=self.transform(self.raw,self.schedule.at(k),.25,.15,.35)
                self.assertTrue(torch.equal(training,expected))
                self.assertTrue(torch.equal(preview,expected))
        self.assertTrue(torch.equal(self.raw,original))
        for k in (0,4,9):
            self.assertTrue(torch.equal(self.train(None,k),self.preview(None,k)))
            self.assertTrue(torch.equal(self.train(None,k),self.transform(self.raw,1.5,.25)))

    def test_checkpoint_restore_checks_full_recipe_before_loading(self):
        qualified='kohakumoss.training.contrast_schedule'
        with patch.dict(sys.modules,{qualified:contrast_schedule}):
            self._checkpoint_roundtrip()

    def _checkpoint_roundtrip(self):
        save, restore = definitions('drivers/common.py','Parts',['__call__','restore'])
        loaded=[]
        state_part=NS(state_dict=lambda:{},load_state_dict=lambda data:loaded.append(data))
        step=NS(contrast_recipe=lambda:self.schedule.identity(.25,.15,.35),
                rng_state=lambda:{},load_rng_state=lambda data:loaded.append(data))
        parts=NS(trainable=NS(state_dict=state_part.state_dict, state_metadata=lambda:{},
                             load_state_dict=state_part.load_state_dict),
                 ema=state_part,bundle=state_part,step=step,loader=state_part,extra=lambda:{})
        state=NS(tokens=0,samples=0,joint_sq=0,text_tokens=0)
        before=save(parts,state)
        before['state']['step']=3
        before['state']=json.loads(json.dumps(before['state']))
        restore(parts,before,state)
        self.assertEqual(state.step,3)
        self.assertEqual(len(loaded),5)
        self.assertTrue(torch.equal(self.train(self.schedule,state.step),self.preview(self.schedule,state.step)))
        for substitute in (lambda:None, lambda:self.schedule.identity(.4,.15,.35),
                           lambda:ContrastSchedule([[0,1.5],[6,1.]]).identity(.25,.15,.35)):
            step.contrast_recipe=substitute
            loaded.clear()
            with self.assertRaisesRegex(ValueError,'schedule differs'):
                restore(parts,before,state)
            self.assertEqual(loaded, [])
        legacy=save(parts,state)
        legacy['state'].pop(contrast_schedule.KEY,None)
        legacy['state']['step']=3
        step.contrast_recipe=lambda:None
        restore(parts,legacy,state)  # prior scalar checkpoint remains compatible
        step.contrast_recipe=lambda:self.schedule.identity(.25,.15,.35)
        loaded.clear()
        with self.assertRaisesRegex(ValueError,'schedule differs'):
            restore(parts,legacy,state)
        self.assertEqual(loaded, [])


if __name__ == '__main__':
    unittest.main()
