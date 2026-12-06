"""Real tiny JAX model + actual upstream prefix prefill, without a checkpoint.

Tokenization is a fixed test adapter. This verifies state/cache APIs, not model
capability or the full-checkpoint gate. Run in the configured allm environment.
"""
import unittest
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from gemma import gm
from gemma.diffusion import _models, _sampler
from gemma.gm.nn.gemma4 import _config, _modules
from gemma.gm.utils import _types
from unittest import mock

from exp_code.dynamic_revision.context import array_hash, fork_context, prepare_context, park_context, activate_context
from exp_code.dynamic_revision.conditions import advance_branch, apply_condition_edit


class TinyChat:
    """Production prefill/model with deterministic tiny-vocabulary input IDs."""
    def __init__(self, model, params, config):
        self.model, self.params, self.config = model, params, config
        self.tokenizer = gm.testing.DummyTokenizer()
        self.cache_length, self.max_out_length, self.pad_length = 16, 3, None
        self.sampling = None

    def _get_inputs(self, **kwargs):
        ids = [1,7,8,9] if 'updated' in kwargs['prompt'][0] else [1,5,6]
        return _types.Input(text=jnp.array([ids], dtype=jnp.int32), images=None,
                            config=self.config.input_config)

    def _initialize_sampler_loop(self, sampling):
        return _sampler.DiffusionSampler(model=self.model, end_tokens=(), forbidden_tokens=(),
            sampling=None, cache_length=16, special_tokens=None, canvas_length=3,
            max_denoising_steps=4, text_vocab_size=32)


class RevisionIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cfg = _config.TransformerConfig(num_embed=32, embed_dim=8, num_heads=2,
            num_kv_heads=1, head_dim=4, hidden_dim=16,
            attention_types=[_modules.AttentionType.GLOBAL], kv_cache_sharing_config=None,
            use_post_attn_norm=True, use_post_ffw_norm=True, final_logit_softcap=None,
            global_rope_proportion=1.)
        model = _models.DiffusionGemma_26B_A4B(config=cfg)
        params = model.init(jax.random.PRNGKey(7), tokens=jnp.ones((1,3),jnp.int32),
            sc_embeddings=jnp.zeros((1,3,8)), method=model.call_with_self_conditioning)['params']
        cls.chat = TinyChat(model, params, cfg)

    def test_real_input_and_prefill_recompute_cache_and_positions(self):
        old = prepare_context(self.chat, ['original'], 11)
        new = prepare_context(self.chat, ['updated'], 11)
        self.assertEqual(old.metadata['prompt_token_sha256'], array_hash(jnp.array([[1,5,6]],jnp.int32)))
        self.assertNotEqual(old.metadata['prefix_kv_sha256'], new.metadata['prefix_kv_sha256'])
        self.assertEqual(old.metadata['canvas_start_positions'], [3])
        self.assertEqual(new.metadata['canvas_start_positions'], [4])

    def test_active_fork_uses_new_kv_without_resetting_rng_time_or_canvas(self):
        source = prepare_context(self.chat, ['original'], 11)
        target = prepare_context(self.chat, ['updated'], 11)
        engine = source.engine
        engine.until(1)
        engine.save('t1')
        before = engine.state
        fork = fork_context(engine, target, mode='active', policy='reuse', snapshot='t1')
        self.assertIs(fork.cache, target.engine.cache)
        self.assertEqual(fork.state.step, 1)
        np.testing.assert_array_equal(fork.state.canvas, before.canvas)
        np.testing.assert_array_equal(jax.random.key_data(fork.state.rng),jax.random.key_data(before.rng))
        np.testing.assert_array_equal(fork.positions, target.engine.positions)
        fork.step()
        self.assertEqual(fork.recorder.events[-1]['position_offsets'].tolist(), [4])
        self.assertEqual(fork.state.step, 2)
        self.assertIs(engine.state, before)

    def test_same_context_fork_replays_actual_sampling_exactly(self):
        context = prepare_context(self.chat, ['original'], 11)
        engine = context.engine
        engine.until(1)
        engine.save('t1')
        fork = fork_context(engine, context, mode='active', policy='reuse', snapshot='t1')
        expected = engine.run()
        actual = fork.run()
        for field in ('canvas','sc_embeddings','sc_logits','done'):
            np.testing.assert_array_equal(getattr(actual,field), getattr(expected,field))
        for a,b in zip(engine.recorder.events,fork.recorder.events,strict=True):
            for key in ('before','sampled','accepted','after','entropy'):
                np.testing.assert_array_equal(a[key], b[key])


class WideTinyChat(TinyChat):
    def __init__(self, *args):
        super().__init__(*args)
        self.cache_length,self.max_out_length=512,256

    def _initialize_sampler_loop(self,sampling):
        return _sampler.DiffusionSampler(model=self.model,end_tokens=(),forbidden_tokens=(),
            sampling=None,cache_length=512,special_tokens=None,canvas_length=256,
            max_denoising_steps=4,text_vocab_size=32)


class FixedTwoStops:
    def should_stop(self,*,step,**kwargs):
        return jnp.array([step>=1,step>=3])


class TwoBatchChat(WideTinyChat):
    def _get_inputs(self,**kwargs):
        ids=[1,7,8,9] if 'updated' in kwargs['prompt'][0] else [1,5,6]
        return _types.Input(text=jnp.tile(jnp.array([ids],jnp.int32),(2,1)),images=None,
                            config=self.config.input_config)

    def _initialize_sampler_loop(self,sampling):
        return _sampler.DiffusionSampler(model=self.model,end_tokens=(),forbidden_tokens=(),
            sampling=None,cache_length=512,special_tokens=None,canvas_length=256,
            max_denoising_steps=4,text_vocab_size=32,early_stop_fn=FixedTwoStops())


class ConditionIntegrationTests(RevisionIntegrationTests):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.chat=WideTinyChat(cls.chat.model,cls.chat.params,cls.chat.config)

    def branch(self,step=1):
        original=prepare_context(self.chat,['original'],11)
        updated=prepare_context(self.chat,['updated'],11)
        original.engine.until(step);original.engine.save('base')
        engine=fork_context(original.engine,updated,mode='active',policy='reuse',snapshot='base')
        engine.edits[-1]['context_label']='new'
        return original,updated,engine

    def test_swap_preserves_entropy_and_changes_only_one_feedback_row(self):
        _,_,engine=self.branch()
        before=engine.state
        condition=dict(context='new',sc='reuse',edit=dict(kind='swap'))
        case=dict(edit_site=dict(position=1,old_token=2,new_token=4))
        apply_condition_edit(engine,case,condition,0)
        np.testing.assert_array_equal(engine.state.canvas,before.canvas)
        np.testing.assert_array_equal(jax.random.key_data(engine.state.rng),jax.random.key_data(before.rng))
        np.testing.assert_array_equal(engine.state.sc_embeddings[:,2:],before.sc_embeddings[:,2:])
        a=jax.nn.softmax(before.sc_logits[0,1].astype(jnp.float32))
        b=jax.nn.softmax(engine.state.sc_logits[0,1].astype(jnp.float32))
        np.testing.assert_allclose(np.sort(a),np.sort(b),rtol=0,atol=1e-7)

    def test_two_pulses_and_repeat_have_exact_state_and_trace(self):
        original,updated,first=self.branch()
        case=dict(edit_site=dict(position=1,old_token=2,new_token=4))
        condition=dict(context='new',sc='reuse',edit=dict(kind='mix',toward='new',alpha=.5,pulses=2))
        first,delivery=advance_branch(first,case,condition,0)
        second=fork_context(original.engine,updated,mode='active',policy='reuse',snapshot='base')
        second,_=advance_branch(second,case,condition,0)
        self.assertEqual(delivery['applied_pulses'],2)
        for field in ('canvas','sc_embeddings','sc_logits','done'):
            np.testing.assert_array_equal(getattr(first.state,field),getattr(second.state,field))
        for a,b in zip(first.recorder.events,second.recorder.events,strict=True):
            np.testing.assert_array_equal(a['after'],b['after'])

    def test_canvas_and_joint_edit_roll_back_on_failed_second_operation(self):
        _,_,engine=self.branch()
        case=dict(edit_site=dict(position=1,old_token=2,new_token=4))
        before=engine.state;edits=list(engine.edits)
        with mock.patch.object(engine,'change_canvas',side_effect=ValueError('controlled failure')):
            with self.assertRaises(ValueError):
                apply_condition_edit(engine,case,dict(edit=dict(kind='joint',alpha=1.)),0)
        self.assertIs(engine.state,before)
        self.assertEqual(engine.edits,edits)
        apply_condition_edit(engine,case,dict(edit=dict(kind='canvas')),0)
        self.assertEqual(int(engine.state.canvas[0,1]),4)
        np.testing.assert_array_equal(engine.state.sc_embeddings,before.sc_embeddings)
        self.assertIs(engine.state.rng,before.rng)

    def test_declared_context_reversion_uses_original_kv_and_keeps_time(self):
        original,updated,engine=self.branch()
        condition=dict(context='new',sc='reuse',context_schedule=[dict(after_active_steps=2,context='old',sc='reset')])
        engine,delivery=advance_branch(engine,{},condition,0,contexts={'old':original,'new':updated})
        self.assertTrue(delivery['context_schedule_complete'])
        self.assertEqual(delivery['final_context'],'old')
        self.assertIs(engine.cache,original.engine.cache)
        self.assertEqual(engine.state.step,4)
        self.assertEqual(engine.recorder.events[-1]['position_offsets'].tolist(),[3])

    def test_late_reversion_is_not_claimed_when_schedule_ends_first(self):
        original,updated,engine=self.branch(step=3)
        condition=dict(context='new',sc='reuse',context_schedule=[dict(after_active_steps=2,context='old',sc='reuse')])
        _,delivery=advance_branch(engine,{},condition,0,contexts={'old':original,'new':updated})
        self.assertFalse(delivery['context_schedule_complete'])
        self.assertEqual(delivery['final_context'],'new')
        self.assertEqual(delivery['applied_context_switches'],[])

    def test_two_switch_cycle_preserves_continuous_time_and_final_cache(self):
        original,updated,engine=self.branch()
        condition=dict(context='new',sc='reuse',context_schedule=[
            dict(after_active_steps=1,context='old',sc='reuse'),
            dict(after_active_steps=2,context='new',sc='reuse')])
        engine,delivery=advance_branch(engine,{},condition,0,contexts={'old':original,'new':updated})
        self.assertTrue(delivery['context_schedule_complete'])
        self.assertEqual([e['after_completed_step'] for e in delivery['applied_context_switches']],[2,3])
        self.assertEqual([e['context'] for e in delivery['applied_context_switches']],['old','new'])
        self.assertEqual(engine.state.step,4)
        self.assertIs(engine.cache,updated.engine.cache)
        self.assertEqual([e['step'] for e in engine.recorder.events],list(range(4)))

    def test_two_identical_rebinds_match_uninterrupted_state_and_trace(self):
        original,updated,engine=self.branch()
        condition=dict(context='new',sc='reuse',context_schedule=[
            dict(after_active_steps=t,context='new',sc='reuse') for t in (1,2)])
        engine,delivery=advance_branch(engine,{},condition,0,contexts={'old':original,'new':updated})
        hold=fork_context(original.engine,updated,mode='active',policy='reuse',snapshot='base')
        hold.run()
        from exp_code.dynamic_revision.run import engine_signature
        self.assertEqual(len(delivery['applied_context_switches']),2)
        self.assertEqual(engine_signature(engine),engine_signature(hold))

    def test_host_cache_roundtrip_keeps_identical_branch(self):
        original,updated,first=self.branch()
        first.run()
        expected=np.array(first.state.canvas)
        cache_hash=[array_hash(x) for x in jax.tree.leaves(updated.engine.cache)]
        park_context(updated,branch=first)
        self.assertTrue(updated.cache_on_host)
        self.assertTrue(all(isinstance(x,np.ndarray) for x in jax.tree.leaves(first.cache)))
        activate_context(updated)
        self.assertFalse(updated.cache_on_host)
        self.assertEqual(cache_hash,[array_hash(x) for x in jax.tree.leaves(updated.engine.cache)])
        second=fork_context(original.engine,updated,mode='active',policy='reuse',snapshot='base')
        second.run()
        np.testing.assert_array_equal(second.state.canvas,expected)
        np.testing.assert_array_equal(second.state.sc_embeddings,first.state.sc_embeddings)
        self.assertIsInstance(second.state.sc_logits,np.ndarray)

    def test_compiled_callback_does_not_keep_retired_engine_alive(self):
        import gc,weakref
        context=prepare_context(self.chat,['original'],11)
        context.engine.step()
        reference=weakref.ref(context.engine)
        del context
        gc.collect()
        self.assertIsNone(reference())

    def test_correctness_gated_switch_waits_for_observed_current_answer(self):
        original,updated,engine=self.branch()
        condition=dict(context='new',sc='reuse',context_schedule=[dict(
            after_active_steps=1,context='old',sc='reuse',when_current_correct=True)])
        _,delivery=advance_branch(engine,{},condition,0,contexts={'old':original,'new':updated},
            readout=lambda e,label:dict(correct=e.state.step>=3,answer='fixture'))
        self.assertEqual(delivery['applied_context_switches'][0]['after_completed_step'],3)
        self.assertTrue(delivery['applied_context_switches'][0]['preceding_requirement_score']['correct'])

    def test_same_context_scheduled_rebind_matches_hold_exactly(self):
        original,updated,engine=self.branch()
        condition=dict(context='new',sc='reuse',context_schedule=[dict(after_active_steps=1,context='new',sc='reuse')])
        switched,delivery=advance_branch(engine,{},condition,0,contexts={'old':original,'new':updated})
        hold=fork_context(original.engine,updated,mode='active',policy='reuse',snapshot='base')
        hold.run()
        from exp_code.dynamic_revision.run import engine_signature
        self.assertTrue(delivery['context_schedule_complete'])
        self.assertEqual(engine_signature(switched),engine_signature(hold))

    def test_focus_stop_matches_native_frozen_output_while_other_member_continues(self):
        chat=TwoBatchChat(self.chat.model,self.chat.params,self.chat.config)
        original=prepare_context(chat,['original','original'],11)
        updated=prepare_context(chat,['updated','updated'],11)
        original.engine.until(1);original.engine.save('base')
        a=fork_context(original.engine,updated,mode='active',policy='reuse',snapshot='base')
        b=fork_context(original.engine,updated,mode='active',policy='reuse',snapshot='base')
        a,delivery=advance_branch(a,{},dict(context='new'),0,stop_on_focus=True)
        b,_=advance_branch(b,{},dict(context='new'),0)
        self.assertEqual(a.state.step,2);self.assertEqual(b.state.step,4)
        self.assertFalse(a.finished)
        np.testing.assert_array_equal(a.state.canvas[0],b.state.canvas[0])
        for x,y in zip(a.recorder.events,b.recorder.events[:2],strict=True):
            np.testing.assert_array_equal(x['after'][0],y['after'][0])
        self.assertEqual(delivery['continuation_scope'],'focus_adaptive_stop')

    def noise_fixture(self,original,engine):
        from exp_code.dynamic_revision.run import engine_signature
        initial=np.asarray(original.engine.recorder.events[0]['before'][0])
        current=np.asarray(engine.state.canvas[0])
        positions=np.flatnonzero(initial!=current)[:2]
        self.assertEqual(len(positions),2)
        return dict(focus=0,update_steps=[1],noise_replay=dict(source_step=1,
            source_state_trace_sha256=engine_signature(original.engine),require_accepted=False,
            sites=[dict(position=int(p),old_token_id=int(current[p]),noise_token_id=int(initial[p])) for p in positions]))

    def test_initial_noise_replay_changes_only_registered_canvas_sites(self):
        original,updated,engine=self.branch()
        case=self.noise_fixture(original,engine)
        from exp_code.dynamic_revision.known_cases import breakpoint_check
        self.assertTrue(breakpoint_check(case,original.engine,'base')['eligible'])
        before=engine.state
        apply_condition_edit(engine,case,dict(edit=dict(kind='initial_noise')),0)
        expected=np.asarray(before.canvas).copy()
        for site in case['noise_replay']['sites']:expected[0,site['position']]=site['noise_token_id']
        np.testing.assert_array_equal(engine.state.canvas,expected)
        for field in ('sc_embeddings','sc_logits','rng','done'):
            self.assertIs(getattr(engine.state,field),getattr(before,field))
        self.assertEqual(engine.state.step,before.step)
        case['noise_replay']['sites'][0]['noise_token_id']=(case['noise_replay']['sites'][0]['noise_token_id']+1)%32
        self.assertFalse(breakpoint_check(case,original.engine,'base')['eligible'])

    def test_initial_noise_after_sc_reset_advances_and_repeats_exactly(self):
        original,updated,unused=self.branch()
        from exp_code.dynamic_revision.run import engine_signature
        signatures=[]
        for _ in range(2):
            engine=fork_context(original.engine,updated,
                                mode='active',policy='reset',snapshot='base')
            self.assertIsNone(engine.state.sc_logits)
            case=self.noise_fixture(original,engine)
            apply_condition_edit(engine,case,dict(edit=dict(kind='initial_noise')),0)
            self.assertIsNone(engine.state.sc_logits)
            engine.step();signatures.append(engine_signature(engine))
        self.assertEqual(signatures[0],signatures[1])

    def test_invalid_noise_site_leaves_state_and_edits_unchanged(self):
        original,updated,engine=self.branch()
        case=self.noise_fixture(original,engine)
        case['noise_replay']['sites'][1]['old_token_id']=(case['noise_replay']['sites'][1]['old_token_id']+1)%32
        before=engine.state;edits=list(engine.edits)
        with self.assertRaises(ValueError):
            apply_condition_edit(engine,case,dict(edit=dict(kind='initial_noise')),0)
        self.assertIs(engine.state,before)
        self.assertEqual(engine.edits,edits)


if __name__ == '__main__':unittest.main()
