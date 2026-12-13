import ctypes as C
from pathlib import Path
import inspect
import torch
from triton.runtime.jit import JITFunction
try:
    from ._loader import load_lib
except ImportError:
    from _loader import load_lib
lib=load_lib('libstep.so')
lib.launch.argtypes=[C.c_void_p,C.c_void_p]
fields=[
 'pos_ptr seq_lens_ptr input_ids_ptr logits_indices_ptr expanded_idx_mapping_ptr expanded_local_pos_ptr idx_mapping_ptr num_computed_tokens_ptr last_sampled_tokens_ptr draft_tokens_ptr',
 'positions_ptr prefill_delta_ptr', 'context query_out token_ids',
 'src_block_table_ptrs dst_block_table_ptrs block_table_strides num_blocks_ptr',
 'block_sizes slot_mapping_enabled slot_mappings_ptr',
 'state_idx_ptr num_accepted_tokens_ptr src_col_ptr token_bias_ptr batch_num_accepted_out_ptr replay_accepted_ptr verified_ptr side_ptr spec_replay_ptr spec_map_ptr spec_ckpt_token_ptr spec_ckpt_slot_ptr plain_replay_ptr plain_map_ptr plain_ckpt_slot_ptr block_table_ptrs_ptr decode_ckpt_slots_ptr',
 'state_output_ptrs spec_sequence_masks_out spec_query_start_loc_out num_accepted_out state_selector_out',
 'spec_state_indices_ptr spec_sequence_masks_ptr spec_query_start_loc_ptr out_num_accepted_ptr',
 'block_table_ptr token_to_req_ptr logical_positions_ptr slot_mapping_ptr k_work_metadata_ptr',
 'token_to_req_ptr logical_positions_ptr slot_mapping_ptr']
names='_prepare_batch_inputs_fused_kernel _prepare_rope_positions_kernel _prepare_ngram _gather_block_tables_kernel _compute_slot_mappings_kernel _preprocess_mamba_align_and_spec_replay_kernel _dflash2_gdn_group_metadata_kernel _prepare_ple_short_conv_spec_metadata_kernel _build_qsa_metadata_kernel _build_qsa_metadata_kernel'.split()
original=JITFunction.run
bindings=[]

def collect(fn,*args,grid,warmup,**kw):
    if fn.fn.__name__ in names:
        i=len(bindings);assert names[i]==fn.fn.__name__
        sig=inspect.signature(fn.fn);b=sig.bind(*args,**{k:v for k,v in kw.items() if k in fn.arg_names});b.apply_defaults();vals=b.arguments
        bindings.append([vals[k] for k in fields[i].split()])
        if i==5:
            global old
            old=[bindings[5][k].clone() for k in (0,1,6,7)]
    return original(fn,*args,grid=grid,warmup=warmup,**kw)

def begin():
    bindings.clear();JITFunction.run=collect

class Step:
    def __init__(self,runner):
        JITFunction.run=original
        assert len(bindings)==10 and not runner._speculator_uses_target_attn_meta
        self.runner=runner
        fields_flat=[x for args in bindings for x in args]
        self.feed=(C.c_void_p*len(fields_flat))(*(x.data_ptr() for x in fields_flat))
        self.binding=tuple(fields_flat)
        self.first=True
        outputs=[x for i,ix in enumerate(([0,1,2,3,4,5],[0],[0,1],[],[2],[0,1,2,3,4,6,7,8,9,10,11,12,13,14],[1,2,3,4],[0,1,2,3],[0,1,2,3,4],[0,1,2])) for x in (bindings[i][k] for k in ix)]
        outputs+=list(runner.block_tables.input_block_tables)
        gold=[x.clone() for x in outputs]
        for k,v in zip((0,1,6,7),old):bindings[5][k].copy_(v)
        self.launch()
        diffs=[i for i,(x,y) in enumerate(zip(outputs,gold)) if not torch.equal(x,y)]
        assert not diffs,[(i,(outputs[i]!=gold[i]).nonzero()[:8].tolist()) for i in diffs]
        print(f'[step-test] rank={torch.cuda.current_device()} outputs={len(gold)} exact=1',flush=True)
    def launch(self):
        assert lib.launch(self.feed,torch.cuda.current_stream().cuda_stream)==0
    def replay(self):
        r=self.runner
        self.feed[3]=r.input_buffers.logits_indices.data_ptr()
        self.feed[4]=r.input_buffers.expanded_idx_mapping.data_ptr()
        self.feed[5]=r.input_buffers.expanded_local_pos.data_ptr()
        self.feed[6]=r.input_buffers.idx_mapping.data_ptr()
        self.feed[11]=r.model_state.rope_state.prefill_delta.gpu.data_ptr()
        self.feed[18]=r.block_tables.num_blocks.gpu.data_ptr()
        self.launch()
        if self.first:
            print(f'[step] rank={torch.cuda.current_device()} kernels=10 m=8',flush=True);self.first=False
