"""Factored AdaFactor moments for single-GPU BF16 training with block swap."""
import torch
from kohakumoss.offload.optim.stream_optim import StreamedAdamW

def state_shapes(shape):
    return (tuple(shape[:-1]), (*shape[:-2],shape[-1])) if len(shape)>=2 else (tuple(shape),(0,))

@torch.no_grad()
def factored_update(master,g,row,col,step,group,found=None):
    ok=~found.bool() if found is not None else torch.ones((),device=g.device,dtype=torch.bool)
    step.add_(ok.to(step.dtype))
    mix=step.clamp_min(1).pow(-0.8)
    grad=g.nan_to_num_(nan=0.0,posinf=0.0,neginf=0.0).mul_(ok)
    sq=grad.square().add_(1e-30)
    old_mix=mix*ok
    if grad.ndim>=2:
        row.lerp_(sq.mean(dim=-1),old_mix)
        col.lerp_(sq.mean(dim=-2),old_mix)
        r=(row/row.mean(dim=-1,keepdim=True).clamp_min(1e-30)).clamp_min(1e-30).rsqrt().unsqueeze(-1)
        c=col.clamp_min(1e-30).rsqrt().unsqueeze(-2)
        update=grad.mul_(r).mul_(c)
    else:
        row.lerp_(sq,old_mix)
        update=grad.mul_(row.clamp_min(1e-30).rsqrt())
    del sq
    update.div_((torch.linalg.vector_norm(update)/update.numel()**0.5).clamp_min(1.0))
    lr=group['lr']
    master.mul_(1-lr*group.get('weight_decay',0.0)*ok).add_(update,alpha=-lr)


class StreamedAdafactor(StreamedAdamW):
    handles_decay_to_one = False
    moment_shapes = staticmethod(state_shapes)
    update_streamed = staticmethod(factored_update)

    def __init__(self, weight_stream, **kwargs):
        if kwargs.get("device_states") or not weight_stream.bf16_masters:
            raise ValueError("Streamed AdaFactor needs one BF16 host master and host moments")
        super().__init__(weight_stream, state_slots=2, **kwargs)

    def slot_state(self, shape):
        return tuple(torch.empty(s, dtype=torch.float32, device=self.device)
                     for s in (tuple(shape), *state_shapes(shape)))

    def load_state_dict(self, state):
        expected = {f"{i}:{name}" for i, name in self.state_keys}
        if set(state) != expected:
            raise ValueError("Checkpoint streamed optimizer keys do not match this job")
        for key in self.state_keys:
            m, v, step = state[f"{key[0]}:{key[1]}"]
            if (m.shape, v.shape) != tuple(t.shape for t in self.moments[key]):
                raise ValueError(f"Checkpoint does not contain factored optimizer state: {key}")
        super().load_state_dict(state)
