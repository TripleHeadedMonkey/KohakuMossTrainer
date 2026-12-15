"""Compose MOSS and live Qwen adapter state for the standard training driver."""
import torch
from kohakumoss.training.optim.groups import build_param_groups


class CompositeTrainable:
    PREFIX = 'qwen_text_adapter.'
    CONFIG = '__qwen_adapter_config__'

    def __init__(self, moss, text, text_only=False, text_lr=None):
        self.moss, self.text, self.text_only = moss, text, text_only
        self.text_lr=text_lr
        if text_only:
            for p in moss.trainable_params():
                p.requires_grad_(False)
        self.prewarm_stats = getattr(moss, 'prewarm_stats', {})

    def named_trainable(self):
        main = [] if self.text_only else list(self.moss.named_trainable())
        return main + [(self.PREFIX + n, p) for n, p in self.text.model.named_parameters() if p.requires_grad]

    def trainable_params(self):
        return [p for _, p in self.named_trainable()]

    def param_groups(self, lr, **rules):
        # Preserve LyCORIS-specific grouping and append groups for text adapters.
        main = [] if self.text_only else self.moss.param_groups(lr, **rules)
        names = [(self.PREFIX + n, p) for n, p in self.text.model.named_parameters() if p.requires_grad]
        return main + build_param_groups(names, lr if self.text_lr is None else self.text_lr, rules.get('weight_decay', 0.0),
                        rules.get('rules', 'moss'), use_muon=rules.get('use_muon', False),
                        anchors=rules.get('anchors'))

    def state_dict(self):
        state = {} if self.text_only else dict(self.moss.state_dict())
        state.update({self.PREFIX + k: v for k, v in self.text.state_dict().items()})
        state[self.CONFIG] = torch.tensor([self.text.rank, self.text.alpha,
                                          1 if self.text.algo == 'loha' else 0], dtype=torch.float32)
        return state

    def load_state_dict(self, state):
        text = {k[len(self.PREFIX):]: v for k, v in state.items() if k.startswith(self.PREFIX)}
        config = state.get(self.CONFIG)
        expected = torch.tensor([self.text.rank, self.text.alpha,
                                 1 if self.text.algo == 'loha' else 0], dtype=torch.float32)
        if config is None or not torch.equal(config.cpu(), expected):
            raise ValueError('Qwen adapter algorithm, rank or alpha does not match checkpoint')
        main = {k: v for k, v in state.items() if not k.startswith(self.PREFIX) and k != self.CONFIG}
        if self.text_only and main:
            raise ValueError('Checkpoint includes transformer adapter state in text-only mode')
        if not self.text_only:
            self.moss.load_state_dict(main)
        self.text.load_state_dict(text)

    def state_metadata(self):
        return {**self.moss.state_metadata(), 'text_adapter_algo': self.text.algo,
                'text_adapter_rank': str(self.text.rank), 'text_adapter_alpha': str(self.text.alpha)}

    def __getattr__(self, name):
        return getattr(self.moss, name)
