# Modified for THM Kohaku Toolkit compatibility; see THM_RUNTIME.md.
"""DeviceBatch: a HostBatch moved to the compute device with its SeqInfo."""

from dataclasses import dataclass

from torch import Tensor

from kohakumoss.types.seqinfo import SeqInfo


@dataclass
class DeviceBatch:
    """Packed batch on device. `latents` [N_img, C] and `text` [N_txt, text_dim] may be
    None when encoders run online (then `pixels` / `prompts` are set)."""

    ids: Tensor
    seq: SeqInfo
    latents: Tensor | None
    text: Tensor | None
    text_drop: Tensor
    weight: Tensor
    loss_mask: Tensor | None = None
    outside_mask: Tensor | None = None
    dop_text: Tensor | None = None
    dop_reference_text: Tensor | None = None
    dop_seq: SeqInfo | None = None
    dop_hits: Tensor | None = None
    priority_text: dict | None = None
    pixels: list | None = None
    prompts: list[str] | None = None
    reference_latents: Tensor | None = None
    official_reference_grids: tuple[tuple[tuple[int,int],...],...] | None = None
    official_isolate_refs: bool = True
