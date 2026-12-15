# Modified for THM Kohaku Toolkit compatibility; see THM_RUNTIME.md.
"""Timestep (sigma) samplers, selected through TIMESTEPS."""

from kohakumoss.diffusion.timestep.moss import (
    TECH_REPORT_STAGE3,
    MossTimestep,
    moss_pmf,
)
from kohakumoss.diffusion.timestep.shift import shift_sigma
from kohakumoss.diffusion.timestep.simple import LogitNormalTimestep, UniformTimestep
from kohakumoss.diffusion.timestep.aitk_content import AitkSigmoidTimestep
from kohakumoss_common.registry import Registry

TIMESTEPS = Registry("timestep sampler")
TIMESTEPS.add("moss", MossTimestep)
TIMESTEPS.add("uniform", UniformTimestep)
TIMESTEPS.add("logit_normal", LogitNormalTimestep)
TIMESTEPS.add("aitk_sigmoid", AitkSigmoidTimestep)

__all__ = [
    "TECH_REPORT_STAGE3",
    "TIMESTEPS",
    "LogitNormalTimestep",
    "MossTimestep",
    "UniformTimestep",
    "moss_pmf",
    "shift_sigma",
]
