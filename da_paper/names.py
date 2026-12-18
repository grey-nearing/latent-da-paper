# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Configuration identifiers: parsing, formatting and paper labels.

Released identifiers
--------------------
* ``baseline`` - the global model without assimilation.
* ``S_w<W>_lr<LR>`` - static embedding only; window ``W`` days, learning
  rate ``LR``.
* ``HS_w<W>_lr<LR>_r<R>`` - hindcast + static embeddings; dynamic learning
  rate ``LR``, static : dynamic ratio ``R``.
* ``T_w<W>_lr<LR>_r<R>`` - all three embeddings.
* ``pp_kappa<K>`` - AR(1) error post-processing with persistence ``K``.

The raw experiment names (``S58_HS_w90_lrd0.01_r1_bgn0.25``,
``AR1_postprocess_rho0.75``, ``E_baseline_0da``) only occur in the
provenance scripts that read the model output stores; :func:`release_id`
maps them to the released identifiers.
"""

import dataclasses
import re

from da_paper import config

_DA_PATTERN = re.compile(r'^(S|HS|T)_w(\d+)_lr([0-9.e-]+)(?:_r([0-9.]+))?$')
_PP_PATTERN = re.compile(r'^pp_kappa([0-9.]+)$')
_RAW_DA_PATTERN = re.compile(
    r'^S58_(S|HS|T)_w(\d+)_lr[ds]?([0-9.e-]+)(?:_r([0-9.]+))?_bgn0\.25$'
)
_RAW_PP_PATTERN = re.compile(r'^AR1_postprocess_rho([0-9.]+)$')
_RAW_BASELINE = 'E_baseline_0da'

#: Short paper descriptions of the embedding families.
FAMILY_LABELS: dict[str, str] = {
    'S': 'static',
    'HS': 'hindcast + static',
    'T': 'all three',
}


def _num(x: float) -> str:
    """Format the shortest plain decimal representation (``0.01``, ``1``)."""
    return f'{x:g}'


@dataclasses.dataclass(frozen=True)
class DAConfig:
    """Hyperparameters of one data-assimilation configuration.

    Parameters
    ----------
    family : str
        ``'S'``, ``'HS'`` or ``'T'``.
    window : int
        Assimilation window length in days.
    learning_rate : float
        Learning rate (dynamic learning rate for HS and T).
    ratio : float
        Static : dynamic learning-rate ratio; ``1.0`` for family S, whose
        only learning rate is the static one.
    """

    family: str
    window: int
    learning_rate: float
    ratio: float

    @property
    def id(self) -> str:
        """Return the released configuration identifier."""
        stem = f'{self.family}_w{self.window}_lr{_num(self.learning_rate)}'
        if self.family == 'S':
            return stem
        return f'{stem}_r{_num(self.ratio)}'

    def label(self) -> str:
        """Describe the configuration for captions and legends."""
        text = (
            f'{FAMILY_LABELS[self.family]}, w = {self.window} d, '
            f'lr = {_num(self.learning_rate)}'
        )
        if self.family != 'S':
            text += f', ratio = {_num(self.ratio)}'
        return text


def parse_da(config_id: str) -> DAConfig | None:
    """Parse a released DA identifier; ``None`` if it is not one."""
    match = _DA_PATTERN.match(str(config_id))
    if match is None:
        return None
    family, window, lr, ratio = match.groups()
    return DAConfig(
        family=family,
        window=int(window),
        learning_rate=float(lr),
        ratio=1.0 if ratio is None else float(ratio),
    )


def is_da(config_id: str) -> bool:
    """Tell whether the identifier is a data-assimilation configuration."""
    return parse_da(config_id) is not None


def pp_config(kappa: float) -> str:
    """Return the released identifier of the PP configuration ``kappa``."""
    return f'pp_kappa{_num(kappa)}'


def kappa_of(config_id: str) -> float | None:
    """Return the persistence coefficient of a PP identifier, else ``None``."""
    match = _PP_PATTERN.match(str(config_id))
    return None if match is None else float(match.group(1))


def is_pp(config_id: str) -> bool:
    """Tell whether the identifier is a post-processing configuration."""
    return kappa_of(config_id) is not None


def release_id(raw: str) -> str:
    """Map a raw experiment name to its released identifier.

    Raises
    ------
    ValueError
        If the name does not follow any of the known raw patterns.
    """
    name = str(raw)
    if name in (_RAW_BASELINE, 'Baseline', config.BASELINE):
        return config.BASELINE
    match = _RAW_PP_PATTERN.match(name)
    if match:
        return pp_config(float(match.group(1)))
    match = _RAW_DA_PATTERN.match(name)
    if match:
        family, window, lr, ratio = match.groups()
        return DAConfig(
            family,
            int(window),
            float(lr),
            1.0 if ratio is None else float(ratio),
        ).id
    if is_da(name) or is_pp(name):
        return name
    raise ValueError(f'unexpected configuration name: {raw!r}')


def raw_id(config_id: str) -> str:
    """Map a released identifier back to the raw experiment folder name."""
    if config_id == config.BASELINE:
        return _RAW_BASELINE
    kappa = kappa_of(config_id)
    if kappa is not None:
        return f'AR1_postprocess_rho{_num(kappa)}'
    parsed = parse_da(config_id)
    if parsed is None:
        raise ValueError(f'unexpected configuration name: {config_id!r}')
    if parsed.family == 'S':
        return f'S58_S_w{parsed.window}_lrs{_num(parsed.learning_rate)}_bgn0.25'
    return (
        f'S58_{parsed.family}_w{parsed.window}_lrd{_num(parsed.learning_rate)}'
        f'_r{_num(parsed.ratio)}_bgn0.25'
    )


def all_da_configs() -> list[str]:
    """List the 112 released DA identifiers in sorted order."""
    ids = []
    for family in config.FAMILIES:
        for window in config.WINDOWS:
            for lr in config.LEARNING_RATES:
                ratios = (1.0,) if family == 'S' else config.RATIOS
                ids.extend(DAConfig(family, window, lr, r).id for r in ratios)
    return sorted(ids)


def all_pp_configs() -> list[str]:
    """List the 20 released PP identifiers in increasing ``kappa`` order."""
    return [pp_config(k) for k in config.PP_KAPPAS]


def window_pool(window: int) -> list[str]:
    """List the 28 DA identifiers with the given window length."""
    return [c for c in all_da_configs() if parse_da(c).window == window]


def scheme_label(name: str) -> str:
    """Return the paper label of a scheme for table rows."""
    if name == config.BASELINE:
        return 'Model without assimilation'
    return name
