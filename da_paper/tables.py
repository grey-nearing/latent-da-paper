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

r"""Writing tables as Copernicus LaTeX tabulars, CSV and Markdown.

A table is handed over twice: as a numeric frame (written to CSV
unchanged, so that regression tests compare numbers) and as a frame of
already formatted strings (written to ``.tex`` and ``.md``). Formatting
helpers produce the manuscript's cell styles: signed percentages,
``$\\mathbf{}$`` for the best out-of-sample value and ``\\mathit{}`` for
in-sample oracle rows.
"""

import logging
from pathlib import Path

import pandas as pd

LOGGER = logging.getLogger(__name__)


def signed(value: float, decimals: int = 1) -> str:
    """Format a signed number (``+47.8`` / ``-0.4``)."""
    return f'{value:+.{decimals}f}'


def tex_number(value: float, decimals: int = 1, *, signed_: bool = True) -> str:
    """Format a math-mode number (``$+47.8$`` or ``$-0.4$``)."""
    text = f'{value:+.{decimals}f}' if signed_ else f'{value:.{decimals}f}'
    return f'${text}$'


def tex_bold(value: float, decimals: int = 1) -> str:
    r"""Format a bold math-mode signed number (``$\mathbf{+47.8}$``)."""
    return f'$\\mathbf{{{value:+.{decimals}f}}}$'


def tex_italic(value: float, decimals: int = 1) -> str:
    r"""Format an italic math-mode signed number (``$+\mathit{48.1}$``)."""
    sign = '+' if value >= 0 else '-'
    return f'${sign}\\mathit{{{abs(value):.{decimals}f}}}$'


def tex_tabular(
    header: list[list[str]],
    body: list[list[str]],
    column_format: str,
    *,
    midrules_before: tuple[int, ...] = (),
) -> str:
    r"""Assemble a Copernicus ``tabular`` (``\tophline`` ... ``\bottomhline``).

    Parameters
    ----------
    header : list[list[str]]
        Header rows (cells already in LaTeX).
    body : list[list[str]]
        Body rows.
    column_format : str
        E.g. ``'lccccccc'``.
    midrules_before : tuple[int, ...]
        Body row indices preceded by a ``\\middlehline``.
    """
    lines = [f'\\begin{{tabular}}{{{column_format}}}', '\\tophline']
    lines += [' & '.join(row) + r' \\' for row in header]
    lines.append('\\middlehline')
    for i, row in enumerate(body):
        if i in midrules_before:
            lines.append('\\middlehline')
        lines.append(' & '.join(row) + r' \\')
    lines += ['\\bottomhline', '\\end{tabular}', '']
    return '\n'.join(lines)


def markdown_table(header: list[str], body: list[list[str]]) -> str:
    """Assemble a GitHub-flavoured Markdown table from string cells."""
    esc = lambda cell: str(cell).replace('|', r'\|')
    lines = [
        '| ' + ' | '.join(esc(h) for h in header) + ' |',
        '|' + '|'.join(['---'] * len(header)) + '|',
    ]
    lines += ['| ' + ' | '.join(esc(c) for c in row) + ' |' for row in body]
    return '\n'.join(lines) + '\n'


def write_table(
    out_dir: Path,
    stem: str,
    numeric: pd.DataFrame,
    tex: str,
    markdown: str,
) -> None:
    """Write ``<stem>.csv`` (numbers), ``<stem>.tex`` and ``<stem>.md``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    numeric.to_csv(out_dir / f'{stem}.csv', index=False)
    (out_dir / f'{stem}.tex').write_text(tex)
    (out_dir / f'{stem}.md').write_text(markdown)
    LOGGER.info('Wrote %s.{csv,tex,md} to %s', stem, out_dir)
