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

"""Run the 4-fold LOYO selection protocol (2019-2022) and save derived outputs."""

from __future__ import annotations

import argparse
import logging

from da_paper import config, io, loyo

LOGGER = logging.getLogger(__name__)


def _get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', help='released archive (DA_DATA_DIR)')
    parser.add_argument('--output-dir', help='outputs root (DA_OUTPUT_DIR)')
    return parser.parse_args()


def _main() -> None:
    args = _get_args()
    logging.basicConfig(
        level=logging.INFO, format='%(asctime)s %(name)s: %(message)s'
    )
    paths = config.Paths.from_env(args.data_dir, args.output_dir)
    metadata = io.load_evaluation_metadata(paths)
    da_sums = io.load_yearly_sums(paths, ('baseline', 'data_assimilation'))
    arp_sums = io.load_yearly_sums(paths, ('post_processing_arp',))
    protocol = loyo.run_protocol(da_sums, arp_sums, metadata)
    io.save_protocol(paths, protocol)


if __name__ == '__main__':
    _main()
