# SPDX-License-Identifier: Apache-2.0
"""Upload a package zip to the Mini-GPT-SoVITS folder of the ModelScope repository below, with the token in $MS_TOKEN."""

import os
import sys
from pathlib import Path

from modelscope_hub import HubApi


REPOSITORY = "XXXXRT/GPT-SoVITS-Packages"

archive = Path(sys.argv[1])
path_in_repo = f"Mini-GPT-SoVITS/{archive.name}"
HubApi(token=os.environ["MS_TOKEN"]).upload_file(
    REPOSITORY, "model", archive, path_in_repo, commit_message=f"Add {archive.name}"
)
print(f"https://modelscope.cn/models/{REPOSITORY}/file/view/master/{path_in_repo}")
