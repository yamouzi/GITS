import sys
import os
import logging
import importlib.util
from typing import Optional

import torch
import torch.nn as nn
from torch_geometric.data import Data

PTV3_PARENT = "/path/to/PTv3"
if PTV3_PARENT not in sys.path:
    sys.path.insert(0, PTV3_PARENT)

from PointTransformerV3.model import PointTransformerV3

log = logging.getLogger(__name__)


class PTv3(nn.Module):

    def __init__(
        self,
        in_channels: int = 8,
        output_nc: int = 256,
        grid_size: float = 0.2,
        enable_flash: bool = False,
        enable_rpe: bool = False,
        shuffle_orders: bool = False,
        stride=(2, 2, 2, 2),
        enc_depths=(2, 2, 2, 6, 2),
        enc_channels=(32, 64, 128, 256, 512),
        enc_num_head=(2, 4, 8, 16, 32),
        enc_patch_size=(128, 128, 128, 128, 128),
        dec_depths=(2, 2, 2, 2),
        dec_channels=(64, 64, 128, 256),
        dec_num_head=(4, 4, 8, 16),
        dec_patch_size=(128, 128, 128, 128),
        drop_path: float = 0.1,
        order=("z", "z-trans"),
        enc_patch_size_override: Optional[tuple] = None,
        dec_patch_size_override: Optional[tuple] = None,
        **kwargs,
    ):
        super().__init__()

        self._in_channels = in_channels
        self._output_nc = output_nc
        self._grid_size = grid_size

        _enc_patch = enc_patch_size_override or enc_patch_size
        _dec_patch = dec_patch_size_override or dec_patch_size

        log.info("[PTv3] 实例化 PointTransformerV3:")
        log.info("  in_channels=%d, output_nc=%d, grid_size=%.2f", in_channels, output_nc, grid_size)
        log.info("  enable_flash=%s, enable_rpe=%s", enable_flash, enable_rpe)
        log.info("  enc_depths=%s", str(enc_depths))
        log.info("  enc_channels=%s", str(enc_channels))
        log.info("  enc_patch_size=%s", str(_enc_patch))

        self._ptv3 = PointTransformerV3(
            in_channels=in_channels,
            order=order,
            stride=stride,
            enc_depths=enc_depths,
            enc_channels=enc_channels,
            enc_num_head=enc_num_head,
            enc_patch_size=_enc_patch,
            dec_depths=dec_depths,
            dec_channels=dec_channels,
            dec_num_head=dec_num_head,
            dec_patch_size=_dec_patch,
            enable_flash=enable_flash,
            enable_rpe=enable_rpe,
            shuffle_orders=shuffle_orders,
            drop_path=drop_path,
            cls_mode=False,
        )

        _ptv3_out_ch = dec_channels[-1]
        if _ptv3_out_ch != output_nc:
            log.info("  PTv3 输出 %d 维 → 投影到 %d 维", _ptv3_out_ch, output_nc)
            self._proj = nn.Linear(_ptv3_out_ch, output_nc)
        else:
            self._proj = nn.Identity()

    @property
    def output_nc(self) -> int:
        return self._output_nc

    def _build_offset(self, batch: torch.Tensor) -> torch.Tensor:
        bincount = torch.bincount(batch, minlength=int(batch.max().item()) + 1)
        return bincount.cumsum(0)

    def forward(self, data: Data) -> Data:
        device = data.x.device

        data_dict = {
            'feat': data.x,
            'coord': data.pos.float(),
            'grid_coord': data.coords.int(),
            'batch': data.batch,
            'offset': self._build_offset(data.batch),
            'grid_size': torch.tensor([self._grid_size], device=device),
        }

        out_point = self._ptv3(data_dict)

        pt_feat = out_point['feat'] if isinstance(out_point, dict) else out_point.feat
        pt_feat = pt_feat.float()

        pt_feat = self._proj(pt_feat)

        out_data = Data(
            x=pt_feat,
            pos=data.pos if data.pos is not None else data.coords.float(),
            batch=data.batch,
        )
        return out_data
