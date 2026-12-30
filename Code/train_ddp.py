import os
os.environ["OMP_NUM_THREADS"] = "8"

import sys
import torch
import torch.distributed as dist
import hydra
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf
import logging
import traceback

from torch_points3d.trainer_ddp import DDPTrainer


def setup_distributed():
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    torch.cuda.set_device(local_rank)

    dist.init_process_group(backend="nccl")
    return local_rank, rank, world_size


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def abort_all_processes(msg=""):
    logging.error(f"[分布式错误] {msg}")
    logging.error(traceback.format_exc())

    if dist.is_initialized():
        try:
            dist.destroy_process_group()
        except:
            pass

    sys.exit(1)


@hydra.main(config_path="conf", config_name="config")
def main(cfg):
    numba_logger = logging.getLogger('numba')
    numba_logger.setLevel(logging.WARNING)

    logging.getLogger('torch').setLevel(logging.WARNING)

    debug_mode = cfg.get("debug", False)
    if debug_mode:
        logging.getLogger('torch_points3d').setLevel(logging.DEBUG)
        logging.info("调试模式已启用，将输出详细日志")
    else:
        logging.getLogger('torch_points3d').setLevel(logging.INFO)

    OmegaConf.set_struct(cfg, False)

    if cfg.pretty_print:
        print(OmegaConf.to_yaml(cfg))

    local_rank = None
    rank = None
    world_size = None

    try:
        local_rank, rank, world_size = setup_distributed()
        logging.info(f"分布式训练启动: rank={rank}, local_rank={local_rank}, world_size={world_size}")

        trainer = DDPTrainer(cfg, local_rank, rank, world_size)
        trainer.train()

        logging.info(f"Rank {rank} 训练完成")

    except KeyboardInterrupt:
        logging.warning(f"Rank {rank} 收到中断信号，正在退出...")
        cleanup_distributed()
        sys.exit(130)

    except Exception as e:
        logging.error(f"Rank {rank} 发生错误: {e}")
        logging.error(traceback.format_exc())

        if dist.is_initialized():
            try:
                dist.abort()
            except:
                pass

        cleanup_distributed()
        sys.exit(1)

    finally:
        cleanup_distributed()

    GlobalHydra.get_state().clear()
    return 0


if __name__ == "__main__":
    main()
