import os
os.environ["OMP_NUM_THREADS"] = "8"
import hydra
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf
from torch_points3d.trainer import Trainer
import logging


@hydra.main(config_path="conf", config_name="config")
def main(cfg):

    numba_logger = logging.getLogger('numba')
    numba_logger.setLevel(logging.WARNING)

    debug_mode = cfg.get("debug", False)
    if debug_mode:
        logging.getLogger('torch_points3d').setLevel(logging.DEBUG)
        logging.info("调试模式已启用，将输出详细日志")
    else:
        logging.getLogger('torch_points3d').setLevel(logging.INFO)

    OmegaConf.set_struct(cfg, False)

    if cfg.pretty_print:
        print(OmegaConf.to_yaml(cfg))

    trainer = Trainer(cfg)
    trainer.train()

    GlobalHydra.get_state().clear()
    return 0


if __name__ == "__main__":
    main()
