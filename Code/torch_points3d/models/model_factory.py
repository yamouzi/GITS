import importlib
import hydra

from .base_model import BaseModel
from torch_points3d.utils.model_building_utils.model_definition_resolver import resolve_model


def instantiate_model(config, dataset) -> BaseModel:

    task = config.data.task
    tested_model_name = config.model_name

    models = config.get('models')
    model_config = getattr(models, tested_model_name, None)
    if model_config is None:
        models_keys = models.keys() if models is not None else ""
        raise Exception("模型名称 {} 不在 {} 中".format(tested_model_name, list(models_keys)))

    resolve_model(model_config, dataset, task)

    model_class = getattr(model_config, "class")
    model_paths = model_class.split(".")
    module = ".".join(model_paths[:-1])
    class_name = model_paths[-1]

    if module.startswith(task + "."):
        model_module = ".".join(["torch_points3d.models", module])
    else:
        model_module = ".".join(["torch_points3d.models", task, module])
    modellib = importlib.import_module(model_module)

    model_cls = None
    for name, cls in modellib.__dict__.items():
        if name.lower() == class_name.lower():
            model_cls = cls

    if model_cls is None:
        raise NotImplementedError(
            "在 %s.py 中，应该有一个 BaseDataset 的子类，其类名与 %s（小写）匹配。"
            % (model_module, class_name)
        )

    model = model_cls(model_config, "dummy", dataset, modellib)
    return model
