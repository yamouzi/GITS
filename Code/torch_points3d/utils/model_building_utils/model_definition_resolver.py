from omegaconf.dictconfig import DictConfig
from omegaconf.listconfig import ListConfig

def resolve_model(model_config, dataset, tested_task):
    constants = {
        "FEAT": max(dataset.feature_dimension, 0),
        "TASK": tested_task,
        "N_CLS": dataset.num_classes if hasattr(dataset, "num_classes") else None,
    }

    if "define_constants" in model_config.keys():
        constants.update(dict(model_config.define_constants))

    resolve(model_config, constants)


def resolve(obj, constants):
    if type(obj) == DictConfig:
        it = (k for k in obj)
    elif type(obj) == ListConfig:
        it = range(len(obj))
    else:
        return True

    for k in it:

        if resolve(obj[k], constants):
            if type(obj[k]) is str:
                try:
                    obj[k] = eval(obj[k], constants)
                except NameError:
                    pass
                except ValueError:
                    pass
                except Exception as e:
                    print(e)

    return False
