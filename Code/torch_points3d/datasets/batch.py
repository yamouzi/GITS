import torch
from torch_geometric.data import Data


class SimpleBatch(Data):

    def __init__(self, batch=None, **kwargs):
        super(SimpleBatch, self).__init__(**kwargs)

        self.batch = batch

        self.__data_class__ = Data

    @staticmethod
    def from_data_list(data_list):
        keys = [set(data.keys) for data in data_list]
        keys = list(set.union(*keys))


        batch = SimpleBatch()
        batch.__data_class__ = data_list[0].__class__

        for key in keys:
            batch[key] = []

        for _, data in enumerate(data_list):
            for key in data.keys:
                item = data[key]
                batch[key].append(item)

        for key in batch.keys:
            item = batch[key][0]
            if (
                torch.is_tensor(item)
                or isinstance(item, int)
                or isinstance(item, float)
            ):
                batch[key] = torch.stack(batch[key])
            else:
                raise ValueError("Unsupported attribute type")

        return batch.contiguous()

    @property
    def num_graphs(self):
        return self.batch[-1].item() + 1
