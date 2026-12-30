import torch
from torch_geometric.data import Data
data = Data(pos=torch.zeros(10,3), y=torch.zeros(10).long())
data.instance_labels = torch.ones(10).long()
print('Before:', hasattr(data, 'instance_labels'), data.instance_labels is not None)
from torch_points3d.core.data_transform import GridSampling3D
data2 = GridSampling3D(size=0.2)(data)
print('After GridSampling3D:', hasattr(data2, 'instance_labels'), getattr(data2, 'instance_labels', None) is not None)
