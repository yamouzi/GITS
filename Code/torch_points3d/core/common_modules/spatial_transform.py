import torch
from torch.nn import Linear


class BaseLinearTransformSTNkD(torch.nn.Module):

    def __init__(self, nn, nn_feat_size, k=3, batch_size=1):
        super().__init__()

        self.nn = nn
        self.k = k
        self.batch_size = batch_size

        self.fc_layer = Linear(nn_feat_size, k * k)
        torch.nn.init.constant_(self.fc_layer.weight, 0)
        torch.nn.init.constant_(self.fc_layer.bias, 0)
        self.identity = torch.eye(k).view(1, k * k).repeat(batch_size, 1)

    def forward(self, feat_x, trans_x, batch):
        global_feature = self.nn(feat_x, batch)
        trans = self.fc_layer(global_feature)

        trans = trans + self.identity.to(feat_x.device)
        trans = trans.view(-1, self.k, self.k)
        self.trans = trans

        if trans_x.squeeze().dim() == 2:
            batch_x = trans_x.view(trans_x.shape[0], 1, trans_x.shape[1])
            x_transformed = torch.bmm(batch_x[:, :, :trans.shape[-1]], trans[batch])
            if batch_x.shape[-1] > trans.shape[-1]:
                x_transformed = torch.cat([x_transformed, batch_x[:, :, trans.shape[-1]:]], dim=-1)
            return x_transformed.view(len(trans_x), trans_x.shape[1])
        else:
            x_transformed = torch.bmm(trans_x[:, :, :trans.shape[-1]], trans)
            if trans_x.shape[-1] > trans.shape[-1]:
                x_transformed = torch.cat([x_transformed, trans_x[:, :, trans.shape[-1]:]], dim=-1)
            return x_transformed

    def get_orthogonal_regularization_loss(self):
        loss = torch.mean(
            torch.norm(
                torch.bmm(self.trans, self.trans.transpose(2, 1))
                - self.identity.to(self.trans.device).view(-1, self.k, self.k),
                dim=(1, 2),
            )
        )

        return loss
