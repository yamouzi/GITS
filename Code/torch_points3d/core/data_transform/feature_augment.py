import random
import torch


class NormalizeRGB(object):

    def __init__(self, normalize=True):
        self._normalize = normalize

    def __call__(self, data):
        assert hasattr(data, "rgb")
        if not (data.rgb.max() <= 1 and data.rgb.min() >= 0):
            data.rgb = data.rgb.float() / 255.0
        return data

    def __repr__(self):
        return "{}({})".format(self.__class__.__name__, self._normalize)


class ChromaticTranslation(object):

    def __init__(self, trans_range_ratio=1e-1):
        self.trans_range_ratio = trans_range_ratio

    def __call__(self, data):
        assert hasattr(data, "rgb")
        assert data.rgb.max() <= 1 and data.rgb.min() >= 0

        if random.random() < 0.95:
            tr = (torch.rand(1, 3) - 0.5) * 2 * self.trans_range_ratio
            data.rgb = torch.clamp(tr + data.rgb, 0, 1)
        return data

    def __repr__(self):
        return "{}(trans_range_ratio={})".format(self.__class__.__name__, self.trans_range_ratio)


class ChromaticAutoContrast(object):

    def __init__(self, randomize_blend_factor=True, blend_factor=0.5):
        self.randomize_blend_factor = randomize_blend_factor
        self.blend_factor = blend_factor

    def __call__(self, data):
        assert hasattr(data, "rgb")
        assert data.rgb.max() <= 1 and data.rgb.min() >= 0

        if random.random() < 0.2:
            feats = data.rgb
            lo = feats.min(0, keepdims=True)[0]
            hi = feats.max(0, keepdims=True)[0]
            assert hi.max() > 0, "invalid color value. Color is supposed to be [0-255]"

            scale = 1.0 / (hi - lo)

            contrast_feats = (feats - lo) * scale

            blend_factor = random.random() if self.randomize_blend_factor else self.blend_factor
            data.rgb = (1 - blend_factor) * feats + blend_factor * contrast_feats
        return data

    def __repr__(self):
        return "{}(randomize_blend_factor={}, blend_factor={})".format(
            self.__class__.__name__, self.randomize_blend_factor, self.blend_factor
        )


class ChromaticJitter:

    def __init__(self, std=0.01):
        self.std = std

    def __call__(self, data):
        assert hasattr(data, "rgb")
        assert data.rgb.max() <= 1 and data.rgb.min() >= 0

        if random.random() < 0.95:
            noise = torch.randn(data.rgb.shape[0], 3)
            noise *= self.std
            data.rgb = torch.clamp(noise + data.rgb, 0, 1)
        return data

    def __repr__(self):
        return "{}(std={})".format(self.__class__.__name__, self.std)


class DropFeature:

    def __init__(self, drop_proba=0.2, feature_name="rgb"):
        self._drop_proba = drop_proba
        self._feature_name = feature_name

    def __call__(self, data):
        assert hasattr(data, self._feature_name)
        if random.random() < self._drop_proba:
            data[self._feature_name] = data[self._feature_name] * 0
        return data

    def __repr__(self):
        return "DropFeature: proba = {}, feature = {}".format(self._drop_proba, self._feature_name)


class Jitter:

    def __init__(self, mu=0, sigma=0.01, p=0.95):
        self.mu = mu
        self.sigma = sigma
        self.p = p

    def __call__(self, data):
        if random.random() < self.p:
            data.x += torch.randn_like(data.x) * self.sigma + self.mu
        return data

    def __repr__(self):
        return "Jitter(mu={}, sigma={})".format(self.mu, self.sigma)
