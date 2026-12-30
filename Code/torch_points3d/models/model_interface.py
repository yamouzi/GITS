from abc import abstractmethod, abstractproperty, ABC


class CheckpointInterface(ABC):

    @abstractproperty
    def schedulers(self):
        pass

    @schedulers.setter
    def schedulers(self, schedulers):
        pass

    @abstractproperty
    def optimizer(self):
        pass

    @optimizer.setter
    def optimizer(self, optimizer):
        pass

    @abstractmethod
    def state_dict(self):
        pass

    @abstractmethod
    def load_state_dict(self, state, strict=False):
        pass


class DatasetInterface(ABC):

    @abstractproperty
    def conv_type(self):
        pass

    def get_spatial_ops(self):
        pass


class TrackerInterface(ABC):

    @property
    @abstractmethod
    def conv_type(self):
        pass

    @abstractmethod
    def get_labels(self):
        pass

    @abstractmethod
    def get_batch(self):
        pass

    @abstractmethod
    def get_output(self):
        pass

    @abstractmethod
    def get_input(self):
        pass

    @abstractmethod
    def get_current_losses(self):
        pass

    @abstractproperty
    def device(self):
        pass
