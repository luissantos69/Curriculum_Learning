from .data import get_data as load_data
import numpy as np


class Curriculum:
    def __init__(self, config, 
                 difficulty_measurer=None, 
                 training_scheduler=None):
        self.config = config
        self.expertize = 0
        self.DM = difficulty_measurer
        self.TS = training_scheduler
        self.scheduler_rule = config.curriculum.curriculum_rule
        self.n_levels = len(config.dataset.noise_levels)
        self.data_levels = config.dataset.noise_levels

    def update_rule(self, epoch:int) -> None:
        """ 
        Method to compute the expertize level based on the 
        curriculum schedule defined in the config file and the 
        current epoch.

        Available schedules:
        - linear
        - exponential
        - discrete
        """
        if self.scheduler_rule == 'linear':
            self.TS.linear_schedule(epoch)
        elif self.scheduler_rule == 'exponential':
            self.TS.exponential_schedule(epoch)
        elif self.scheduler_rule == 'discrete':    
            self.scheduler = self.config.curriculum.params.curriculum_schedule
            self.TS.discrete_schedule(epoch, self.scheduler) 
        else:
            raise NotImplementedError("Exponential schedule is not implemented yet.")

        self.expertize = self.TS.expertize

    def get_data_for_expertize(self):
        """ 
        This method returns the data for the current expertize level.
        """
        noise_level = self.data_levels[self.expertize]
        if self.DM.type == 'one_pass':
            return self.DM.get_difficulty_OS(noise_level)
        elif self.DM.type == 'baby_step':
            return self.DM.get_difficulty_BS(noise_level)
        else:
            raise NotImplementedError(f"Difficulty measurement type {self.DM.type} is not implemented.")
    

class TrainingSchedule:
    def __init__(self, config, 
                 difficulty_measurer=None):
        self.config = config
        self.expertize = 0
        self.DM = difficulty_measurer
        self.noise_levels = config.dataset.noise_levels


    def update_expertize(self):
        """ 
        This method controls the model's expertize, which will be 
        used to get the data using the DifficultyMeasurer class for 
        the next training step.
        """
        if self.expertize < len(self.noise_levels) - 1:
            self.expertize += 1
    
    def reset_expertize(self):
        self.expertize = 0
    
    def linear_schedule(self, epoch:int) -> None:
        """
        Linear schedule for curriculum learning.
        """
        len_noises = len(self.config.dataset.noise_levels)
        epochs = self.config.training.num_epochs
        factor = len_noises * epoch // epochs
        self.expertize = min(factor, len_noises - 1)
            
    def discrete_schedule(self, epoch:int, step_size:int) -> None:
        """
        Discrete schedule for curriculum learning.
        """
        len_noises = len(self.config.dataset.noise_levels)
        factor = epoch // step_size
        self.expertize = min(factor, len_noises - 1)
            
    def exponential_schedule(self, epoch:int) -> None:
        """
        Exponential schedule for curriculum learning.
        """
        t_end = self.config.curriculum.params.t_end
        initial_rate = self.config.curriculum.params.initial_rate
        a  = (np.log2(1) - np.log2(initial_rate)) * epoch / t_end
        b  = np.log2(initial_rate)

        n_levels = len(self.config.dataset.noise_levels)
        trial = np.exp2(a + b)
        adjusted_trial = int(np.floor(trial * n_levels)) - 1
        
        # Fix it to max and min values stay between 0 and n_levels-1!
        self.expertize = min(n_levels-1, adjusted_trial) # This is a placeholder, needs proper implementation
        self.expertize = max(0, self.expertize) # Ensure expertize is not negative


class DifficultyMeasurer():
    # TODO -> Ver isso deste scaler fixo!
    # SCALER = 'outro'
    def __init__(self, config):
        self.config = config
        self.core_data = None
        self.data = self.get_data() 
        self.stats = self._get_stats()
        self.sorted_data = self.sort_data()
        self.noise_levels = self.config.dataset.noise_levels
        self.type = config.curriculum.dm_type
        self.SCALER = self.config.training.scaler


    def get_data(self) -> dict:
        """
        This is a method for loading data based on the config file. 
        The heat problem requires core data to be loaded first, 
        which will ensure a fast data loading process.

        Ps. This method is read just for DeepONet experiments.

        Returns:
            dict: A dictionary containing data for each noise level.           
        """
        self.data = {}
        for noise in self.config.dataset.noise_levels:
            if self.config.dataset.type == 'heat':
                from .utils import core_data_heat
                if self.core_data is None:
                    self.core_data = core_data_heat()
                data_ = load_data(
                    name=self.config.dataset.type, 
                    noise_level=noise, 
                    num_samples=self.config.dataset.num_samples, 
                    core_data=self.core_data
                )
            else:
                data_ = load_data(
                    name=self.config.dataset.type, 
                    noise_level=noise, 
                    num_samples=self.config.dataset.num_samples, 
            )
            (x, xt), y = data_
            self.data[noise] = {'x':x, 'xt':xt, 'y':y}
        return self.data
    
    def _norm_data(self, x):
        if self.SCALER == 'min_max_1_1':
            _min = self.stats['min']
            _max = self.stats['max']
            assert len(_min) == x.shape[1] and len(_max) == x.shape[1]
            return -1.0 + (2.0 * (x-_min)/(_max-_min))
        elif self.SCALER == 'minmax_0_1':
            _min = self.stats['min']
            _max = self.stats['max']
            assert len(_min) == x.shape[1] and len(_max) == x.shape[1]
            return (x-_min)/(_max-_min)
        elif self.SCALER == 'standardize':
            _mean = self.stats['mean']
            _std = self.stats['std']
            assert len(_mean) == x.shape[1] and len(_std) == x.shape[1]
            return x -_mean/_std
        else:
            # print('Data not normalized!!!')
            return x
        
    def _get_stats(self, reference:int=0):
        controlLevel = self.config.dataset.noise_levels[reference]
        _min = np.min(self.data[controlLevel]['x'], axis=0)
        _max = np.max(self.data[controlLevel]['x'], axis=0)
        _mean= np.mean(self.data[controlLevel]['x'], axis=0)
        _std = np.std(self.data[controlLevel]['x'], axis=0)
        stats = {'min':_min, 'max':_max, 'mean':_mean, 'std':_std}
        return stats 
    
    def sort_data(self):
        """
        Sort the data dictionary based on noise levels.
        """
        noise_levels = self.config.dataset.noise_levels
        self.sorted_data = sorted(self.data.items(), key=lambda item: item[0])
        return self.sorted_data
    
    def get_difficulty_OS(self, noise_level:int) -> dict:
        """
        One-step curriculum method to get the data for TS based 
        on the current noise level only.
        """
        if noise_level in self.data:
            return self.data[noise_level]
        else:
            raise ValueError(f"Noise level {noise_level} not found in data.")
    
    def get_difficulty_BS(self, noise_level:int) -> dict:
        """
        Baby-step method to get the data for TS based on the noise 
        level in a cumulative manner.
        """
        import numpy as np
        noises = self.config.dataset.noise_levels
        for ns in noises:
            if ns == noises[0]:
                data_ns = self.data[ns]
            elif ns <= noise_level:
                if self.config.dataset.type == 'synthetic_regression':
                    dict2 = self.data[ns]
                    data_ns = {k: np.vstack((data_ns[k], dict2[k])) for k in data_ns}
                # TODO -> Verify it for all other experiments: 
                else:
                    dict2 = self.data[ns]
                    data_ns = self._concat_DoN_dirs(data_ns, dict2)

            elif ns > noise_level:
                break   

        return data_ns

    def _concat_DoN_dirs(self, data_1: dict, data_2: dict) -> dict:
        """
        Method to concatenate data dictionaries from two different domains of
        a Domain of Necessity (DoN) problem.
        
        Args:
            data_1 (dict): First data dictionary.
            data_2 (dict): Second data dictionary.
        Returns:
            concatenated_data (dict): Concatenated data dictionary.
        """

        if 'xt' in data_1.keys():
            s1 = data_1['x']
            x1 = data_1['xt']
            u1 = data_1['y']
            s2 = data_2['x']
            u2 = data_2['y']
        else:
            s1, x1 = data_1['x']
            u1 = data_1['y']
            s2, x2 = data_2['x']
            u2 = data_2['y']

        concatenated_data = {'x': np.concatenate((s1, s2), axis=0), 
                            'xt': x1, 
                            'y': np.concatenate((u1, u2), axis=0)}

        return concatenated_data
        
    