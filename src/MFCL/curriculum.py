from .data import get_data as load_data
from .utils import concat_DoN_dirs
import numpy as np


class Curriculum:
    def __init__(self, config, 
                 difficulty_measurer=None, 
                 training_scheduler=None):
        self.config = config
        self.expertize = 0  # pra que isso? 
        self.DM = difficulty_measurer
        self.TS = training_scheduler
        self.scheduler_rule = config.curriculum.curriculum_rule
        self.n_levels = len(config.dataset.noise_levels)
        self.data_levels = config.dataset.noise_levels

    def update_rule(self, epoch):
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
    
    def linear_schedule(self, epoch):
        """
        Linear schedule for curriculum learning.
        """
        len_noises = len(self.config.dataset.noise_levels)
        epochs = self.config.training.num_epochs
        factor = len_noises * epoch // epochs
        self.expertize = min(factor, len_noises - 1)
            
    def discrete_schedule(self, epoch, step_size):
        """
        Discrete schedule for curriculum learning.
        """
        len_noises = len(self.config.dataset.noise_levels)
        factor = epoch // step_size
        self.expertize = min(factor, len_noises - 1)
            
    def exponential_schedule(self, epoch):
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
    def __init__(self, config):
        self.config = config
        self.core_data = None
        self.data = self.get_data() 
        self.sorted_data = self.sort_data()
        self.noise_levels = self.config.dataset.noise_levels
        self.type = config.curriculum.dm_type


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
    
    def sort_data(self):
        """
        Sort the data dictionary based on noise levels.
        """
        noise_levels = self.config.dataset.noise_levels
        self.sorted_data = sorted(self.data.items(), key=lambda item: item[0])
        return self.sorted_data
    
    def get_difficulty_OS(self, noise_level):
        """
        One-step curriculum method to get the data for TS based 
        on the current noise level only.
        """
        if noise_level in self.data:
            return self.data[noise_level]
        else:
            raise ValueError(f"Noise level {noise_level} not found in data.")
    
    def get_difficulty_BS(self, noise_level):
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
                    data_ns = concat_DoN_dirs(data_ns, dict2)

            elif ns > noise_level:
                break   

        return data_ns
    
    