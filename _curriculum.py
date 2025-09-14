from _data import get_data as load_data
from _utils import concat_DoN_dirs

# def get_dataset(curriculum_level, config):
#     noise = config['dataset']['noise_levels'][curriculum_level]
#     number_of_samples = config['dataset']['num_samples']
#     return generate_data(noise, number_of_samples)


class Curriculum:
    def __init__(self, config):
        self.config = config
        self.curriculum_level = 0  # pra que isso? 
        self.DM = DifficultyMeasurer(config)
        self.TS = TrainingSchedule(config)
        self.scheduler_rule = config['curriculum']['curriculum_rule']
        self.n_levels = len(config['dataset']['noise_levels'])
        
    def update_rule(self, epoch):

        if self.scheduler_rule == 'linear':
            self.TS.linear_schedule(epoch)
        elif self.scheduler_rule == 'exponential':
            self.TS.exponential_schedule(epoch)
        elif self.scheduler_rule == 'discrete':    
            self.scheduler = self.config['curriculum']['params']['curriculum_schedule']
            self.TS.discrete_schedule(epoch, self.scheduler) 
        else:
            raise NotImplementedError("Exponential schedule is not implemented yet.")


class TrainingSchedule:
    def __init__(self, config):
        self.config = config
        self.expertize = 0
        self.DM = DifficultyMeasurer(config)

    def update_expertize(self):
        """ 
        This method controls the model's expertize, which will be 
        used to get the data using the DifficultyMeasurer class for 
        the next training step.
        """
        
        if self.expertize < len(self.config['dataset']['noise_levels']) - 1:
            self.expertize += 1
    
    def reset_expertize(self):
        self.expertize = 0
    
    def get_data_for_expertize(self):
        noise_level = self.config['dataset']['noise_levels'][self.expertize]
        if self.DM.type == 'one_pass':
            return self.DM.get_difficulty_OS(noise_level)
        elif self.DM.type == 'baby_step':
            return self.DM.get_difficulty_BS(noise_level)
        else:
            raise NotImplementedError(f"Difficulty measurement type {self.DM.type} is not implemented.")
    
    def linear_schedule(self, epoch):
        """
        Linear schedule for curriculum learning.
        """
        len_noises = len(self.config['dataset']['noise_levels'])
        epochs = self.config['training']['num_epochs']
        factor = len_noises * epoch // epochs
        self.expertize = min(factor, len_noises - 1)
            
    def discrete_schedule(self, epoch, step_size):
        """
        Discrete schedule for curriculum learning.
        """
        len_noises = len(self.config['dataset']['noise_levels'])
        factor = epoch // step_size
        self.expertize = min(factor, len_noises - 1)
            
    def exponential_schedule(self, epoch):

        import numpy as np
        t_end = self.config['curriculum']['params']['t_end']
        initial_rate = self.config['curriculum']['params']['initial_rate']
        a  = (np.log2(1) - np.log2(initial_rate)) * epoch / t_end
        b  = np.log2(initial_rate)

        n_levels = len(self.config['dataset']['noise_levels'])
        trial = np.exp2(a + b)
        adjusted_trial = int(np.floor(trial * n_levels)) - 1

        self.expertize = min(n_levels-1, adjusted_trial) # This is a placeholder, needs proper implementation
        

class DifficultyMeasurer():
    def __init__(self, config):
        self.config = config
        self.core_data = None
        self.data = self.get_data() 
        self.sorted_data = self.sort_data()
        self.type = config['curriculum']['dm_type']


    def get_data(self):
        self.data = {}
        for noise in self.config['dataset']['noise_levels']:
            # if self.config['dataset']['type'] == 'synthetic_regression':
            #     x, y = generate_data(noise, self.config['dataset']['num_samples'])
            # elif self.config['dataset']['type'] == 'simple_ode':
            #     x, y = get_data_ODE(noise, self.config['dataset']['num_samples'])
            # else:
            #     raise ValueError(f"Problem {self.config['dataset']['type']} defined wrong.")
            if self.config['dataset']['type'] == 'heat':
                if self.core_data is None:
                    self.core_data = self.core_data_heat()
                data_ = load_data(name=self.config['dataset']['type'], 
                                noise_level=noise, 
                                num_samples=self.config['dataset']['num_samples'], 
                                core_data=self.core_data
                                )
            else:
                data_ = load_data(name=self.config['dataset']['type'], 
                                noise_level=noise, 
                                num_samples=self.config['dataset']['num_samples'], 
                                )
            (x, xt), y = data_
            
            self.data[noise] = {'x':x, 'xt':xt, 'y':y}

        return self.data
    
    def core_data_heat(self):
        import jax.numpy as jnp
        k_folder = r'C:\Users\Luis\Documents\GitHub\Curriculum_Learning\heat_data_share\2D_heat_eq_alpha_Dirichlet.npy'
        u_folder = r'C:\Users\Luis\Documents\GitHub\Curriculum_Learning\heat_data_share\2D_heat_eq_sol_Dirichlet.npy'

        k_data = jnp.load(k_folder, mmap_mode = 'r+', allow_pickle=True)
        u_data = jnp.load(u_folder, mmap_mode = 'r+', allow_pickle=True)
        return k_data, u_data

    def sort_data(self):
        noise_levels = self.config['dataset']['noise_levels']
        self.sorted_data = sorted(self.data.items(), key=lambda item: item[0])
        return self.sorted_data
    
    def get_difficulty_OS(self, noise_level):
        """
        One-step based function to get the data for TS based on the noise level.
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
        noises = self.config['dataset']['noise_levels']
        for ns in noises:
            if ns == noises[0]:
                data_ns = self.data[ns]
            elif ns <= noise_level:
                if self.config['dataset']['type'] == 'synthetic_regression':
                    dict2 = self.data[ns]
                    data_ns = {k: np.vstack((data_ns[k], dict2[k])) for k in data_ns}
                elif self.config['dataset']['type'] == 'simple_ode':
                    dict2 = self.data[ns]
                    data_ns = concat_DoN_dirs(data_ns, dict2)

            elif ns > noise_level:
                break   

        return data_ns
    
    