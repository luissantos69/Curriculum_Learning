from _data import generate_data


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
        self.scheduler = config['curriculum']['curriculum_schedule'] 
        self.scheduler_rule = config['curriculum']['curriculum_rule']
        self.n_levels = len(config['dataset']['noise_levels'])
    
    def update_rule(self, epoch):

        if self.scheduler_rule == 'linear':
            self.TS.linear_schedule(epoch)
        elif self.scheduler_rule == 'exponential':
            raise NotImplementedError("Exponential schedule is not implemented yet.")
            # self.TS.exponential_schedule(epoch)
        elif self.scheduler_rule == 'discrete':    
            self.TS.discrete_schedule(epoch, self.scheduler) 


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
        if self.DM.type == 'one_step':
            return self.DM.get_difficulty_OS(noise_level)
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
            
    # TODO -> implement exponential schedule
    def exponential_schedule(self, epoch):
        pass


    
class DifficultyMeasurer():
    def __init__(self, config):
        self.config = config
        self.data = self.get_data() 
        self.sorted_data = self.sort_data()
        self.type = config['curriculum']['dm_type']

    def get_data(self):
        self.data = {}
        for noise in self.config['dataset']['noise_levels']:
            x, y = generate_data(noise, self.config['dataset']['num_samples'])
            self.data[noise] = {'x':x, 'y':y}
        return self.data
    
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