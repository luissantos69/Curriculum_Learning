from _data import generate_data

def get_dataset(curriculum_level, config):
    noise = config['dataset']['noise_levels'][curriculum_level]
    number_of_samples = config['dataset']['num_samples']
    return generate_data(noise, number_of_samples)
