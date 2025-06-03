from _data import generate_data

def get_dataset(curriculum_level, config):
    noise = config['dataset']['noise_levels'][curriculum_level]
    return generate_data(noise)
