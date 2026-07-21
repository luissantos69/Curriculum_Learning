import yaml

def get_config(path, verify=True):
    # Abrir o arquivo YAML
    with open(path, 'r') as arquivo:
        # Carregar os dados YAML como um objeto Python
        dados = yaml.load(arquivo, Loader=yaml.FullLoader)
    
    if verify:
        verify_config(dados)

    return dados

def verify_config(config):
    """
    Verifies if the config is valid.
    """
    assert 'dataset' in config, "Config must contain 'dataset' key."
    assert 'training' in config, "Config must contain 'training' key."
    
    assert 'noise_levels' in config['dataset'], "Dataset must contain 'noise_levels'."
    assert isinstance(config['dataset']['noise_levels'], list), "Noise levels must be a list."
    
    assert 'num_epochs' in config['training'], "Training must contain 'num_epochs'."
    assert isinstance(config['training']['num_epochs'], int), "Number of epochs must be an integer."
    
    assert 'dm_type' in config['curriculum'], "Curriculum must contain 'dm_type'."
    
    assert 'curriculum' in config, "Config must contain 'curriculum' key."

    cl_config = config['curriculum']
    dm_types = ['baby_step', 'one_pass']

    # TODO -> make verification for teacher scheduler 
    # ts_types = ['predefined', 'SPL']
    # if predefined -> dm_types = ['baby_step', 'one_pass']
    # if SPL -> dm_types = ['linear'] (implemented), to implement ('others')

    assert cl_config['dm_type'] in dm_types, f"Curriculum type must be one of {dm_types}."

    scheduler_rules = ['linear', 'discrete', 'exponential']
    assert cl_config['curriculum_rule'] in scheduler_rules, f"Curriculum type must be one of {scheduler_rules}."
    
    if cl_config['curriculum_rule'] == 'discrete':
        # assert 'step_size' in cl_config, "Discrete curriculum must contain 'step_size'."
        assert 'curriculum_schedule' in cl_config['params'], "Curriculum must contain 'curriculum_schedule'."
    if cl_config['curriculum_rule'] == 'exponential':
        assert 't_end' in cl_config['params'], "Exponential curriculum must contain 't_end'."
        assert 'initial_rate' in cl_config['params'], "Exponential curriculum must contain 'initial_rate'."