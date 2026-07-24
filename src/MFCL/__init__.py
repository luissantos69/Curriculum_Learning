from .config import get_config
from .data import get_data
from .curriculum import Curriculum, TrainingSchedule, DifficultyMeasurer
from .model import MLP, DeepONet_MLP
from .trainer import train

# TODO - Verificar se é realmente necessário importar!
# TODO - Ajustar loss_fn para ser condizente com o formato SPL 
# from .train_step_DoN import create_train_state, loss_fn, train_step

# TODO - Verificar qual(is) destas serão fornecidas ao usuário;
# from .utils import reg_plot, plot_loss, plot_preds_residuals, concat_DoN_dirs, core_data_heat

__all__ = [
    "get_config",
    "get_data",
    "Curriculum", "TrainingSchedule", "DifficultyMeasurer",
    "MLP", "DeepONet_MLP",
    "train",
]

# TODO: Entender o que de fato precisa ser importado aqui! Não acho que seja tudo!

# TODO: Run é uma função geral que roda experimentos, não sei se precisa vir aqui!

# TODO: Este módulo precisa ser corretamente implementado; 
## Tem duas loss_fn (rename to mseloss_fn) que tem args 
## diferentes (Ajustar predefinida igual a do SPL)
## from .train_step_SPL import loss_fn, SPL_train_step_DON, get_loss_vector, update_expertise, get_vstar

# TODO: O mesmo que comentado para o modulo acima no SPL. (ajustar loss_fn para ser condizente com o formato SPL)
## from .train_step import create_train_state, loss_fn, train_step, create_optimizer