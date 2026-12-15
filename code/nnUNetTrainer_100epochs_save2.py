"""nnU-Net trainer used for the CTP model.
Name kept as "100epochs_save2" so running folds can resume from their checkpoints.
Training: 30 epochs x 250 iterations, poly learning-rate schedule, 5-fold CV, checkpoint every 2 epochs.
Validation: run WITHOUT mirroring test-time augmentation. With 8 mirrored passes, the full-resolution
5-channel CTP volumes took 8-11 min per case on the shared GPU (4-5 h per fold); without it, about 1-2 min.
Training-time mirroring augmentation is unchanged.
train_ctp_all_folds.bat copies this file into nnU-Net's trainer folder automatically.
For the paper: nnU-Net 3d_fullres, 30 epochs, 5-fold CV, validation predictions without test-time mirroring."""
import torch
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainer_100epochs_save2(nnUNetTrainer):
    def __init__(self, plans: dict, configuration: str, fold: int, dataset_json: dict, unpack_dataset: bool = True,
                 device: torch.device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, unpack_dataset, device)
        self.num_epochs = 30
        self.save_every = 2

    def perform_actual_validation(self, save_probabilities: bool = False):
        # no test-time mirroring: None here switches it off inside nnUNetPredictor
        self.inference_allowed_mirroring_axes = None
        self.print_to_log_file("Validation without test-time mirroring (faster on the shared GPU).")
        super().perform_actual_validation(save_probabilities)
