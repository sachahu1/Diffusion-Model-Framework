import pytest
import torch
from torch.nn import functional as F
from torch.utils.data import TensorDataset

from diffusion_models.core.schemas import LogConfiguration, TrainingConfiguration
from diffusion_models.diffusion.diffusers.beta_schedulers import (
  LinearBetaScheduler,
)
from diffusion_models.diffusion.diffusers.ddimm_diffuser import DdimDiffuser
from diffusion_models.diffusion.models.SmallAttentionUnet import (
  SmallAttentionUnet,
)
from diffusion_models.diffusion.schemas import PredictionType
from diffusion_models.diffusion.trainer import DiffusionTrainer


@pytest.mark.parametrize("prediction_type", ["Epsilon", "V"])
def test_weights_follow_min_snr(prediction_type):
  kind = PredictionType[prediction_type]
  diffuser = DdimDiffuser(
    LinearBetaScheduler(), prediction_type=kind, min_snr_gamma=5.0
  )
  timesteps = torch.tensor([0, 50, 500, 998])
  alpha_bar = diffuser.beta_scheduler.alpha_bars[timesteps]
  snr = alpha_bar / (1 - alpha_bar)
  denominator = snr if kind == PredictionType.Epsilon else snr + 1
  expected = snr.clamp(max=5.0) / denominator
  torch.testing.assert_close(diffuser.loss_weights(timesteps), expected)


def test_weight_at_zero_terminal_snr_is_finite():
  diffuser = DdimDiffuser(LinearBetaScheduler(), min_snr_gamma=5.0)
  assert diffuser.loss_weights(torch.tensor([999])).item() == 1.0


def test_no_weighting_by_default_and_gamma_is_validated():
  assert DdimDiffuser(LinearBetaScheduler()).loss_weights(torch.tensor([0])) is None
  with pytest.raises(ValueError, match="min_snr_gamma"):
    DdimDiffuser(LinearBetaScheduler(), min_snr_gamma=0.0)


def _trainer(tmp_path, gamma, loss_function=F.mse_loss):
  model = SmallAttentionUnet(
    diffuser=DdimDiffuser(LinearBetaScheduler(), min_snr_gamma=gamma),
    image_channels=3,
    base_channels=32,
    channel_multipliers=(1, 2),
    num_res_blocks=1,
  )
  return DiffusionTrainer(
    model=model,
    dataset=TensorDataset(torch.rand(4, 3, 8, 8), torch.zeros(4)),
    optimizer=torch.optim.AdamW(model.parameters()),
    training_configuration=TrainingConfiguration(
      training_name="t",
      batch_size=4,
      learning_rate=1e-3,
      number_of_epochs=1,
      num_workers=0,
    ),
    loss_function=loss_function,
    log_configuration=LogConfiguration(number_of_images=0),
    device="cpu",
    output_directory=tmp_path,
  )


def test_training_step_weights_the_error_and_reports_the_plain_one(tmp_path):
  batch = (torch.rand(4, 3, 8, 8), torch.zeros(4))
  outputs = []
  for gamma in (None, 5.0, 1e12):
    trainer = _trainer(tmp_path / str(gamma), gamma)
    torch.manual_seed(0)
    for parameter in trainer.model.parameters():
      torch.nn.init.constant_(parameter, 0.01)
    torch.manual_seed(1)
    outputs.append(trainer.training_step(batch))
  plain, weighted, unclamped = outputs
  torch.testing.assert_close(weighted.metrics["MSE"], plain.loss)
  assert weighted.loss < plain.loss
  torch.testing.assert_close(unclamped.loss, plain.loss)
  assert "MSE" not in plain.metrics


def test_weighting_refuses_another_loss(tmp_path):
  with pytest.raises(ValueError, match="mse_loss"):
    _trainer(tmp_path, 5.0, F.l1_loss)
