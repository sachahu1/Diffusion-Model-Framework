import pytest
import torch

from diffusion_models.diffusion.diffusers.beta_schedulers import (
  LinearBetaScheduler,
)
from diffusion_models.diffusion.diffusers.ddimm_diffuser import DdimDiffuser
from diffusion_models.diffusion.diffusers.gaussian_diffuser import (
  GaussianDiffuser,
)
from diffusion_models.diffusion.models.SmallAttentionUnet import (
  SmallAttentionUnet,
)


def _model(diffuser=None, num_attributes=40):
  return SmallAttentionUnet(
    diffuser=diffuser or GaussianDiffuser(LinearBetaScheduler(steps=10)),
    image_channels=3,
    base_channels=32,
    channel_multipliers=(1, 2),
    num_res_blocks=1,
    num_attributes=num_attributes,
  )


def test_unspecified_attributes_are_unconditional():
  model = _model().eval()
  x, t = torch.randn(2, 3, 8, 8), torch.tensor([1, 5])
  # Zero-initialised: a new conditional model starts as the unconditional one.
  condition = torch.ones(2, 40)
  assert torch.equal(model(x, t, condition), model(x, t))
  # Train it a little; then the condition matters, but all zeros does not.
  for parameter in model.label_mlp.parameters():
    torch.nn.init.normal_(parameter, std=0.1)
  assert not torch.allclose(model(x, t, condition), model(x, t))
  # No condition is the null condition (the one guidance contrasts against).
  assert torch.equal(model(x, t, torch.zeros(2, 40)), model(x, t))


def test_unconditional_model_rejects_labels():
  model = _model(num_attributes=None)
  with pytest.raises(ValueError, match="unconditional"):
    model(torch.randn(1, 3, 8, 8), torch.tensor([1]), torch.zeros(1, 40))


@pytest.mark.parametrize(
  "diffuser",
  [
    lambda: GaussianDiffuser(LinearBetaScheduler(steps=10)),
    lambda: DdimDiffuser(LinearBetaScheduler(steps=1000), number_of_steps=3),
  ],
)
def test_guidance_extrapolates_from_the_unconditional_output(diffuser):
  model = _model(diffuser()).eval()
  for parameter in model.label_mlp.parameters():
    torch.nn.init.normal_(parameter, std=0.1)
  x, t = torch.randn(2, 3, 8, 8), torch.tensor([4, 4])
  labels = torch.ones(2, 40)
  with torch.no_grad():
    conditional = model(x, t, labels)
    unconditional = model(x, t, torch.zeros_like(labels))
    guided = model.diffuser.predict(model, x, t, labels, guidance_scale=3.0)
    plain = model.diffuser.predict(model, x, t, labels, guidance_scale=1.0)
  assert torch.allclose(plain, conditional)
  assert torch.allclose(
    guided, unconditional + 3.0 * (conditional - unconditional), atol=1e-5
  )
  with torch.no_grad():
    samples = model.denoise(
      torch.randn(2, 3, 8, 8), labels=labels, guidance_scale=2.0
    )
  assert samples[-1].shape == (2, 3, 8, 8)
