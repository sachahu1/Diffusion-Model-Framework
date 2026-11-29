import pytest
import torch
from torch.utils.data import TensorDataset

from diffusion_models.core.schemas import (
  LogConfiguration,
  TrainingConfiguration,
)
from diffusion_models.diffusion.conditioning import (
  CELEBA_ATTRIBUTES,
  AttributeConditioning,
)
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
from diffusion_models.diffusion.trainer import DiffusionTrainer


def _model(diffuser=None, num_attributes=40):
  return SmallAttentionUnet(
    diffuser=diffuser or GaussianDiffuser(LinearBetaScheduler(steps=10)),
    image_channels=3,
    base_channels=32,
    channel_multipliers=(1, 2),
    num_res_blocks=1,
    num_attributes=num_attributes,
  )


def _index(name):
  return CELEBA_ATTRIBUTES.index(name)


def test_parse_everyday_words_and_negation():
  condition = AttributeConditioning().parse("Glasses, blonde and man; no beard")
  expected = torch.zeros(40)
  expected[_index("Eyeglasses")] = 1
  expected[_index("Blond_Hair")] = 1
  expected[_index("Male")] = 1
  expected[_index("No_Beard")] = 1  # "no beard": No_Beard is set
  assert torch.equal(condition, expected)


def test_parse_antonyms_and_celeba_names():
  condition = AttributeConditioning().parse("woman, not Wearing_Hat, old")
  assert condition[_index("Male")] == -1
  assert condition[_index("Wearing_Hat")] == -1
  assert condition[_index("Young")] == -1


def test_parse_errors():
  conditioning = AttributeConditioning()
  with pytest.raises(ValueError, match="Did you mean.*glasses"):
    conditioning.parse("glases")
  with pytest.raises(ValueError, match="Contradictory"):
    conditioning.parse("glasses, no glasses")
  with pytest.raises(ValueError, match="not conditioned on"):
    AttributeConditioning(["Male"]).parse("glasses")


def test_subset_of_attributes():
  conditioning = AttributeConditioning(["Male", "Eyeglasses"])
  assert conditioning.parse("glasses").tolist() == [0, 1]
  labels = torch.zeros(1, 40, dtype=torch.long)
  labels[0, _index("Male")] = 1
  assert conditioning.encode(labels).tolist() == [[1.0, -1.0]]


def test_train_labels_hide_attributes():
  conditioning = AttributeConditioning(uncond_prob=0.5)
  labels = torch.randint(0, 2, (2000, 40))
  conditions = conditioning.train_labels(labels)
  hidden = conditions == 0
  # Every unhidden entry is the dataset's label.
  assert torch.equal(conditions[~hidden] > 0, labels[~hidden] > 0)
  assert (hidden.all(dim=1).float().mean() - 0.5).abs() < 0.1
  # Samples keep very different fractions of their attributes.
  assert hidden[~hidden.all(dim=1)].float().mean(dim=1).std() > 0.2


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


def test_training_step_uses_the_attributes(tmp_path):
  model = _model()
  conditioning = AttributeConditioning()
  labels = torch.randint(0, 2, (8, 40))
  trainer = DiffusionTrainer(
    model=model,
    dataset=TensorDataset(torch.randn(8, 3, 8, 8), labels),
    optimizer=torch.optim.AdamW(model.parameters(), lr=1e-3),
    training_configuration=TrainingConfiguration(
      training_name="test",
      batch_size=4,
      learning_rate=1e-3,
      number_of_epochs=1,
      num_workers=0,
    ),
    log_configuration=LogConfiguration(number_of_images=2, image_rate=1),
    device="cpu",
    output_directory=tmp_path,
    conditioning=conditioning,
  )
  trainer.train()
  # The conditioning path received gradients.
  assert model.label_mlp[-1].weight.abs().sum() > 0


def test_trainer_checks_the_model_matches_the_conditioning(tmp_path):
  with pytest.raises(ValueError, match="num_attributes"):
    DiffusionTrainer(
      model=_model(num_attributes=None),
      dataset=TensorDataset(torch.randn(8, 3, 8, 8), torch.zeros(8, 40)),
      optimizer=torch.optim.AdamW(_model().parameters()),
      training_configuration=TrainingConfiguration(
        training_name="test",
        batch_size=4,
        learning_rate=1e-3,
        number_of_epochs=1,
        num_workers=0,
      ),
      device="cpu",
      output_directory=tmp_path,
      conditioning=AttributeConditioning(),
    )


def _conditional_checkpoint(path):
  from omegaconf import OmegaConf

  from diffusion_models.diffusion.schemas import (
    BetaSchedulerConfiguration,
    Checkpoint,
  )

  scheduler = LinearBetaScheduler()
  model = SmallAttentionUnet(
    diffuser=DdimDiffuser(scheduler, number_of_steps=2, clip_value=1.0),
    image_channels=3,
    base_channels=32,
    channel_multipliers=(1, 2),
    num_res_blocks=1,
    num_groups=8,
    num_attributes=40,
  )
  configuration = {
    "image_size": 8,
    "image_channels": 3,
    "reverse_image_size": 8,
    "model": {
      "_target_": "diffusion_models.diffusion.models.SmallAttentionUnet.SmallAttentionUnet",
      "_convert_": "all",
      "diffuser": {
        "_target_": "diffusion_models.diffusion.diffusers.ddimm_diffuser.DdimDiffuser",
        "beta_scheduler": {
          "_target_": "diffusion_models.diffusion.diffusers.beta_schedulers.LinearBetaScheduler"
        },
        "number_of_steps": 2,
        "clip_value": 1.0,
      },
      "image_channels": 3,
      "base_channels": 32,
      "channel_multipliers": [1, 2],
      "num_res_blocks": 1,
      "num_groups": 8,
      "num_attributes": 40,
    },
    "conditioning": {
      "_target_": "diffusion_models.diffusion.conditioning.AttributeConditioning",
      "guidance_scale": 2.0,
    },
  }
  Checkpoint(
    epoch=1,
    model_state_dict=model.state_dict(),
    optimizer_state_dict={},
    beta_scheduler_config=BetaSchedulerConfiguration(
      steps=scheduler.steps,
      betas=scheduler.betas,
      alpha_bars=scheduler.alpha_bars,
    ),
    config_yaml=OmegaConf.to_yaml(OmegaConf.create(configuration)),
  ).to_file(path)
  return path


def test_images_are_generated_from_typed_attributes(tmp_path):
  from diffusion_models.diffusion.inference import generate_from_checkpoint

  checkpoint = _conditional_checkpoint(tmp_path / "model.pt")
  generate_from_checkpoint(
    checkpoint,
    output_directory=tmp_path / "out",
    number_of_images=2,
    device="cpu",
    seed=0,
    attributes="glasses, blond, man",
    guidance_scale=3.0,
  )
  assert (tmp_path / "out" / "generated.png").exists()
  options = (tmp_path / "out" / "options.yaml").read_text()
  assert "glasses, blond, man" in options and "guidance_scale: 3.0" in options

  # Without a guidance scale, the model's own is used.
  generate_from_checkpoint(
    checkpoint,
    output_directory=tmp_path / "default",
    number_of_images=1,
    device="cpu",
    attributes="woman",
  )
  assert "guidance_scale: 2.0" in (tmp_path / "default" / "options.yaml").read_text()

  with pytest.raises(ValueError, match="Unknown attribute"):
    generate_from_checkpoint(
      checkpoint,
      output_directory=tmp_path / "bad",
      device="cpu",
      attributes="wings",
    )
  with pytest.raises(ValueError, match="only applies together"):
    generate_from_checkpoint(
      checkpoint,
      output_directory=tmp_path / "bad",
      device="cpu",
      guidance_scale=3.0,
    )


def test_the_infer_command_accepts_attributes():
  from diffusion_models.cli import _simple_infer_options

  assert _simple_infer_options(
    ("checkpoint=a.pt", "attributes=glasses, no beard", "guidance_scale=3")
  ) == {
    "checkpoint": "a.pt",
    "attributes": "glasses, no beard",
    "guidance_scale": 3.0,
  }
