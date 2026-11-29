"""Attribute conditions: ``+1`` present, ``-1`` absent, ``0`` unspecified."""

import difflib
import re
from typing import Dict, List, Sequence, Tuple

import torch

CELEBA_ATTRIBUTES: Tuple[str, ...] = (
  "5_o_Clock_Shadow",
  "Arched_Eyebrows",
  "Attractive",
  "Bags_Under_Eyes",
  "Bald",
  "Bangs",
  "Big_Lips",
  "Big_Nose",
  "Black_Hair",
  "Blond_Hair",
  "Blurry",
  "Brown_Hair",
  "Bushy_Eyebrows",
  "Chubby",
  "Double_Chin",
  "Eyeglasses",
  "Goatee",
  "Gray_Hair",
  "Heavy_Makeup",
  "High_Cheekbones",
  "Male",
  "Mouth_Slightly_Open",
  "Mustache",
  "Narrow_Eyes",
  "No_Beard",
  "Oval_Face",
  "Pale_Skin",
  "Pointy_Nose",
  "Receding_Hairline",
  "Rosy_Cheeks",
  "Sideburns",
  "Smiling",
  "Straight_Hair",
  "Wavy_Hair",
  "Wearing_Earrings",
  "Wearing_Hat",
  "Wearing_Lipstick",
  "Wearing_Necklace",
  "Wearing_Necktie",
  "Young",
)
"""The 40 attributes of CelebA, in the order of its label vectors."""

# Everyday words for an attribute: (attribute, sign). "woman" is "not Male".
_ALIASES: Dict[str, Tuple[str, int]] = {
  "glasses": ("Eyeglasses", 1),
  "spectacles": ("Eyeglasses", 1),
  "blond": ("Blond_Hair", 1),
  "blonde": ("Blond_Hair", 1),
  "blond hair": ("Blond_Hair", 1),
  "man": ("Male", 1),
  "men": ("Male", 1),
  "boy": ("Male", 1),
  "male": ("Male", 1),
  "woman": ("Male", -1),
  "women": ("Male", -1),
  "girl": ("Male", -1),
  "female": ("Male", -1),
  "lady": ("Male", -1),
  "beard": ("No_Beard", -1),
  "bearded": ("No_Beard", -1),
  "clean shaven": ("No_Beard", 1),
  "shaved": ("No_Beard", 1),
  "stubble": ("5_o_Clock_Shadow", 1),
  "shadow": ("5_o_Clock_Shadow", 1),
  "brunette": ("Brown_Hair", 1),
  "brown hair": ("Brown_Hair", 1),
  "black hair": ("Black_Hair", 1),
  "dark hair": ("Black_Hair", 1),
  "gray hair": ("Gray_Hair", 1),
  "grey hair": ("Gray_Hair", 1),
  "gray": ("Gray_Hair", 1),
  "grey": ("Gray_Hair", 1),
  "bald": ("Bald", 1),
  "smile": ("Smiling", 1),
  "smiling": ("Smiling", 1),
  "hat": ("Wearing_Hat", 1),
  "young": ("Young", 1),
  "old": ("Young", -1),
  "elderly": ("Young", -1),
  "makeup": ("Heavy_Makeup", 1),
  "lipstick": ("Wearing_Lipstick", 1),
  "earrings": ("Wearing_Earrings", 1),
  "necklace": ("Wearing_Necklace", 1),
  "tie": ("Wearing_Necktie", 1),
  "necktie": ("Wearing_Necktie", 1),
  "mustache": ("Mustache", 1),
  "moustache": ("Mustache", 1),
  "bangs": ("Bangs", 1),
  "fringe": ("Bangs", 1),
  "wavy": ("Wavy_Hair", 1),
  "wavy hair": ("Wavy_Hair", 1),
  "straight": ("Straight_Hair", 1),
  "straight hair": ("Straight_Hair", 1),
  "pale": ("Pale_Skin", 1),
  "chubby": ("Chubby", 1),
  "attractive": ("Attractive", 1),
  "open mouth": ("Mouth_Slightly_Open", 1),
  "sideburns": ("Sideburns", 1),
  "goatee": ("Goatee", 1),
  "blurry": ("Blurry", 1),
}

_NEGATIONS = ("no ", "not ", "without ", "non-", "non ")


def _normalise(text: str) -> str:
  return re.sub(r"[\s_\-]+", " ", text.strip().lower())


class AttributeConditioning:
  def __init__(
    self,
    attributes: Sequence[str] = CELEBA_ATTRIBUTES,
    uncond_prob: float = 0.1,
    guidance_scale: float = 2.0,
  ):
    """Turns dataset labels into model conditions and typed text into conditions.

    Args:
      attributes: A subset of :data:`CELEBA_ATTRIBUTES`.
      uncond_prob: The probability of hiding every attribute of a sample.
      guidance_scale: The guidance of the samples logged in training.
    """
    unknown = [name for name in attributes if name not in CELEBA_ATTRIBUTES]
    if unknown:
      raise ValueError(f"Unknown attributes {unknown}.")
    if not 0.0 <= uncond_prob <= 1.0:
      raise ValueError(f"uncond_prob must be in [0, 1], not {uncond_prob}.")
    self.attributes: List[str] = list(attributes)
    """The conditioned attributes, in the order of the condition vector."""
    self.uncond_prob = uncond_prob
    """The probability of hiding every attribute of a training sample."""
    self.guidance_scale = guidance_scale
    """The classifier-free guidance scale of the samples logged in training."""
    self._columns = [CELEBA_ATTRIBUTES.index(name) for name in self.attributes]

  @property
  def num_attributes(self) -> int:
    """The length of the condition vector."""
    return len(self.attributes)

  def encode(self, labels: torch.Tensor) -> torch.Tensor:
    """Maps ``(B, 40)`` zero/one labels to ``(B, A)`` signed conditions."""
    if labels.ndim != 2 or labels.shape[1] != len(CELEBA_ATTRIBUTES):
      raise ValueError(
        f"Expected labels of shape (B, {len(CELEBA_ATTRIBUTES)}), the CelebA "
        f"attributes, got {tuple(labels.shape)}."
      )
    selected = labels[:, self._columns]
    return torch.where(selected > 0, 1.0, -1.0).to(torch.float32)

  def train_labels(self, labels: torch.Tensor) -> torch.Tensor:
    """Conditions with a random part of each sample's attributes hidden."""
    conditions = self.encode(labels)
    batch = conditions.shape[0]
    keep_rate = torch.rand(batch, 1, device=conditions.device)
    keep = torch.rand_like(conditions) < keep_rate
    hide_all = torch.rand(batch, 1, device=conditions.device) < self.uncond_prob
    return conditions * (keep & ~hide_all)

  def parse(self, text: str) -> torch.Tensor:
    """Turns ``"glasses, blond, no beard"`` into a condition ``(A,)``.

    Raises:
      ValueError: For an unknown, unsupported or contradictory term.
    """
    condition = torch.zeros(self.num_attributes)
    names = {_normalise(name): name for name in CELEBA_ATTRIBUTES}
    for term in re.split(r"[,;\n]|\band\b", text):
      term = _normalise(term)
      if not term:
        continue
      sign = 1
      for prefix in _NEGATIONS:
        if term.startswith(prefix):
          sign, term = -1, term[len(prefix) :].strip()
          break
      if term in _ALIASES:
        name, alias_sign = _ALIASES[term]
        sign *= alias_sign
      elif term in names:
        name = names[term]
      else:
        close = difflib.get_close_matches(
          term, [*_ALIASES, *names], n=3, cutoff=0.6
        )
        hint = f" Did you mean {', '.join(close)}?" if close else ""
        raise ValueError(f"Unknown attribute {term!r}.{hint}")
      if name not in self.attributes:
        raise ValueError(
          f"This model is not conditioned on {name!r}; it supports "
          f"{', '.join(self.attributes)}."
        )
      index = self.attributes.index(name)
      if condition[index] not in (0, sign):
        raise ValueError(f"Contradictory terms for {name!r} in {text!r}.")
      condition[index] = sign
    return condition
