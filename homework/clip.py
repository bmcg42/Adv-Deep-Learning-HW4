from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torchvision as tv
from peft import LoraConfig, TaskType, get_peft_model
from PIL import Image
from torch.utils.data import Dataset
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoProcessor, Trainer, TrainingArguments

from .base_vlm import BaseVLM
from .data import CaptionDataset, MultiChoiceQADataset

processor = AutoProcessor.from_pretrained("HuggingFaceTB/SmolVLM-256M-Instruct")

device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
USE_BF16 = device == "cuda" and torch.cuda.is_bf16_supported()
MODEL_DTYPE = torch.bfloat16 if USE_BF16 else torch.float32


def build_image_transform():
    """Use identical deterministic preprocessing for training and evaluation."""
    return tv.transforms.Compose(
        [
            tv.transforms.Resize(192),
            tv.transforms.CenterCrop(192),
            tv.transforms.ToTensor(),
            tv.transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    )


def load(model_name: str = "clip_model"):
    from pathlib import Path

    from peft import PeftModel

    model_path = Path(__file__).parent / model_name

    vlm = BaseVLM()
    vision_encoder = vlm.model.model.vision_model
    text_encoder = vlm.model.model.text_model
    clip = CLIP(vision_encoder, text_encoder)
    clip = PeftModel.from_pretrained(clip, model_path).to(device)

    clip.model.load_pretrained(model_path)
    clip.model.eval()
    clip = clip.to(dtype=MODEL_DTYPE)
    clip.model.eval()

    return clip


def clip_data_collator(features: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    """
    Custom data collator for CLIP training.
    """
    # Get max sequence length
    max_length = max(f["input_ids"].shape[0] for f in features)

    def pad_tensor(tensor, pad_value):
        return torch.cat([tensor, torch.full((max_length - tensor.shape[0],), pad_value, dtype=tensor.dtype)])

    input_ids = torch.stack([pad_tensor(f["input_ids"], pad_value=processor.tokenizer.eos_token_id) for f in features])
    attention_mask = torch.stack([pad_tensor(f["attention_mask"], pad_value=0) for f in features])
    pixel_values = torch.stack([f["pixel_values"] for f in features])  # assume all are same shape
    labels = torch.stack([pad_tensor(f["labels"], pad_value=-100) for f in features])

    return {
        "input_ids": input_ids.long(),
        "attention_mask": attention_mask.long(),
        "pixel_values": pixel_values.float(),
        "labels": labels.long(),
    }


class CaptionDatasetForTraining(Dataset):
    def __init__(self, dataset: CaptionDataset, processor: AutoProcessor):
        self.dataset = dataset
        self.image_processor = build_image_transform()
        self.processor = processor

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        item = self.dataset[idx]
        image = Image.open(item["image_path"]).convert("RGB")
        pixel_values = self.image_processor(image)
        text = item["caption"] + self.processor.tokenizer.eos_token
        text_inputs = self.processor(text=text, return_tensors="pt", padding=True, truncation=True)
        input_ids = text_inputs["input_ids"].squeeze(0).long()
        attention_mask = text_inputs["attention_mask"].squeeze(0)
        return {
            "pixel_values": pixel_values,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": input_ids,  # placeholder to fit the collator
        }



import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_hidden_size(encoder):
    """Get hidden dimension from a Hugging Face model config."""
    config = encoder.config

    for attr in ("hidden_size", "d_model", "n_embd"):
        if hasattr(config, attr):
            return getattr(config, attr)

    raise ValueError("Could not determine encoder hidden size.")


class CLIP(nn.Module):
    def __init__(
        self,
        vision_encoder: nn.Module,
        text_encoder: nn.Module,
        proj_dim: int = 64,
        temperature: float = 0.07,
    ):
        super().__init__()

        self.vision_encoder = vision_encoder
        self.text_encoder = text_encoder

        vision_dim = get_hidden_size(vision_encoder)
        text_dim = get_hidden_size(text_encoder)

        # Project both encoders into the same embedding space
        self.image_projection = nn.Linear(
            vision_dim, proj_dim, bias=False
        )
        self.text_projection = nn.Linear(
            text_dim, proj_dim, bias=False
        )

        # Learnable temperature, represented as log(1 / temperature)
        self.logit_scale = nn.Parameter(
            torch.tensor(math.log(1.0 / temperature))
        )

    def encode_image(self, image: torch.Tensor) -> torch.Tensor:
        outputs = self.vision_encoder(
            pixel_values=image,
            return_dict=True,
        )

        # Idefics3's vision transformer returns patch tokens without a pooled
        # CLS representation. Mean-pool the patch sequence instead of using
        # only the first patch, which is not a meaningful global image summary.
        pooled_output = getattr(outputs, "pooler_output", None)
        if pooled_output is not None:
            features = pooled_output
        else:
            features = outputs.last_hidden_state.mean(dim=1)

        features = self.image_projection(features)

        return F.normalize(features, p=2, dim=-1)

    def encode_text(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor = None,
    ) -> torch.Tensor:

        outputs = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )

        # LlamaModel exposes the final layer directly; retaining every layer's
        # hidden states is unnecessary for contrastive pooling.
        hidden_states = outputs.last_hidden_state

        # Pool the final non-padding token (appropriate for a causal LLM)
        if attention_mask is not None:
            positions = torch.arange(
                hidden_states.size(1),
                device=hidden_states.device,
            ).expand_as(attention_mask)

            last_token_indices = positions.masked_fill(
                attention_mask == 0, -1
            ).max(dim=1).values

            features = hidden_states[
                torch.arange(hidden_states.size(0), device=hidden_states.device),
                last_token_indices,
            ]
        else:
            features = hidden_states[:, -1]

        features = self.text_projection(features)

        return F.normalize(features, p=2, dim=-1)

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor = None,
        labels: torch.Tensor = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        image_features = self.encode_image(pixel_values)

        text_features = self.encode_text(
            input_ids,
            attention_mask,
        )

        # Convert learned log scale into a positive similarity multiplier
        logit_scale = self.logit_scale.exp().clamp(max=100.0)

        return image_features, text_features, logit_scale

    def save_pretrained(self, save_directory: str, **kwargs):
        """Save projection layers and temperature."""
        save_directory = Path(save_directory)
        save_directory.mkdir(parents=True, exist_ok=True)

        additional_state_dict = {}

        for name, param in self.named_parameters():
            if "vision_encoder." in name or "text_encoder." in name:
                continue

            additional_state_dict[name] = param.detach().cpu()

        torch.save(
            additional_state_dict,
            save_directory / "additional_weights.pt",
        )

    def load_pretrained(self, load_directory: str, **kwargs):
        """Load projection layers and temperature."""
        weights_path = Path(load_directory) / "additional_weights.pt"

        if not weights_path.exists():
            return

        additional_state_dict = torch.load(
            weights_path,
            map_location="cpu",
            weights_only=True,
        )

        with torch.no_grad():
            for name, param in self.named_parameters():
                if name in additional_state_dict:
                    param.copy_(additional_state_dict[name])

    def set_trainable_parameters(self):
        """Train projection layers and temperature; preserve encoder adapters."""
        for name, param in self.named_parameters():
            if "vision_encoder." in name or "text_encoder." in name:
                continue

            param.requires_grad = True

    def gradient_checkpointing_enable(self, **kwargs):
        self.vision_encoder.gradient_checkpointing_enable(**kwargs)
        self.text_encoder.gradient_checkpointing_enable(**kwargs)

    def enable_input_require_grads(self):
        def make_inputs_require_grads(module, input, output):
            output.requires_grad_(True)

        self.vision_encoder.embeddings.register_forward_hook(
            make_inputs_require_grads
        )
        self.text_encoder.get_input_embeddings().register_forward_hook(
            make_inputs_require_grads
        )


def compute_clip_loss(
    outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
    labels: torch.Tensor,
    num_items_in_batch: int | None = None,
) -> torch.Tensor:

    image_features, text_features, logit_scale = outputs

    # Pairwise image-text similarity scores
    logits_per_image = (
        logit_scale * image_features @ text_features.T
    )

    logits_per_text = logits_per_image.T

    # The matching image-caption pairs occupy the diagonal
    batch_size = image_features.shape[0]

    targets = torch.arange(
        batch_size,
        device=image_features.device,
    )

    # Symmetric image-to-text and text-to-image contrastive loss
    image_loss = F.cross_entropy(logits_per_image, targets)
    text_loss = F.cross_entropy(logits_per_text, targets)

    return (image_loss + text_loss) / 2



def get_target_modules_for_lora(model: nn.Module) -> list[str]:
    target_modules = []
    for name, module in model.named_modules():
        # if isinstance(module, nn.Linear) and ("vision_encoder" in name and "projection" not in name):
        if (
            isinstance(module, nn.Linear)
            and ("vision_encoder" in name or "text_encoder" in name)
            and "projection" not in name
        ):
            target_modules.append(name)

    return target_modules


def train(
    data_dir: Path | None = None,
    train_dataset_name: str = "train",
    output_dir: str = "clip",
    num_train_epochs: float = 1.0,  # for debugging purpose, increase this once the dry run works
    per_device_train_batch_size: int = 2**8,
    gradient_accumulation_steps: int = 1,
    learning_rate: float = 5e-4,
    num_workers: int = 4,
):
    vlm = BaseVLM()

    output_dir = Path(__file__).parent / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize TensorBoard writer
    tensorboard_dir = output_dir / "tensorboard"
    tensorboard_dir.mkdir(exist_ok=True)
    writer = SummaryWriter(log_dir=tensorboard_dir)

    # Initialize model and processor
    vision_encoder = vlm.model.model.vision_model
    text_encoder = vlm.model.model.text_model
    model = CLIP(vision_encoder, text_encoder).to(device=device, dtype=MODEL_DTYPE)
    model.set_trainable_parameters()

    peft_config = LoraConfig(
        task_type=TaskType.FEATURE_EXTRACTION,
        inference_mode=False,
        r=8,
        lora_alpha=32,
        lora_dropout=0.0,
        # target_modules="all-linear",
        target_modules=get_target_modules_for_lora(model),
        bias="none",
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    model.to(device)
    model.train()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    # load dataset
    train_dataset = CaptionDataset(train_dataset_name, data_dir)
    train_dataset = CaptionDatasetForTraining(train_dataset, processor)

    training_args = TrainingArguments(
        output_dir=output_dir,
        logging_dir=output_dir,
        report_to="tensorboard",
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_train_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        gradient_checkpointing=True,
        learning_rate=learning_rate,
        bf16=USE_BF16,
        logging_steps=1,
        save_strategy="steps",
        save_steps=50,
        save_total_limit=2,
        label_names=["labels"],
        dataloader_num_workers=num_workers,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=clip_data_collator,
        compute_loss_func=compute_clip_loss,
    )

    trainer.train()

    # save model
    trainer.save_model(output_dir)
    model.model.save_pretrained(output_dir)

    writer.close()

    return model, processor


def demo_train():
    train(
        train_dataset_name="train_demo",
        output_dir="demo_clip",
        num_train_epochs=1,
        per_device_train_batch_size=2,
        num_workers=1,
        gradient_accumulation_steps=1,
        learning_rate=1e-8,
    )


def test(ckpt_path: str, val_dataset: str = "valid_grader"):
    import tqdm

    testset = MultiChoiceQADataset(val_dataset)

    clip = load(ckpt_path)
    clip = clip.model.to(device)

    image_processor = build_image_transform()

    correct_count = 0
    total_count = 0

    for pair in tqdm.tqdm(testset):
        image = Image.open(pair["image_path"]).convert("RGB")
        pixel_values = image_processor(image).unsqueeze(0).to(device=device, dtype=MODEL_DTYPE)
        text_inputs = processor(
            text=[s + processor.tokenizer.eos_token for s in pair["candidates"]],
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        input_ids = text_inputs["input_ids"].long().to(device)
        attention_mask = text_inputs["attention_mask"].to(device)
        vision_feature, text_feature, _ = clip(pixel_values, input_ids, attention_mask)
        prediction = torch.matmul(vision_feature, text_feature.T).argmax(dim=-1)
        if prediction == pair["correct_index"]:
            correct_count += 1
        total_count += 1

    print(f"Accuracy: {correct_count / total_count}")


def main():
    from fire import Fire

    Fire({"train": train, "test": test})


if __name__ == "__main__":
    main()
