"""Arsitektur MCB dari notebook; seluruh bobot dimuat dari checkpoint tersimpan."""
import torch
from torch import nn
import torch.nn.functional as F
from transformers import AutoModel
from torchvision.models import swin_v2_t
SEED_LMF = 42

class IndoBERTweetFusionBase(nn.Module):
    def __init__(self, text_config):
        super().__init__()

        self.text_encoder = AutoModel.from_config(text_config)
        self.text_encoder.requires_grad_(False)

        # Sama dengan LMF: fine-tune dua blok terakhir IndoBERTweet.
        for block in self.text_encoder.encoder.layer[-2:]:
            block.requires_grad_(True)

    def get_text_features(self, input_ids, attention_mask):
        output = self.text_encoder(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        return output.last_hidden_state[:, 0, :]  # CLS, sama dengan LMF

    def forward(self, input_ids, attention_mask, image):
        text = self.get_text_features(input_ids, attention_mask)
        visual = self.image_encoder(image)
        fused = self.fusion(text, visual)
        return self.classifier(fused)

def make_fusion_classifier(fusion_dim, dropout):
    return nn.Sequential(
        nn.Linear(fusion_dim, 64),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(64, 2)
    )

class MCBFusion(nn.Module):
    def __init__(self, text_dim, image_dim, fusion_dim, dropout):
        super().__init__()
        self.fusion_dim = fusion_dim
        self.dropout = nn.Dropout(dropout)

        generator = torch.Generator().manual_seed(SEED_LMF)

        def make_sketch(input_dim):
            buckets = torch.randint(fusion_dim, (input_dim,), generator=generator)
            signs = 2 * torch.randint(2, (input_dim,), generator=generator) - 1
            matrix = F.one_hot(buckets, num_classes=fusion_dim).float()
            return matrix * signs.float().unsqueeze(1)

        self.register_buffer("text_sketch", make_sketch(text_dim))
        self.register_buffer("image_sketch", make_sketch(image_dim))

    def forward(self, text, image):
        with torch.autocast(device_type=text.device.type, enabled=False):
            text_compact = text.float() @ self.text_sketch
            image_compact = image.float() @ self.image_sketch

            text_fft = torch.fft.rfft(text_compact, dim=-1)
            image_fft = torch.fft.rfft(image_compact, dim=-1)
            fused = torch.fft.irfft(
                text_fft * image_fft, n=self.fusion_dim, dim=-1
            )

            fused = torch.sign(fused) * torch.sqrt(fused.abs() + 1e-10)
            fused = F.normalize(fused, p=2, dim=-1)

        return self.dropout(fused)

class IndoBERTweetSwinMCB(IndoBERTweetFusionBase):
    def __init__(self, text_config, fusion_dim=128, dropout=0.3):
        super().__init__(text_config)

        self.image_encoder = swin_v2_t(
            weights=None
        )
        image_dim = self.image_encoder.head.in_features
        self.image_encoder.head = nn.Identity()

        self.image_encoder.requires_grad_(False)
        self.image_encoder.features[-1].requires_grad_(True)
        self.image_encoder.norm.requires_grad_(True)

        self.fusion = MCBFusion(
            self.text_encoder.config.hidden_size,
            image_dim,
            fusion_dim,
            dropout
        )
        self.classifier = make_fusion_classifier(fusion_dim, dropout)
