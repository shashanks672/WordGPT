import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# WordGPT Configuration
# ============================================================

vocab_size = 150816
block_size = 128

embedding_dim = 256
num_heads = 8
num_layers = 6

dropout = 0.1


# ============================================================
# Causal Self-Attention
# ============================================================

class CausalSelfAttention(nn.Module):

    def __init__(self):
        super().__init__()

        assert embedding_dim % num_heads == 0

        self.head_dim = embedding_dim // num_heads

        # Query, Key, Value projections
        self.qkv = nn.Linear(
            embedding_dim,
            3 * embedding_dim
        )

        # Output projection
        self.proj = nn.Linear(
            embedding_dim,
            embedding_dim
        )

        self.dropout = nn.Dropout(dropout)

        # Causal mask
        mask = torch.tril(
            torch.ones(
                block_size,
                block_size
            )
        )

        self.register_buffer(
            "mask",
            mask
        )

    def forward(self, x):

        B, T, C = x.shape

        # ----------------------------------------------------
        # Create Q, K, V
        # ----------------------------------------------------

        qkv = self.qkv(x)

        q, k, v = qkv.chunk(3, dim=-1)

        # ----------------------------------------------------
        # Split into attention heads
        # ----------------------------------------------------

        q = q.view(
            B,
            T,
            num_heads,
            self.head_dim
        ).transpose(1, 2)

        k = k.view(
            B,
            T,
            num_heads,
            self.head_dim
        ).transpose(1, 2)

        v = v.view(
            B,
            T,
            num_heads,
            self.head_dim
        ).transpose(1, 2)

        # ----------------------------------------------------
        # Attention scores
        # ----------------------------------------------------

        attention_scores = (
            q @ k.transpose(-2, -1)
        ) / (self.head_dim ** 0.5)

        # ----------------------------------------------------
        # Causal masking
        # ----------------------------------------------------

        attention_scores = attention_scores.masked_fill(
            self.mask[:T, :T] == 0,
            float("-inf")
        )

        # ----------------------------------------------------
        # Softmax
        # ----------------------------------------------------

        attention_weights = F.softmax(
            attention_scores,
            dim=-1
        )

        attention_weights = self.dropout(
            attention_weights
        )

        # ----------------------------------------------------
        # Weighted sum of values
        # ----------------------------------------------------

        out = attention_weights @ v

        # ----------------------------------------------------
        # Combine heads
        # ----------------------------------------------------

        out = out.transpose(1, 2).contiguous()

        out = out.view(
            B,
            T,
            C
        )

        # ----------------------------------------------------
        # Output projection
        # ----------------------------------------------------

        out = self.proj(out)

        return self.dropout(out)


# ============================================================
# Feed Forward Network
# ============================================================

class FeedForward(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(
                embedding_dim,
                4 * embedding_dim
            ),

            nn.GELU(),

            nn.Linear(
                4 * embedding_dim,
                embedding_dim
            ),

            nn.Dropout(dropout)
        )

    def forward(self, x):

        return self.network(x)


# ============================================================
# Transformer Block
# ============================================================

class TransformerBlock(nn.Module):

    def __init__(self):
        super().__init__()

        self.ln1 = nn.LayerNorm(
            embedding_dim
        )

        self.attention = CausalSelfAttention()

        self.ln2 = nn.LayerNorm(
            embedding_dim
        )

        self.feed_forward = FeedForward()

    def forward(self, x):

        # Pre-LayerNorm architecture

        x = x + self.attention(
            self.ln1(x)
        )

        x = x + self.feed_forward(
            self.ln2(x)
        )

        return x


# ============================================================
# WordGPT
# ============================================================

class WordGPT(nn.Module):

    def __init__(self):
        super().__init__()

        # ----------------------------------------------------
        # Token Embedding
        # ----------------------------------------------------

        self.token_embedding = nn.Embedding(
            vocab_size,
            embedding_dim
        )

        # ----------------------------------------------------
        # Position Embedding
        # ----------------------------------------------------

        self.position_embedding = nn.Embedding(
            block_size,
            embedding_dim
        )

        # ----------------------------------------------------
        # Transformer Blocks
        # ----------------------------------------------------

        self.blocks = nn.Sequential(
            *[
                TransformerBlock()
                for _ in range(num_layers)
            ]
        )

        # ----------------------------------------------------
        # Final LayerNorm
        # ----------------------------------------------------

        self.ln_f = nn.LayerNorm(
            embedding_dim
        )

        # ----------------------------------------------------
        # Output projection
        # ----------------------------------------------------

        self.lm_head = nn.Linear(
            embedding_dim,
            vocab_size,
            bias=False
        )

        # ----------------------------------------------------
        # Weight tying
        # ----------------------------------------------------

        self.lm_head.weight = (
            self.token_embedding.weight
        )

        # ----------------------------------------------------
        # Initialize weights
        # ----------------------------------------------------

        self.apply(self._init_weights)

    def _init_weights(self, module):

        if isinstance(module, nn.Linear):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

            if module.bias is not None:
                nn.init.zeros_(
                    module.bias
                )

        elif isinstance(module, nn.Embedding):

            nn.init.normal_(
                module.weight,
                mean=0.0,
                std=0.02
            )

    def forward(self, idx, targets=None):

        B, T = idx.shape

        # ----------------------------------------------------
        # Token embeddings
        # ----------------------------------------------------

        token_embeddings = self.token_embedding(idx)

        # ----------------------------------------------------
        # Position embeddings
        # ----------------------------------------------------

        positions = torch.arange(
            T,
            device=idx.device
        )

        position_embeddings = self.position_embedding(
            positions
        )

        # ----------------------------------------------------
        # Combine embeddings
        # ----------------------------------------------------

        x = (
            token_embeddings
            + position_embeddings
        )

        # ----------------------------------------------------
        # Transformer
        # ----------------------------------------------------

        x = self.blocks(x)

        # ----------------------------------------------------
        # Final normalization
        # ----------------------------------------------------

        x = self.ln_f(x)

        # ----------------------------------------------------
        # Language-model head
        # ----------------------------------------------------

        logits = self.lm_head(x)

        # ----------------------------------------------------
        # Loss
        # ----------------------------------------------------

        loss = None

        if targets is not None:

            B, T, C = logits.shape

            logits = logits.view(
                B * T,
                C
            )

            targets = targets.view(
                B * T
            )

            loss = F.cross_entropy(
                logits,
                targets
            )

        return logits, loss