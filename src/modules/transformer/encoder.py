"""Encoder block của Transformer."""

from __future__ import annotations

from typing import Optional

from torch import Tensor, nn

from .ffn import FFN
from .positional_encoding import PositionalEncoding
from .self_attention import SelfAttention


class Encoder(nn.Module):
    """Chuỗi encoder layer gồm self-attention, residual và LayerNorm."""

    def __init__(
        self,
        input_dim: int,
        source_vocab_size: int,
        src_pad_id: int,
        attention_hidden_dim: int,
        ffn_hidden_dim: int,
        num_layers: int,
        dropout_p: float = 0.3,
        max_len: int = 1024,
        num_heads: int = 1,
        activation: str = "relu",
        scale_embedding: bool = False,
        interleaved_pe: bool = True,
        attention_dropout_p: float = 0.0,
    ) -> None:
        """Khởi tạo các cặp self-attention và FFN.

        Args:
            input_dim: Số chiều embedding và vector source.
            source_vocab_size: Số lượng token trong vocabulary source.
            src_pad_id: ID của token padding source.
            attention_hidden_dim: Số chiều query/key.
            ffn_hidden_dim: Số chiều ẩn của FFN.
            num_layers: Số encoder layer.
            dropout_p: Xác suất dropout.
            max_len: Độ dài câu tối đa cho positional encoding.
            num_heads: Số head của self-attention.
            activation: Hàm kích hoạt của FFN (``relu``, ``gelu``, ``silu``).
            scale_embedding: Có nhân embedding với ``sqrt(input_dim)`` hay không.
            interleaved_pe: Bố cục sin/cos của positional encoding.
            attention_dropout_p: Xác suất dropout của attention weights.
        """
        super().__init__()
        self.input_dim = input_dim
        self.scale_embedding = scale_embedding
        self.embedding = nn.Embedding(
            num_embeddings=source_vocab_size,
            embedding_dim=input_dim,
            padding_idx=src_pad_id,
        )
        self.positional_encoding = PositionalEncoding(
            input_dim, max_len, interleaved=interleaved_pe
        )
        self.embed_dropout = nn.Dropout(dropout_p) if scale_embedding else nn.Identity()
        self.layers = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "self_attention": SelfAttention(
                            input_dim,
                            attention_hidden_dim,
                            num_heads=num_heads,
                            dropout_p=attention_dropout_p,
                        ),
                        "ffn": FFN(
                            input_dim,
                            ffn_hidden_dim,
                            dropout_p,
                            activation=activation,
                        ),
                        "attention_norm": nn.LayerNorm(input_dim),
                        "ffn_norm": nn.LayerNorm(input_dim),
                        "dropout": nn.Dropout(dropout_p),
                    }
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        source_tokens: Tensor,
        src_mask: Optional[Tensor] = None,
        *,
        return_attention: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Embed source token IDs rồi mã hóa thành ``(B, source_len, input_dim)``."""
        max_len = self.positional_encoding.encoding.shape[1]
        source_tokens = source_tokens[:, :max_len]
        if src_mask is not None:
            src_mask = src_mask[..., :max_len]

        emb = self.embedding(source_tokens)
        if self.scale_embedding:
            emb = emb * (self.input_dim ** 0.5)
        x = self.embed_dropout(self.positional_encoding(emb))

        final_attention = None
        for layer_index, layer in enumerate(self.layers):
            is_final_layer = layer_index == len(self.layers) - 1
            attention_result = layer["self_attention"](
                query_vectors=x,
                key_vectors=x,
                value_vectors=x,
                padding_mask=src_mask,
                return_attention=return_attention and is_final_layer,
            )
            if return_attention and is_final_layer:
                attn_output, final_attention = attention_result
            else:
                attn_output = attention_result
            x = layer["attention_norm"](x + layer["dropout"](attn_output))

            ffn_output = layer["ffn"](x)
            x = layer["ffn_norm"](x + ffn_output)

        if return_attention:
            if final_attention is None:
                raise RuntimeError("Encoder không có layer để lấy attention.")
            return x, final_attention
        return x
