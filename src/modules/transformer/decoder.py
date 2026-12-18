"""Decoder block của Transformer."""

from __future__ import annotations

from typing import Optional

from torch import Tensor, nn

from .cross_attention import CrossAttention
from .ffn import FFN
from .positional_encoding import PositionalEncoding
from .self_attention import SelfAttention


class Decoder(nn.Module):
    """Chuỗi decoder layer gồm masked self-attention và cross-attention."""

    def __init__(
        self,
        input_dim: int,
        target_vocab_size: int,
        tgt_pad_id: int,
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
        """Khởi tạo các decoder layer.

        Args:
            input_dim: Số chiều embedding và vector target.
            target_vocab_size: Số lượng token trong vocabulary target.
            tgt_pad_id: ID của token padding target.
            attention_hidden_dim: Số chiều query/key.
            ffn_hidden_dim: Số chiều ẩn của FFN.
            num_layers: Số decoder layer.
            dropout_p: Xác suất dropout.
            max_len: Độ dài câu tối đa cho positional encoding.
            num_heads: Số head của attention.
            activation: Hàm kích hoạt của FFN (``relu``, ``gelu``, ``silu``).
            scale_embedding: Có nhân embedding với ``sqrt(input_dim)`` hay không.
            interleaved_pe: Bố cục sin/cos của positional encoding.
            attention_dropout_p: Xác suất dropout của attention weights.
        """
        super().__init__()
        self.input_dim = input_dim
        self.scale_embedding = scale_embedding
        self.embedding = nn.Embedding(
            num_embeddings=target_vocab_size,
            embedding_dim=input_dim,
            padding_idx=tgt_pad_id,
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
                            causal_masked=True,
                            num_heads=num_heads,
                            dropout_p=attention_dropout_p,
                        ),
                        "cross_attention": CrossAttention(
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
                        "self_attention_norm": nn.LayerNorm(input_dim),
                        "cross_attention_norm": nn.LayerNorm(input_dim),
                        "ffn_norm": nn.LayerNorm(input_dim),
                        "dropout": nn.Dropout(dropout_p),
                    }
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        target_tokens: Tensor,
        encoder_outputs: Tensor,
        tgt_mask: Optional[Tensor] = None,
        src_mask: Optional[Tensor] = None,
        *,
        return_attention: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor, Tensor]:
        """Giải mã target dựa trên target trước đó và output encoder.

        Args:
            target_tokens: ID của các token target đầu vào decoder.
            encoder_outputs: Biểu diễn source do encoder tạo ra.
            tgt_mask: Mask target của batch hiện tại.
            src_mask: Mask source dùng cho cross-attention.
            return_attention: Nếu ``True``, trả thêm self-attention và cross-attention tầng cuối.
        """
        max_len = self.positional_encoding.encoding.shape[1]
        target_tokens = target_tokens[:, :max_len]
        if tgt_mask is not None:
            tgt_mask = tgt_mask[..., :max_len]
        if src_mask is not None:
            src_mask = src_mask[..., :encoder_outputs.size(1)]

        emb = self.embedding(target_tokens)
        if self.scale_embedding:
            emb = emb * (self.input_dim ** 0.5)
        x = self.embed_dropout(self.positional_encoding(emb))

        final_self_attention = None
        final_cross_attention = None
        for layer_index, layer in enumerate(self.layers):
            is_final_layer = layer_index == len(self.layers) - 1
            self_attention_result = layer["self_attention"](
                query_vectors=x,
                key_vectors=x,
                value_vectors=x,
                padding_mask=tgt_mask,
                return_attention=return_attention and is_final_layer,
            )
            if return_attention and is_final_layer:
                self_attn_output, final_self_attention = self_attention_result
            else:
                self_attn_output = self_attention_result
            x = layer["self_attention_norm"](x + layer["dropout"](self_attn_output))

            cross_attention_result = layer["cross_attention"](
                query_vectors=x,
                key_vectors=encoder_outputs,
                value_vectors=encoder_outputs,
                padding_mask=src_mask,
                return_attention=return_attention and is_final_layer,
            )
            if return_attention and is_final_layer:
                cross_attn_output, final_cross_attention = cross_attention_result
            else:
                cross_attn_output = cross_attention_result
            x = layer["cross_attention_norm"](x + layer["dropout"](cross_attn_output))

            ffn_output = layer["ffn"](x)
            x = layer["ffn_norm"](x + ffn_output)

        if return_attention:
            if final_self_attention is None or final_cross_attention is None:
                raise RuntimeError("Decoder không có layer để lấy attention.")
            return x, final_self_attention, final_cross_attention
        return x
