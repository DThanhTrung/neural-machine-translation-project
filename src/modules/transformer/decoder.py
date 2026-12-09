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
        use_out_proj: bool = False,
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
            use_out_proj: Có bật phép chiếu đầu ra ``Wo`` trong attention hay không.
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
                            use_out_proj=use_out_proj,
                        ),
                        "cross_attention": CrossAttention(
                            input_dim,
                            attention_hidden_dim,
                            num_heads=num_heads,
                            dropout_p=attention_dropout_p,
                            use_out_proj=use_out_proj,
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
        return_cross_attn: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Giải mã target dựa trên target trước đó và output encoder.

        Args:
            target_tokens: ID của các token target đầu vào decoder.
            encoder_outputs: Biểu diễn source do encoder tạo ra.
            tgt_mask: Mask target của batch hiện tại.
            src_mask: Mask source dùng cho cross-attention.
            return_cross_attn: Nếu ``True``, trả thêm trọng số cross-attention tầng cuối.
        """
        emb = self.embedding(target_tokens)
        if self.scale_embedding:
            emb = emb * (self.input_dim ** 0.5)
        x = self.embed_dropout(self.positional_encoding(emb))
        last_cross_attn: Optional[Tensor] = None
        for idx, layer in enumerate(self.layers):
            self_attn_output = layer["self_attention"](
                query_vectors=x,
                key_vectors=x,
                value_vectors=x,
                padding_mask=tgt_mask,
            )
            x = layer["self_attention_norm"](x + layer["dropout"](self_attn_output))

            want_weights = return_cross_attn and (idx == len(self.layers) - 1)
            cross_res = layer["cross_attention"](
                query_vectors=x,
                key_vectors=encoder_outputs,
                value_vectors=encoder_outputs,
                padding_mask=src_mask,
                return_weights=want_weights,
            )
            if want_weights:
                cross_attn_output, last_cross_attn = cross_res
            else:
                cross_attn_output = cross_res
            x = layer["cross_attention_norm"](x + layer["dropout"](cross_attn_output))

            ffn_output = layer["ffn"](x)
            x = layer["ffn_norm"](x + ffn_output)

        if return_cross_attn:
            assert last_cross_attn is not None
            return x, last_cross_attn
        return x
