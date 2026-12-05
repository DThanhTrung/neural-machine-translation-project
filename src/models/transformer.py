"""Mô hình Transformer hoàn chỉnh."""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor, nn

from ..modules.transformer import (
    Decoder,
    Encoder,
)


class Transformers(nn.Module):
    """Mô hình Transformer gồm positional encoding, encoder và decoder."""

    def __init__(
        self,
        input_dim: int,
        attention_hidden_dim: int,
        ffn_hidden_dim: int,
        num_layers: int,
        dropout_p: float,
        tgt_vocab_size: int,
        max_len: int,
        src_pad_id: int,
        tgt_pad_id: int,
        src_vocab_size: int,
    ) -> None:
        """Khởi tạo toàn bộ module và projection ra vocabulary target.

        Args:
            input_dim: Số chiều vector đầu vào của encoder và decoder.
            attention_hidden_dim: Số chiều query/key trong attention.
            ffn_hidden_dim: Số chiều ẩn của FFN.
            num_layers: Số layer dùng cho encoder và decoder.
            dropout_p: Xác suất dropout của các layer.
            tgt_vocab_size: Kích thước vocabulary target.
            src_vocab_size: Kích thước vocabulary source.
            max_len: Độ dài câu lớn nhất cho positional encoding.
        """
        super().__init__()
        self.src_pad_id = src_pad_id
        self.tgt_pad_id = tgt_pad_id
        self.input_dim = input_dim
        self.tgt_vocab_size = tgt_vocab_size
        self.encoder = Encoder(
            input_dim,
            src_vocab_size,
            src_pad_id,
            attention_hidden_dim,
            ffn_hidden_dim,
            num_layers,
            dropout_p,
            max_len,
        )
        self.decoder = Decoder(
            input_dim,
            tgt_vocab_size,
            tgt_pad_id,
            attention_hidden_dim,
            ffn_hidden_dim,
            num_layers,
            dropout_p,
            max_len,
        )

        self.weight_linear_output = nn.Parameter(torch.empty(input_dim, tgt_vocab_size))
        self.bias_linear_output = nn.Parameter(torch.zeros(tgt_vocab_size))

        nn.init.xavier_uniform_(self.weight_linear_output)


    def make_src_mask(self, source_tokens: Tensor) -> Tensor:
        """Tạo mask padding cho token source."""
        return (self.src_pad_id == source_tokens)


    def make_tgt_mask(self, target_tokens: Tensor) -> Tensor:
        """Tạo mask padding kết hợp causal mask cho token target."""
        return (self.tgt_pad_id == target_tokens)


    def encode(
        self, source_tokens: Tensor, src_mask: Optional[Tensor] = None
    ) -> Tensor:
        """Cộng mã hóa vị trí và chạy riêng nhánh encoder."""
        return self.encoder(
            source_tokens=source_tokens,
            src_mask=src_mask
        )


    def decode(
        self,
        target_tokens: Tensor,
        encoder_outputs: Tensor,
        tgt_mask: Optional[Tensor] = None,
        src_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Chạy riêng nhánh decoder dựa trên output encoder."""
        return self.decoder(
            target_tokens=target_tokens,
            encoder_outputs=encoder_outputs,
            tgt_mask=tgt_mask,
            src_mask=src_mask
        )


    def forward(
        self,
        source_tokens: Tensor,
        target_tokens: Tensor,
        src_mask: Optional[Tensor] = None,
        tgt_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Encode source, decode target và trả logits theo vocabulary target."""
        if src_mask is None:
            src_mask = self.make_src_mask(source_tokens=source_tokens)
        if tgt_mask is None:
            tgt_mask = self.make_tgt_mask(target_tokens=target_tokens)

        encoder_output = self.encode(
            source_tokens=source_tokens,
            src_mask=src_mask
        )
        decoder_output = self.decode(
            target_tokens=target_tokens,
            encoder_outputs=encoder_output,
            tgt_mask=tgt_mask,
            src_mask=src_mask,
        )

        return (decoder_output @ self.weight_linear_output + 
                self.bias_linear_output)

    @torch.no_grad()
    def generate(
        self,
        src_tokens: Tensor,
        bos_id: int,
        eos_id: int,
        max_len: int = 128,
    ) -> Tensor:
        """Sinh target tự hồi quy từ source token IDs.

        Trả về tensor ``(batch_size, generated_length)`` có chứa ``bos_id``.
        ``max_len`` tính cả token bắt đầu.
        """
        if max_len < 1:
            raise ValueError("max_len phải lớn hơn hoặc bằng 1")
        was_training = self.training
        self.eval()
        try:
            if src_tokens.ndim != 2:
                src_tokens = src_tokens[None, :]

            src_mask = self.make_src_mask(src_tokens)
            encoder_outputs = self.encode(
                source_tokens=src_tokens,
                src_mask=src_mask,
            )

            batch_size = src_tokens.size(0)
            generated_ids = torch.full(
                (batch_size, 1),
                fill_value=bos_id,
                dtype=torch.long,
                device=src_tokens.device,
            )
            finished = torch.zeros(
                batch_size,
                dtype=torch.bool,
                device=src_tokens.device,
            )

            for _ in range(max_len - 1):
                tgt_mask = self.make_tgt_mask(generated_ids)
                decoder_outputs = self.decode(
                    target_tokens=generated_ids,
                    encoder_outputs=encoder_outputs,
                    tgt_mask=tgt_mask,
                    src_mask=src_mask,
                )

                logits = (
                    decoder_outputs[:, -1, :] @ self.weight_linear_output
                    + self.bias_linear_output
                )
                next_ids = logits.argmax(dim=-1)

                next_ids = torch.where(
                    finished,
                    torch.full_like(next_ids, self.tgt_pad_id),
                    next_ids,
                )
                generated_ids = torch.cat((generated_ids, next_ids.unsqueeze(1)), dim=1)

                finished |= next_ids.eq(eos_id)
                if finished.all():
                    break
            return generated_ids
        finally:
            self.train(was_training)


__all__ = ["Transformers"]
