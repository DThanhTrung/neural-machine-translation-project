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
        self,
        source_tokens: Tensor,
        src_mask: Optional[Tensor] = None,
        *,
        return_attention: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Cộng mã hóa vị trí và chạy riêng nhánh encoder."""
        return self.encoder(
            source_tokens=source_tokens,
            src_mask=src_mask,
            return_attention=return_attention,
        )


    def decode(
        self,
        target_tokens: Tensor,
        encoder_outputs: Tensor,
        tgt_mask: Optional[Tensor] = None,
        src_mask: Optional[Tensor] = None,
        *,
        return_attention: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor, Tensor]:
        """Chạy riêng nhánh decoder dựa trên output encoder."""
        return self.decoder(
            target_tokens=target_tokens,
            encoder_outputs=encoder_outputs,
            tgt_mask=tgt_mask,
            src_mask=src_mask,
            return_attention=return_attention,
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
        *,
        k: int = 4,
        length_penalty: float = 0.6,
        return_attentions: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        """Sinh target bằng beam search từ source token IDs.

        Trả tensor ``(batch_size, generated_length)`` có chứa ``bos_id``.
        ``k`` là số giả thuyết được giữ lại ở mỗi bước. Nếu
        ``return_attentions=True``, trả thêm attention của giả thuyết tốt nhất.
        ``max_len`` tính cả BOS; ``length_penalty`` điều chỉnh thiên lệch về câu ngắn.
        """
        if max_len < 1:
            raise ValueError("max_len phải lớn hơn hoặc bằng 1")
        if not isinstance(k, int) or isinstance(k, bool) or k < 1:
            raise ValueError("k phải là số nguyên dương")
        if length_penalty < 0:
            raise ValueError("length_penalty không được âm")

        was_training = self.training
        self.eval()
        try:
            if src_tokens.ndim != 2:
                src_tokens = src_tokens[None, :]

            src_mask = self.make_src_mask(src_tokens)
            encoder_result = self.encode(
                source_tokens=src_tokens,
                src_mask=src_mask,
                return_attention=return_attentions,
            )
            if return_attentions:
                encoder_outputs, source_self_attention = encoder_result
            else:
                encoder_outputs = encoder_result

            batch_size = src_tokens.size(0)
            best_hypotheses = []
            for batch_index in range(batch_size):
                # Each hypothesis is (tokens, log probability, self-attention rows,
                # cross-attention rows, finished).
                beams = [(
                    torch.tensor([bos_id], dtype=torch.long, device=src_tokens.device),
                    0.0,
                    [],
                    [],
                    False,
                )]
                source_output = encoder_outputs[batch_index : batch_index + 1]
                source_mask = src_mask[batch_index : batch_index + 1]

                for _ in range(max_len - 1):
                    active_beams = [hypothesis for hypothesis in beams if not hypothesis[4]]
                    if not active_beams:
                        break

                    target_tokens = torch.stack([hypothesis[0] for hypothesis in active_beams])
                    beam_encoder_outputs = source_output.expand(len(active_beams), -1, -1)
                    beam_source_mask = source_mask.expand(len(active_beams), -1)
                    decoder_result = self.decode(
                        target_tokens=target_tokens,
                        encoder_outputs=beam_encoder_outputs,
                        tgt_mask=self.make_tgt_mask(target_tokens),
                        src_mask=beam_source_mask,
                        return_attention=return_attentions,
                    )

                    if return_attentions:
                        decoder_outputs, target_self_attention, cross_attention = decoder_result
                    else:
                        decoder_outputs = decoder_result

                    logits = (
                        decoder_outputs[:, -1, :] @ self.weight_linear_output
                        + self.bias_linear_output
                    )
                    log_probs = torch.log_softmax(logits, dim=-1)
                    log_probs[:, bos_id] = float("-inf")
                    log_probs[:, self.tgt_pad_id] = float("-inf")

                    candidates = [hypothesis for hypothesis in beams if hypothesis[4]]
                    tokens_per_beam = min(k, log_probs.size(-1))
                    for beam_index, hypothesis in enumerate(active_beams):
                        next_scores, next_tokens = torch.topk(
                            log_probs[beam_index], k=tokens_per_beam
                        )
                        if return_attentions:
                            self_attention_row = target_self_attention[beam_index, -1, :]
                            cross_attention_row = cross_attention[beam_index, -1, :]

                        for next_score, next_token in zip(next_scores, next_tokens):
                            if not torch.isfinite(next_score):
                                continue
                            token_id = int(next_token.item())
                            new_tokens = torch.cat((hypothesis[0], next_token.view(1)))
                            self_rows = hypothesis[2]
                            cross_rows = hypothesis[3]
                            if return_attentions:
                                self_rows = [*self_rows, self_attention_row]
                                cross_rows = [*cross_rows, cross_attention_row]
                            candidates.append((
                                new_tokens,
                                hypothesis[1] + float(next_score.item()),
                                self_rows,
                                cross_rows,
                                token_id == eos_id,
                            ))

                    if not candidates:
                        break

                    def normalized_score(hypothesis):
                        generated_length = max(1, hypothesis[0].numel() - 1)
                        penalty = ((5.0 + generated_length) / 6.0) ** length_penalty
                        return hypothesis[1] / penalty

                    beams = sorted(candidates, key=normalized_score, reverse=True)[:k]

                def normalized_score(hypothesis):
                    generated_length = max(1, hypothesis[0].numel() - 1)
                    penalty = ((5.0 + generated_length) / 6.0) ** length_penalty
                    return hypothesis[1] / penalty

                best_hypotheses.append(max(beams, key=normalized_score))

            max_generated_length = max(hypothesis[0].numel() for hypothesis in best_hypotheses)
            generated_ids = torch.full(
                (batch_size, max_generated_length),
                fill_value=self.tgt_pad_id,
                dtype=torch.long,
                device=src_tokens.device,
            )
            for batch_index, hypothesis in enumerate(best_hypotheses):
                generated_ids[batch_index, : hypothesis[0].numel()] = hypothesis[0]

            if return_attentions:
                step_count = max(hypothesis[0].numel() - 1 for hypothesis in best_hypotheses)
                target_self_attention_matrix = torch.zeros(
                    batch_size,
                    step_count,
                    step_count,
                    dtype=encoder_outputs.dtype,
                    device=src_tokens.device,
                )
                cross_attention_matrix = encoder_outputs.new_zeros(
                    batch_size, step_count, src_tokens.size(1)
                )
                for batch_index, hypothesis in enumerate(best_hypotheses):
                    for step, attention_row in enumerate(hypothesis[2]):
                        target_self_attention_matrix[
                            batch_index, step, : attention_row.size(0)
                        ] = attention_row
                    for step, attention_row in enumerate(hypothesis[3]):
                        cross_attention_matrix[batch_index, step] = attention_row

                return generated_ids, {
                    "source_self_attention": source_self_attention,
                    "target_self_attention": target_self_attention_matrix,
                    "cross_attention": cross_attention_matrix,
                }
            return generated_ids
        finally:
            self.train(was_training)


__all__ = ["Transformers"]
