"""Mô hình Transformer hoàn chỉnh."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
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
        *,
        num_heads: int = 1,
        activation: str = "relu",
        scale_embedding: bool = False,
        interleaved_pe: bool = True,
        use_out_proj: bool = False,
        attention_dropout_p: float = 0.0,
        decoder_start_token_id: Optional[int] = None,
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
            num_heads: Số head của multi-head attention.
            activation: Hàm kích hoạt FFN (``relu``, ``gelu``, ``silu``).
            scale_embedding: Có nhân embedding với ``sqrt(input_dim)`` hay không.
            interleaved_pe: Bố cục sin/cos của positional encoding.
            use_out_proj: Có bật phép chiếu ``Wo`` trong attention hay không.
            attention_dropout_p: Xác suất dropout trên attention weights.
            decoder_start_token_id: Token bắt đầu decoder (mặc định None).
        """
        super().__init__()
        self.src_pad_id = src_pad_id
        self.tgt_pad_id = tgt_pad_id
        self.input_dim = input_dim
        self.tgt_vocab_size = tgt_vocab_size
        self.max_len = max_len
        self.decoder_start_token_id = decoder_start_token_id

        self.encoder = Encoder(
            input_dim,
            src_vocab_size,
            src_pad_id,
            attention_hidden_dim,
            ffn_hidden_dim,
            num_layers,
            dropout_p,
            max_len,
            num_heads=num_heads,
            activation=activation,
            scale_embedding=scale_embedding,
            interleaved_pe=interleaved_pe,
            use_out_proj=use_out_proj,
            attention_dropout_p=attention_dropout_p,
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
            num_heads=num_heads,
            activation=activation,
            scale_embedding=scale_embedding,
            interleaved_pe=interleaved_pe,
            use_out_proj=use_out_proj,
            attention_dropout_p=attention_dropout_p,
        )

        self.weight_linear_output = nn.Parameter(torch.empty(input_dim, tgt_vocab_size))
        self.bias_linear_output = nn.Parameter(torch.zeros(tgt_vocab_size))

        nn.init.xavier_uniform_(self.weight_linear_output)

    @classmethod
    def from_marian_dir(
        cls,
        model_dir: str | Path,
        device: str | torch.device = "cpu",
    ) -> "Transformers":
        """Khởi tạo ``Transformers`` tự viết và nạp trực tiếp trọng số từ ``config.json`` + ``model.safetensors``."""
        from safetensors.torch import load_file

        model_dir = Path(model_dir)
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        if cfg["encoder_layers"] != cfg["decoder_layers"]:
            raise ValueError("Chỉ hỗ trợ encoder_layers == decoder_layers.")
        if cfg["encoder_attention_heads"] != cfg["decoder_attention_heads"]:
            raise ValueError("Chỉ hỗ trợ encoder_attention_heads == decoder_attention_heads.")
        if cfg["encoder_ffn_dim"] != cfg["decoder_ffn_dim"]:
            raise ValueError("Chỉ hỗ trợ encoder_ffn_dim == decoder_ffn_dim.")

        vocab_size = int(cfg["vocab_size"])
        pad_id = int(cfg["pad_token_id"])
        model = cls(
            input_dim=int(cfg["d_model"]),
            attention_hidden_dim=int(cfg["d_model"]),
            ffn_hidden_dim=int(cfg["encoder_ffn_dim"]),
            num_layers=int(cfg["encoder_layers"]),
            dropout_p=float(cfg.get("dropout", 0.1)),
            tgt_vocab_size=vocab_size,
            max_len=int(cfg["max_position_embeddings"]),
            src_pad_id=pad_id,
            tgt_pad_id=pad_id,
            src_vocab_size=vocab_size,
            num_heads=int(cfg["encoder_attention_heads"]),
            activation=str(cfg.get("activation_function", "gelu")),
            scale_embedding=bool(cfg.get("scale_embedding", True)),
            interleaved_pe=False,
            use_out_proj=True,
            attention_dropout_p=float(cfg.get("attention_dropout", 0.0)),
            decoder_start_token_id=int(cfg.get("decoder_start_token_id", pad_id)),
        )

        sd = load_file(str(model_dir / "model.safetensors"))
        used_keys: set[str] = set()

        def take(key: str) -> Tensor:
            used_keys.add(key)
            return sd[key]

        def load_attn(module: nn.Module, prefix: str) -> None:
            module.Wq.copy_(take(f"{prefix}.q_proj.weight").T)
            module.bq.copy_(take(f"{prefix}.q_proj.bias"))
            module.Wk.copy_(take(f"{prefix}.k_proj.weight").T)
            module.bk.copy_(take(f"{prefix}.k_proj.bias"))
            module.Wv.copy_(take(f"{prefix}.v_proj.weight").T)
            module.bv.copy_(take(f"{prefix}.v_proj.bias"))
            module.Wo.copy_(take(f"{prefix}.out_proj.weight").T)
            module.bo.copy_(take(f"{prefix}.out_proj.bias"))

        def load_ln(module: nn.LayerNorm, prefix: str) -> None:
            module.weight.copy_(take(f"{prefix}.weight"))
            module.bias.copy_(take(f"{prefix}.bias"))

        def load_ffn(module: nn.Module, prefix: str) -> None:
            module.weight_up.copy_(take(f"{prefix}.fc1.weight").T)
            module.bias_up.copy_(take(f"{prefix}.fc1.bias"))
            module.weight_down.copy_(take(f"{prefix}.fc2.weight").T)
            module.bias_down.copy_(take(f"{prefix}.fc2.bias"))

        with torch.no_grad():
            shared = take("model.shared.weight")
            model.encoder.embedding.weight.copy_(shared)
            model.decoder.embedding.weight.copy_(shared)
            model.weight_linear_output.copy_(shared.T)

            if "final_logits_bias" in sd:
                model.bias_linear_output.copy_(take("final_logits_bias").squeeze(0))
            else:
                model.bias_linear_output.zero_()

            for i, layer in enumerate(model.encoder.layers):
                p = f"model.encoder.layers.{i}"
                load_attn(layer["self_attention"], f"{p}.self_attn")
                load_ln(layer["attention_norm"], f"{p}.self_attn_layer_norm")
                load_ffn(layer["ffn"], p)
                load_ln(layer["ffn_norm"], f"{p}.final_layer_norm")

            for i, layer in enumerate(model.decoder.layers):
                p = f"model.decoder.layers.{i}"
                load_attn(layer["self_attention"], f"{p}.self_attn")
                load_ln(layer["self_attention_norm"], f"{p}.self_attn_layer_norm")
                load_attn(layer["cross_attention"], f"{p}.encoder_attn")
                load_ln(layer["cross_attention_norm"], f"{p}.encoder_attn_layer_norm")
                load_ffn(layer["ffn"], p)
                load_ln(layer["ffn_norm"], f"{p}.final_layer_norm")

        ignorable_aliases = {
            "model.encoder.embed_tokens.weight",
            "model.decoder.embed_tokens.weight",
            "model.encoder.embed_positions.weight",
            "model.decoder.embed_positions.weight",
            "lm_head.weight",
        }
        unused = set(sd.keys()) - used_keys - ignorable_aliases
        if unused:
            raise ValueError(f"Có tensor chưa được ánh xạ từ safetensors: {sorted(unused)}")

        return model.to(device).eval()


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
        return_cross_attn: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Chạy riêng nhánh decoder dựa trên output encoder."""
        return self.decoder(
            target_tokens=target_tokens,
            encoder_outputs=encoder_outputs,
            tgt_mask=tgt_mask,
            src_mask=src_mask,
            return_cross_attn=return_cross_attn,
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
    def _beam_search(
        self,
        encoder_outputs: Tensor,
        src_mask: Tensor,
        bos_id: int,
        eos_id: int,
        max_len: int,
        num_beams: int,
        length_penalty: float,
    ) -> Tensor:
        """Beam search tự cài theo batch (không dùng thư viện transformers)."""
        batch_size = encoder_outputs.size(0)
        device = encoder_outputs.device
        vocab_size = self.tgt_vocab_size

        # Nhân bản encoder_outputs và src_mask theo num_beams
        enc_expanded = encoder_outputs.unsqueeze(1).expand(-1, num_beams, -1, -1).reshape(
            batch_size * num_beams, encoder_outputs.size(1), encoder_outputs.size(2)
        )
        mask_expanded = src_mask.unsqueeze(1).expand(-1, num_beams, -1).reshape(
            batch_size * num_beams, src_mask.size(1)
        )

        sequences = torch.full(
            (batch_size, num_beams, 1),
            fill_value=bos_id,
            dtype=torch.long,
            device=device,
        )
        beam_scores = torch.full(
            (batch_size, num_beams),
            fill_value=float("-inf"),
            dtype=torch.float32,
            device=device,
        )
        beam_scores[:, 0] = 0.0

        finished_hyps: list[list[tuple[float, Tensor]]] = [[] for _ in range(batch_size)]
        done = [False] * batch_size

        for step in range(1, max_len):
            flat_seqs = sequences.view(batch_size * num_beams, step)
            # Không truyền tgt_mask để tránh che bos_id khi bos_id == tgt_pad_id (Marian)
            dec_out = self.decode(
                target_tokens=flat_seqs,
                encoder_outputs=enc_expanded,
                tgt_mask=None,
                src_mask=mask_expanded,
            )
            logits = dec_out[:, -1, :] @ self.weight_linear_output + self.bias_linear_output
            log_probs = F.log_softmax(logits.float(), dim=-1).view(batch_size, num_beams, vocab_size)

            next_scores = beam_scores.unsqueeze(-1) + log_probs  # (B, K, V)
            # Ở bước đầu chỉ beam 0 hoạt động nên lấy top ứng viên từ beam 0
            if step == 1:
                next_scores = next_scores[:, 0, :]  # (B, V)
            else:
                next_scores = next_scores.view(batch_size, num_beams * vocab_size)

            top_k = min(2 * num_beams, next_scores.size(-1))
            cand_scores, cand_indices = torch.topk(next_scores, k=top_k, dim=-1)

            next_sequences = torch.full(
                (batch_size, num_beams, step + 1),
                fill_value=self.tgt_pad_id,
                dtype=torch.long,
                device=device,
            )
            next_beam_scores = torch.full(
                (batch_size, num_beams),
                fill_value=float("-inf"),
                dtype=torch.float32,
                device=device,
            )

            for b in range(batch_size):
                if done[b]:
                    next_sequences[b, :, :step] = sequences[b]
                    next_beam_scores[b] = beam_scores[b]
                    continue

                active_idx = 0
                for score_t, idx_t in zip(cand_scores[b], cand_indices[b]):
                    score = float(score_t.item())
                    idx = int(idx_t.item())
                    beam_id = 0 if step == 1 else (idx // vocab_size)
                    token_id = idx % vocab_size

                    prev_seq = sequences[b, beam_id]
                    new_seq = torch.cat(
                        (prev_seq, torch.tensor([token_id], dtype=torch.long, device=device))
                    )
                    if token_id == eos_id:
                        penalized = score / ((step + 1) ** length_penalty)
                        finished_hyps[b].append((penalized, new_seq))
                    else:
                        if active_idx < num_beams:
                            next_sequences[b, active_idx] = new_seq
                            next_beam_scores[b, active_idx] = score
                            active_idx += 1
                    if active_idx >= num_beams and len(finished_hyps[b]) >= num_beams:
                        break

                if len(finished_hyps[b]) >= num_beams:
                    finished_hyps[b].sort(key=lambda item: item[0], reverse=True)
                    finished_hyps[b] = finished_hyps[b][:num_beams]
                    worst_finished = finished_hyps[b][-1][0]
                    best_active = float(next_beam_scores[b, 0].item())
                    if best_active / ((step + 1) ** length_penalty) <= worst_finished:
                        done[b] = True

            sequences = next_sequences
            beam_scores = next_beam_scores
            if all(done):
                break

        # Chọn giả thuyết tốt nhất cho từng câu trong batch
        best_seqs: list[Tensor] = []
        for b in range(batch_size):
            if finished_hyps[b]:
                finished_hyps[b].sort(key=lambda item: item[0], reverse=True)
                best_seqs.append(finished_hyps[b][0][1])
            else:
                best_seqs.append(sequences[b, 0])

        out_len = max(seq.size(0) for seq in best_seqs)
        result = torch.full(
            (batch_size, out_len),
            fill_value=self.tgt_pad_id,
            dtype=torch.long,
            device=device,
        )
        for b, seq in enumerate(best_seqs):
            result[b, : seq.size(0)] = seq
        return result

    @torch.no_grad()
    def generate(
        self,
        src_tokens: Tensor,
        bos_id: int,
        eos_id: int,
        max_len: int = 128,
        *,
        num_beams: int = 1,
        length_penalty: float = 1.0,
    ) -> Tensor:
        """Sinh target tự hồi quy từ source token IDs (hỗ trợ greedy và beam search).

        Trả về tensor ``(batch_size, generated_length)`` có chứa ``bos_id``.
        ``max_len`` tính cả token bắt đầu.
        """
        if max_len < 1:
            raise ValueError("max_len phải lớn hơn hoặc bằng 1")
        if num_beams < 1:
            raise ValueError("num_beams phải lớn hơn hoặc bằng 1")
        effective_max_len = min(max_len, self.max_len)

        was_training = self.training
        self.eval()
        try:
            if src_tokens.ndim != 2:
                src_tokens = src_tokens[None, :]
            if src_tokens.size(1) > self.max_len:
                src_tokens = src_tokens[:, : self.max_len]

            src_mask = self.make_src_mask(src_tokens)
            encoder_outputs = self.encode(
                source_tokens=src_tokens,
                src_mask=src_mask,
            )

            if num_beams > 1:
                return self._beam_search(
                    encoder_outputs=encoder_outputs,
                    src_mask=src_mask,
                    bos_id=bos_id,
                    eos_id=eos_id,
                    max_len=effective_max_len,
                    num_beams=num_beams,
                    length_penalty=length_penalty,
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

            for _ in range(effective_max_len - 1):
                # Không truyền tgt_mask khi sinh để tránh che bos_id nếu bos_id == tgt_pad_id
                decoder_outputs = self.decode(
                    target_tokens=generated_ids,
                    encoder_outputs=encoder_outputs,
                    tgt_mask=None,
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
