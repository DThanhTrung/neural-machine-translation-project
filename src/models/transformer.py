"""Mô hình Transformer hoàn chỉnh."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Optional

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
            attention_dropout_p=attention_dropout_p,
        )

        self.output_proj = nn.Linear(input_dim, tgt_vocab_size)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    @staticmethod
    def _convert_legacy_state_dict(
        state_dict: Mapping[str, Any],
    ) -> Mapping[str, Any]:
        """Chuyển đổi state_dict viết tay cũ (Wq/Wk/Wv/weight_linear_output) sang MultiHeadAttention/nn.Linear."""
        has_legacy_keys = "weight_linear_output" in state_dict or any(
            key.endswith(".Wq") for key in state_dict
        )
        if not has_legacy_keys:
            return state_dict

        converted: dict[str, Any] = dict(state_dict)

        if "weight_linear_output" in converted:
            converted["output_proj.weight"] = converted.pop("weight_linear_output").T.contiguous()
        if "bias_linear_output" in converted:
            converted["output_proj.bias"] = converted.pop("bias_linear_output")

        legacy_attn_prefixes = [
            key[: -len(".Wq")] for key in list(converted) if key.endswith(".Wq")
        ]
        for prefix in legacy_attn_prefixes:
            wq = converted.pop(f"{prefix}.Wq")
            bq = converted.pop(f"{prefix}.bq")
            wk = converted.pop(f"{prefix}.Wk")
            bk = converted.pop(f"{prefix}.bk")
            wv = converted.pop(f"{prefix}.Wv")
            bv = converted.pop(f"{prefix}.bv")

            converted[f"{prefix}.mha.in_proj_weight"] = torch.cat(
                (wq.T, wk.T, wv.T), dim=0
            ).contiguous()
            converted[f"{prefix}.mha.in_proj_bias"] = torch.cat(
                (bq, bk, bv), dim=0
            ).contiguous()

            wo_key = f"{prefix}.Wo"
            bo_key = f"{prefix}.bo"
            if wo_key in converted:
                converted[f"{prefix}.mha.out_proj.weight"] = converted.pop(wo_key).T.contiguous()
                converted[f"{prefix}.mha.out_proj.bias"] = converted.pop(bo_key)
            else:
                embed_dim = wq.shape[0]
                converted[f"{prefix}.mha.out_proj.weight"] = torch.eye(
                    embed_dim, dtype=wq.dtype, device=wq.device
                )
                converted[f"{prefix}.mha.out_proj.bias"] = torch.zeros(
                    embed_dim, dtype=bq.dtype, device=bq.device
                )

        return converted

    def load_state_dict(
        self,
        state_dict: Mapping[str, Any],
        strict: bool = True,
        assign: bool = False,
    ):
        """Nạp state_dict, tự động ánh xạ nếu là checkpoint viết tay cũ."""
        state_dict = self._convert_legacy_state_dict(state_dict)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)

    @classmethod
    def from_marian_dir(
        cls,
        model_dir: str | Path,
        device: str | torch.device = "cpu",
    ) -> "Transformers":
        """Khởi tạo ``Transformers`` và nạp trực tiếp trọng số Marian từ ``config.json`` + ``model.safetensors``."""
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
            attention_dropout_p=float(cfg.get("attention_dropout", 0.0)),
            decoder_start_token_id=int(cfg.get("decoder_start_token_id", pad_id)),
        )

        sd = load_file(str(model_dir / "model.safetensors"))
        used_keys: set[str] = set()

        def take(key: str) -> Tensor:
            used_keys.add(key)
            return sd[key]

        def load_attn(module: nn.Module, prefix: str) -> None:
            in_proj_weight = torch.cat(
                (
                    take(f"{prefix}.q_proj.weight"),
                    take(f"{prefix}.k_proj.weight"),
                    take(f"{prefix}.v_proj.weight"),
                ),
                dim=0,
            )
            in_proj_bias = torch.cat(
                (
                    take(f"{prefix}.q_proj.bias"),
                    take(f"{prefix}.k_proj.bias"),
                    take(f"{prefix}.v_proj.bias"),
                ),
                dim=0,
            )
            module.mha.in_proj_weight.copy_(in_proj_weight)
            module.mha.in_proj_bias.copy_(in_proj_bias)
            module.mha.out_proj.weight.copy_(take(f"{prefix}.out_proj.weight"))
            module.mha.out_proj.bias.copy_(take(f"{prefix}.out_proj.bias"))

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
            model.output_proj.weight.copy_(shared)

            if "final_logits_bias" in sd:
                model.output_proj.bias.copy_(take("final_logits_bias").squeeze(0))
            else:
                model.output_proj.bias.zero_()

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
        return self.src_pad_id == source_tokens

    def make_tgt_mask(self, target_tokens: Tensor) -> Tensor:
        """Tạo mask padding cho token target."""
        return self.tgt_pad_id == target_tokens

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
            src_mask=src_mask,
        )
        decoder_output = self.decode(
            target_tokens=target_tokens,
            encoder_outputs=encoder_output,
            tgt_mask=tgt_mask,
            src_mask=src_mask,
        )
        return self.output_proj(decoder_output)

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
        """Xếp hạng cả câu đã kết thúc và câu còn hoạt động trong cùng một beam."""
        batch = encoder_outputs.size(0)
        vocab = self.tgt_vocab_size
        width = min(num_beams, vocab - len({bos_id, self.tgt_pad_id} - {eos_id}))
        memory = encoder_outputs.repeat_interleave(width, dim=0)
        padding = src_mask.repeat_interleave(width, dim=0)
        sequences = torch.full((batch, width, 1), bos_id, dtype=torch.long, device=src_mask.device)
        scores = torch.full((batch, width), -torch.inf, device=src_mask.device)
        scores[:, 0] = 0.0
        lengths = torch.zeros_like(scores)
        finished = torch.zeros_like(scores, dtype=torch.bool)

        for _ in range(max_len - 1):
            decoded = self.decode(sequences.flatten(0, 1), memory, src_mask=padding)
            logits = self.output_proj(decoded[:, -1]).view(batch, width, vocab)
            for special in (bos_id, self.tgt_pad_id):
                if special != eos_id:
                    logits[:, :, special] = -torch.inf

            # Beam rộng 1 là greedy. Giữ nguyên điểm và độ dài sau EOS.
            lengths = lengths + (~finished)
            if width == 1:
                token = logits.argmax(-1).masked_fill(finished, self.tgt_pad_id)
            else:
                log_probs = F.log_softmax(logits.float(), dim=-1)
                log_probs.masked_fill_(finished.unsqueeze(-1), -torch.inf)
                log_probs[:, :, self.tgt_pad_id].masked_fill_(finished, 0.0)
                candidates = scores.unsqueeze(-1) + log_probs
                penalty = ((5.0 + lengths) / 6.0).pow(length_penalty)
                ranked = candidates / penalty.unsqueeze(-1)
                chosen = ranked.flatten(1).topk(width, dim=1).indices
                parent, token = chosen // vocab, chosen % vocab
                scores = candidates.flatten(1).gather(1, chosen)
                lengths = lengths.gather(1, parent)
                finished = finished.gather(1, parent)
                sequences = sequences.gather(1, parent.unsqueeze(-1).expand_as(sequences))

            sequences = torch.cat((sequences, token.unsqueeze(-1)), dim=-1)
            finished |= token.eq(eos_id)
            if finished.all():
                break

        # Các beam phụ có thể chạy lâu hơn câu được chọn.
        return sequences[:, 0, :1 + int(lengths[:, 0].max())]

    @torch.no_grad()
    def generate(
        self,
        src_tokens: Tensor,
        bos_id: int,
        eos_id: int,
        max_len: int = 128,
        *,
        num_beams: Optional[int] = None,
        k: int = 4,
        length_penalty: float = 0.6,
        return_attentions: bool = False,
    ) -> Tensor | tuple[Tensor, dict[str, Tensor]]:
        """Sinh target tự hồi quy từ source token IDs (hỗ trợ greedy, beam search và trả attention).

        Trả về tensor ``(batch_size, generated_length)`` có chứa ``bos_id``.
        ``num_beams`` (nếu truyền) được ưu tiên hơn ``k``. ``max_len`` tính cả token bắt đầu.
        """
        if max_len < 1:
            raise ValueError("max_len phải lớn hơn hoặc bằng 1")
        beam_count = k if num_beams is None else num_beams
        if not isinstance(beam_count, int) or isinstance(beam_count, bool) or beam_count < 1:
            raise ValueError("num_beams / k phải là số nguyên dương")
        if length_penalty < 0:
            raise ValueError("length_penalty không được âm")

        effective_max_len = min(max_len, self.max_len)

        was_training = self.training
        self.eval()
        try:
            if src_tokens.ndim != 2:
                src_tokens = src_tokens[None, :]
            if src_tokens.size(1) > self.max_len:
                src_tokens = src_tokens[:, : self.max_len]

            src_mask = self.make_src_mask(src_tokens)
            encoder_result = self.encode(
                source_tokens=src_tokens,
                src_mask=src_mask,
                return_attention=return_attentions,
            )

            if return_attentions:
                encoder_outputs, source_attention = encoder_result
            else:
                encoder_outputs = encoder_result
            ids = self._beam_search(
                encoder_outputs, src_mask, bos_id, eos_id, effective_max_len, beam_count, length_penalty
            )
            if not return_attentions:
                return ids

            # Tính attention một lần trên đúng chuỗi đã chọn, không tính hàng sau EOS.
            if ids.size(1) == 1:
                target_attention = encoder_outputs.new_zeros(ids.size(0), 0, 0)
                cross_attention = encoder_outputs.new_zeros(ids.size(0), 0, src_tokens.size(1))
            else:
                _, target_attention, cross_attention = self.decode(
                    ids[:, :-1], encoder_outputs, src_mask=src_mask, return_attention=True
                )
                after_eos = F.pad(ids[:, 1:-1].eq(eos_id).cumsum(1), (1, 0)).bool().unsqueeze(-1)
                target_attention.masked_fill_(after_eos, 0)
                cross_attention.masked_fill_(after_eos, 0)
            return ids, {
                "source_self_attention": source_attention,
                "target_self_attention": target_attention,
                "cross_attention": cross_attention,
            }
        finally:
            self.train(was_training)


__all__ = ["Transformers"]
