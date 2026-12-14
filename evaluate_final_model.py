from __future__ import annotations

import random
import re
from itertools import zip_longest
from pathlib import Path

import torch
import matplotlib.pyplot as plt
from safetensors.torch import load_file

from src.data import TokenizerStorage, create_dataloader
from src.evaluation import calculate_bleu
from src.models import Transformers

# Thư mục phải chứa model.safetensors, source.json và target.json.
# Ví dụ này dùng checkpoint có sẵn trong workspace.
MODEL_DIR = Path("checkpoints/checkpoint_200_epochs")

# Chọn đúng tập dữ liệu mà model được huấn luyện trên.
DATA_DIR = Path("data/processed/IWSLT")
BATCH_SIZE = 16
MAX_GENERATION_LEN = 128
RANDOM_SAMPLE_COUNT = 3
RANDOM_SEED = 42

# Có thể thêm câu tiếng Anh đã được chuẩn hóa giống dữ liệu train.
# Để [] nếu chỉ muốn xem các câu được lấy ngẫu nhiên từ test set.
EXTRA_SENTENCES: list[str] = [
    "I went to my friend's house yesterday",
    "My house locates on the Earth",
    "Yesterday you told me about the blue blue sky, and all that I can see just another lemon tree."
]


def read_test_pairs(source_path: Path, target_path: Path) -> list[tuple[str, str]]:
    """Đọc các cặp câu test và kiểm tra hai file còn cùng số dòng."""
    pairs = []

    with (
        source_path.open(encoding="utf-8-sig") as source_file,
        target_path.open(encoding="utf-8-sig") as target_file,
    ):
        for line_number, (source, target) in enumerate(
            zip_longest(source_file, target_file),
            start=1,
        ):
            if source is None or target is None:
                raise ValueError(
                    f"Hai file test lệch số dòng tại dòng {line_number}."
                )

            source = source.strip()
            target = target.strip()

            if source and target:
                pairs.append((source, target))

    if not pairs:
        raise ValueError("Không tìm thấy cặp câu test hợp lệ.")

    return pairs


def infer_num_layers(state_dict: dict[str, torch.Tensor]) -> int:
    """Đếm số layer từ tên tham số để khớp với kiến trúc trong checkpoint."""
    layer_pattern = re.compile(r"^(encoder|decoder)\.layers\.(\d+)\.")

    layer_indices = {"encoder": set(), "decoder": set()}

    for parameter_name in state_dict:
        match = layer_pattern.match(parameter_name)
        if match:
            component, layer_index = match.groups()
            layer_indices[component].add(int(layer_index))

    encoder_layers = sorted(layer_indices["encoder"])
    decoder_layers = sorted(layer_indices["decoder"])

    if not encoder_layers or encoder_layers != decoder_layers:
        raise ValueError(
            "Không xác định được số layer encoder/decoder từ model.safetensors."
        )

    expected_indices = list(range(len(encoder_layers)))
    if encoder_layers != expected_indices:
        raise ValueError(f"Chỉ số layer trong checkpoint không liên tục: {encoder_layers}")

    return len(encoder_layers)


def translate_sentence(
    model: Transformers,
    sentence: str,
    source_tokenizer,
    target_tokenizer,
    device: torch.device,
    *,
    return_attentions: bool = False,
) -> str | tuple[str, dict[str, torch.Tensor], list[str], list[str]]:
    """Tokenize câu tiếng Anh, sinh câu tiếng Việt và giải mã kết quả."""
    source_ids = source_tokenizer.encode(sentence)

    if not source_ids:
        return ""

    source_tensor = torch.tensor(
        source_ids,
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)

    with torch.inference_mode():
        generation_result = model.generate(
            source_tensor,
            bos_id=target_tokenizer.bos_id,
            eos_id=target_tokenizer.eos_id,
            max_len=MAX_GENERATION_LEN,
            return_attentions=return_attentions,
        )

    if return_attentions:
        prediction_ids, attentions = generation_result
        predicted_tokens = []
        for token_id in prediction_ids[0, 1:].tolist():
            token = target_tokenizer.vocabulary.id_to_token(token_id)
            predicted_tokens.append(token)
            if token_id == target_tokenizer.eos_id:
                break
        return (
            target_tokenizer.decode(prediction_ids[0]),
            attentions,
            source_tokenizer.tokenize(sentence),
            predicted_tokens,
        )

    prediction_ids = generation_result
    return target_tokenizer.decode(prediction_ids[0])


def visualize_generation_attentions(
    source_tokens: list[str],
    predicted_tokens: list[str],
    attentions: dict[str, torch.Tensor],
) -> None:
    """Chỉ vẽ ma trận cross-attention của decoder ở tầng cuối."""
    cross = attentions["cross_attention"][0].detach().cpu().numpy()
    source_length = cross.shape[1]
    target_length = min(len(predicted_tokens), cross.shape[0])
    source_tokens = source_tokens[:source_length]
    predicted_tokens = predicted_tokens[:target_length]
    cross = cross[:target_length, :source_length]

    figure, axis = plt.subplots(figsize=(10, 7))
    image = axis.imshow(cross, aspect="auto", cmap="viridis")
    axis.set(
        title="Decoder → Encoder: cross-attention tầng cuối",
        xlabel="Token nguồn được chú ý",
        ylabel="Token đích truy vấn",
        xticks=range(len(source_tokens)),
        yticks=range(len(predicted_tokens)),
        xticklabels=source_tokens,
        yticklabels=predicted_tokens,
    )
    axis.tick_params(axis="x", labelrotation=60)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    figure.tight_layout()
    plt.show()


def main() -> None:
    model_path = MODEL_DIR / "model.safetensors"
    source_tokenizer_path = MODEL_DIR / "source.json"
    target_tokenizer_path = MODEL_DIR / "target.json"

    for path in (model_path, source_tokenizer_path, target_tokenizer_path):
        if not path.is_file():
            raise FileNotFoundError(f"Không tìm thấy file cần thiết: {path}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Thiết bị: {device}")

    source_tokenizer = TokenizerStorage.load(source_tokenizer_path)
    target_tokenizer = TokenizerStorage.load(target_tokenizer_path)

    # 3. Load trọng số và lấy số layer trực tiếp từ checkpoint.
    state_dict = load_file(str(model_path))
    num_layers = infer_num_layers(state_dict)

    # Các tham số kiến trúc còn lại phải giống lúc huấn luyện.
    model = Transformers(
        input_dim=64,
        attention_hidden_dim=64,
        ffn_hidden_dim=128,
        num_layers=num_layers,
        dropout_p=0.1,
        tgt_vocab_size=target_tokenizer.vocab_size,
        max_len=1024,
        src_pad_id=source_tokenizer.pad_id,
        tgt_pad_id=target_tokenizer.pad_id,
        src_vocab_size=source_tokenizer.vocab_size,
    )

    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()

    print(f"Đã load model: {model_path}")
    print(f"Số layer encoder/decoder: {num_layers}")
    print(f"Vocabulary EN: {source_tokenizer.vocab_size}")
    print(f"Vocabulary VI: {target_tokenizer.vocab_size}")

    # 4. Tạo DataLoader từ tập test bằng tokenizer đã load ở bước trên.
    test_source_path = DATA_DIR / "test/test.en.txt"
    test_target_path = DATA_DIR / "test/test.vi.txt"

    test_loader = create_dataloader(
        test_source_path,
        test_target_path,
        source_tokenizer,
        target_tokenizer,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    # 5. Dịch toàn bộ test set và tính BLEU.
    predictions: list[list[str]] = []
    references: list[list[str]] = []

    with torch.inference_mode():
        for source_batch, target_batch in test_loader:
            source_batch = source_batch.to(device)

            prediction_batch = model.generate(
                source_batch,
                bos_id=target_tokenizer.bos_id,
                eos_id=target_tokenizer.eos_id,
                max_len=MAX_GENERATION_LEN,
            )

            for prediction_ids, reference_ids in zip(
                prediction_batch,
                target_batch,
            ):
                predictions.append(
                    target_tokenizer.decode_tokens(prediction_ids)
                )
                references.append(
                    target_tokenizer.decode_tokens(reference_ids)
                )

    bleu = calculate_bleu(predictions, references)

    print()
    print(f"Số câu test: {len(predictions)}")
    print(f"Test BLEU: {bleu * 100:.2f}")

    # 6. Lấy một số cặp câu ngẫu nhiên trong test set để xem bản dịch.
    test_pairs = read_test_pairs(test_source_path, test_target_path)
    rng = random.Random()
    random_pairs = rng.sample(
        test_pairs,
        k=min(RANDOM_SAMPLE_COUNT, len(test_pairs)),
    )

    print()
    print("Một số câu lấy ngẫu nhiên từ test set:")

    for index, (english, reference_vietnamese) in enumerate(random_pairs, start=1):
        (
            prediction_vietnamese,
            attentions,
            source_tokens,
            predicted_tokens,
        ) = translate_sentence(
            model,
            english,
            source_tokenizer,
            target_tokenizer,
            device,
            return_attentions=True,
        )

        print(f"\n[{index}] EN:   {english}")
        print(f"    VI thật: {reference_vietnamese}")
        print(f"    VI dịch: {prediction_vietnamese}")

        visualize_generation_attentions(
            source_tokens,
            predicted_tokens,
            attentions,
        )

    # 7. Dịch thêm các câu tiếng Anh tự nhập, nếu có.
    if EXTRA_SENTENCES:
        print()
        print("Dịch câu tự nhập:")

        for index, sentence in enumerate(EXTRA_SENTENCES, start=1):
            (
                translation,
                attentions,
                source_tokens,
                predicted_tokens,
            ) = translate_sentence(
                model,
                sentence,
                source_tokenizer,
                target_tokenizer,
                device,
                return_attentions=True,
            )
            print(f"\nEN: {sentence}")
            print(f"VI: {translation}")

            visualize_generation_attentions(
                source_tokens,
                predicted_tokens,
                attentions,
            )


if __name__ == "__main__":
    main()