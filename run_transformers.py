from pathlib import Path
from scripts.train import main as train_main

def main() :
    IWSLT_PATH = Path("data/processed/IWSLT")
    PHOMT_PATH = Path("data/processed/PhoMT")

    train_main(
        train_data_dir=IWSLT_PATH,
        val_data_dir=IWSLT_PATH,
        epochs=10,
        patience=10,
        samples=100_000,
        batch_size=16,
        resample_every=0,
        batches_per_epoch=256,
        full_data=True,
        output_dir=Path("checkpoints/transformer-smoke"),
        resume_checkpoint=None,
    )



if __name__ == "__main__" :
    main()