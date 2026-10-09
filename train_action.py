import argparse

from training import ActionDataset, BehaviorCloningTrainer


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--action", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--start-weight")
    parser.add_argument("--device")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1.0e-4)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    trainer = BehaviorCloningTrainer(
        arguments.action,
        device=arguments.device,
    )
    dataset = ActionDataset.load(
        arguments.dataset,
        trainer.binding["observation_dim"],
    )
    result = trainer.train(
        dataset,
        arguments.output,
        start_weight=arguments.start_weight,
        epochs=arguments.epochs,
        batch_size=arguments.batch_size,
        learning_rate=arguments.learning_rate,
        overwrite=arguments.overwrite,
    )
    print(
        f"Saved {result.action_name} weights to {result.output_path}; "
        f"samples={result.samples}, epochs={result.epochs}, "
        f"loss={result.final_loss:.8f}"
    )


if __name__ == "__main__":
    main()

