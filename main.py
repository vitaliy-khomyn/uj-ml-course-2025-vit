import torch
import os

from torch import nn, optim
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from model import ViTForClassfication
from trainer import Trainer
from prepare_data import prepare_data
from utils import save_experiment, load_experiment, save_checkpoint


def train(experiment_name: str, dataset: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_config = {
        "exp_name": experiment_name,
        "batch_size": 128,
        "epochs": 100,
        "lr": 1e-2,
        "early_stop_threshold": 0.9900,
        "save_model_every_n_epochs": 10,
    }

    train_loader, test_loader, meta = prepare_data(
        dataset_name=dataset,
        batch_size=train_config["batch_size"]
    )
    model_config = {
        "patch_size": 4,  # Input image size: 32x32 -> 8x8 patches
        "hidden_size": 48,
        "num_hidden_layers": 4,
        "num_attention_heads": 4,
        "intermediate_size": 4 * 48, # 4 * hidden_size
        "hidden_dropout_prob": 0.0,
        "attention_probs_dropout_prob": 0.0,
        "initializer_range": 0.02,

        # DYNAMIC FIELDS FROM DATASET
        "image_size": meta['image_size'],
        "num_classes": meta['num_classes'],
        "num_channels": meta['num_channels'],

        "qkv_bias": True,
        "use_faster_attention": True,
    }

    # These are not hard constraints, but are used to prevent misconfigurations
    assert model_config["hidden_size"] % model_config["num_attention_heads"] == 0
    assert model_config['intermediate_size'] == 4 * model_config['hidden_size']
    assert model_config['image_size'] % model_config['patch_size'] == 0

    if not os.path.exists(f"experiments/{experiment_name}/model_final.pt"):

        # Create the model, optimizer, loss function and trainer
        model = ViTForClassfication(model_config)

        optimizer = optim.AdamW(model.parameters(), lr=train_config["lr"], weight_decay=1e-2)
        loss_fn = nn.CrossEntropyLoss()

        warmup_epochs = 5
        total_epochs = 100

        scheduler1 = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_epochs)
        scheduler2 = CosineAnnealingLR(optimizer, T_max=total_epochs - warmup_epochs)
        scheduler = SequentialLR(optimizer, schedulers=[scheduler1, scheduler2], milestones=[warmup_epochs])

        trainer = Trainer(model, model_config, optimizer, loss_fn, experiment_name, device=device, scheduler=scheduler)
        trainer.train(
            train_loader, test_loader,
            train_config["epochs"],
            train_config["early_stop_threshold"],
            train_config["save_model_every_n_epochs"]
        )
    else:
        pass


# noinspection DuplicatedCode
def train_more(experiment_name, dataset, additional_epochs,):
    """
    Continues training a saved ViT model for additional epochs.
    # Keep track of the losses and accuracies
        train_losses, test_losses, accuracies = [], [], []

        # Train the model
        for i in range(epochs):
            train_loss = self.train_epoch(train_loader)



            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"Epoch: {i+1}, LR: {current_lr:.6f}, Train loss: {train_loss:.4f}, Test loss: {test_loss:.4f}, Accuracy: {accuracy:.4f}")
            if save_model_every_n_epochs > 0 and (i+1) % save_model_every_n_epochs == 0 and i+1 != epochs:

                print('\tSave checkpoint at epoch', i+1)
                save_checkpoint(self.exp_name, self.model, i+1)

            if early_stop_threshold and accuracy >= early_stop_threshold:
                break

        # Save the experiment
        save_experiment(self.exp_name, self.config, self.model, train_losses, test_losses, accuracies)
    """

    v2_experiment_name = experiment_name + 'v2'
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_config = {
        "exp_name": experiment_name,
        "batch_size": 512,
        "epochs": 100,
        "lr": 0.005,
        "early_stop_threshold": 0.9900,
        "save_model_every_n_epochs": 10,
    }

    train_loader, test_loader, meta = prepare_data(
        dataset_name=dataset,
        batch_size=train_config["batch_size"]
    )

    print(f"Loading experiment: {experiment_name}")

    # 1. Load existing model and history
    # Note: We use ViTForClassfication as defined in your notebook
    config, model, train_losses, test_losses, accuracies = load_experiment(experiment_name, model_cls=ViTForClassfication)

    # 2. Setup components
    model = model.to(device)

    # Initialize a new optimizer (optimizer state is usually not saved in simple save_experiment implementations)
    # If you need to resume optimizer state, save_experiment/load_experiment needs modification.
    optimizer = optim.AdamW(model.parameters(), lr=train_config["lr"], weight_decay=1e-2)

    scheduler = CosineAnnealingLR(optimizer, T_max=train_config["epochs"])

    loss_fn = nn.CrossEntropyLoss()

    # Create a Trainer instance to reuse its train_epoch and evaluate methods
    trainer = Trainer(model, config, optimizer, loss_fn, experiment_name, device=device, scheduler=scheduler)

    print(f"Resuming training from epoch {len(train_losses)} for {additional_epochs} more epochs...")

    # 3. Custom Training Loop (to preserve and append to history)
    start_epoch = len(train_losses)

    for i in range(additional_epochs):
        current_epoch = start_epoch + i + 1

        # Train for one epoch
        train_loss = trainer.train_epoch(train_loader)

        if trainer.scheduler:
            trainer.scheduler.step()

        # Evaluate
        accuracy, test_loss = trainer.evaluate(test_loader)

        # Update history
        train_losses.append(train_loss)
        test_losses.append(test_loss)
        accuracies.append(accuracy)

        current_lr = trainer.optimizer.param_groups[0]['lr']
        print(
            f"Epoch: {current_epoch}, LR: {current_lr:.6f}, Train loss: {train_loss:.4f}, Test loss: {test_loss:.4f}, Accuracy: {accuracy:.4f}")
        if (
            train_config.get("save_model_every_n_epochs", 0) > 0 and
            current_epoch % train_config["save_model_every_n_epochs"] == 0 and
            i + 1 != additional_epochs
        ):
            print('\tSave checkpoint at epoch', current_epoch)
            save_checkpoint(v2_experiment_name, trainer.model, current_epoch)

        if train_config.get("early_stop_threshold", 0) > 0 and accuracy >= train_config.get("early_stop_threshold"):
            break

    # 4. Save the updated experiment
    # This overwrites the previous save with the new, longer history and updated weights
    save_experiment(v2_experiment_name, config, model, train_losses, test_losses, accuracies)
    print(f"Experiment '{v2_experiment_name}' updated and saved.")

    return model, train_losses, test_losses, accuracies


if __name__ == '__main__':
    # train('vit-cifar10-with-100-epochs-batch-128', 'CIFAR10')
    train_more('vit-cifar10-with-100-epochs-batch-128v3', 'CIFAR10', 100)
