import torch
from utils import save_experiment, save_checkpoint
from model import ViTForClassfication


class Trainer:
    """
    The simple trainer.
    """

    def __init__(self,
        model: ViTForClassfication,
        config: dict,
        optimizer,
        loss_fn,
        exp_name,
        device,
        scheduler=None
    ):
        self.model = model.to(device)
        self.config = config
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.exp_name = exp_name
        self.device = device
        self.scheduler = scheduler

    def train(self, train_loader, test_loader, epochs, early_stop_threshold=None, save_model_every_n_epochs=0):
        """
        Train the model for the specified number of epochs.
        """
        # Keep track of the losses and accuracies
        train_losses, test_losses, accuracies = [], [], []

        # Train the model
        for i in range(epochs):
            train_loss = self.train_epoch(train_loader)

            if self.scheduler:
                self.scheduler.step()

            accuracy, test_loss = self.evaluate(test_loader)
            train_losses.append(train_loss)
            test_losses.append(test_loss)
            accuracies.append(accuracy)

            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"Epoch: {i+1}, LR: {current_lr:.6f}, Train loss: {train_loss:.4f}, Test loss: {test_loss:.4f}, Accuracy: {accuracy:.4f}")
            if save_model_every_n_epochs > 0 and (i+1) % save_model_every_n_epochs == 0 and i+1 != epochs:

                print('\tSave checkpoint at epoch', i+1)
                save_checkpoint(self.exp_name, self.model, i+1)

            if early_stop_threshold and accuracy >= early_stop_threshold:
                break

        # Save the experiment
        save_experiment(self.exp_name, self.config, self.model, train_losses, test_losses, accuracies)

    def train_epoch(self, train_loader):
        """
        Train the model for one epoch.
        """
        self.model.train()
        total_loss = 0
        for batch in train_loader:
            # Move the batch to the device
            batch = [t.to(self.device) for t in batch]
            images, labels = batch

            # Zero the gradients
            self.optimizer.zero_grad()

            # Calculate the loss
            loss = self.loss_fn(self.model(images)[0], labels)

            # Backpropagate the loss
            loss.backward()

            # Clip gradients to max norm of 1.0
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

            # Update the model's parameters
            self.optimizer.step()
            total_loss += loss.item() * len(images)
        return total_loss / len(train_loader.dataset)

    @torch.no_grad()
    def evaluate(self, test_loader):
        self.model.eval()

        total_loss = 0
        correct = 0

        with torch.no_grad():
            for batch in test_loader:
                # Move the batch to the device
                batch = [t.to(self.device) for t in batch]
                images, labels = batch

                # Get predictions
                logits, _ = self.model(images)

                # Calculate the loss
                loss = self.loss_fn(logits, labels)
                total_loss += loss.item() * len(images)

                # Calculate the accuracy
                predictions = torch.argmax(logits, dim=1)
                correct += torch.sum(predictions == labels).item()
        accuracy = correct / len(test_loader.dataset)
        avg_loss = total_loss / len(test_loader.dataset)
        return accuracy, avg_loss