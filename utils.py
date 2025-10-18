import torch
import torch.nn as nn
import torch.optim as optim
import os
import yaml
import pandas as pd
from pytorch_lightning.loggers.logger import Logger
from pytorch_lightning.utilities import rank_zero_only


class DiceLoss(nn.Module):
    def __init__(self, smooth=1):
        super(DiceLoss, self).__init__()
        self.smooth = smooth

    def forward(self, inputs, targets):
        smooth = 1.0  # Smoothing factor to prevent division by zero
        intersection = torch.sum(inputs * targets)
        union = torch.sum(inputs) + torch.sum(targets)
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)
        return 1.0 - dice


class CombinedLoss(nn.Module):
    def __init__(self, gamma=0.85, weight_dice=0.25, dice_step=5):
        super(CombinedLoss, self).__init__()
        self.criterion_BCE = nn.BCEWithLogitsLoss()
        self.criterion_Dice = DiceLoss()
        self.gamma = gamma
        self.weight_dice = weight_dice
        self.dice_step = dice_step

    def get_optimizer_and_scheduler(self, model_parameters):
        optimizer = optim.Adam(model_parameters)
        scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=self.gamma)
        return optimizer, scheduler

    def forward(self, outputs, targets):
        loss_BCE = self.criterion_BCE(outputs, targets)
        loss_Dice = self.criterion_Dice(outputs, targets)
        loss_comb = loss_Dice * self.weight_dice + loss_BCE * (1 - self.weight_dice)

        return loss_comb


def dice_loss(pred, target, smooth=1.):
    pred = pred.contiguous()
    target = target.contiguous()

    intersection = (pred * target).sum(dim=2).sum(dim=2)

    loss = (1 - ((2. * intersection + smooth) / (pred.sum(dim=2).sum(dim=2) + target.sum(dim=2).sum(dim=2) + smooth)))

    return loss.mean()


def combined_loss_modified(pred, target, bce_weight=0.5):

    bce = nn.functional.binary_cross_entropy_with_logits(pred, target)

    pred = nn.functional.sigmoid(pred)
    dice = dice_loss(pred, target)

    print(f'BCE loss {bce:.4f}  DICE loss {dice:4f}')

    loss = bce * bce_weight + dice * (1 - bce_weight)

    return loss


class MyLogger(Logger):
    def __init__(self):
        super().__init__()

        # Get (previous) latest version
        if os.path.isdir(self.name):  # If the path /name/ exists...
            prev_versions = os.listdir(self.name)
            if len(prev_versions) == 0:
                self.latest_version = None
            else:
                prev_versions = [int(x) for x in prev_versions]
                self.latest_version = max(prev_versions)
        else:  # If the path /name/ does not exist
            os.mkdir(self.name)
            self.latest_version = None

        os.mkdir(os.path.join(self.name, self.version))

        headers = [
            'step',
            'epoch',
            'train_loss',
            'val_loss',
            'max_deviation'
        ]

        # Create an empty DataFrame with the specified headers
        self.df = pd.DataFrame(columns=headers)

    @property
    def name(self):
        return 'roof_logs'

    @property
    def version(self):
        if self.latest_version is None:
            return str(0)
        else:
            return str(self.latest_version + 1)

    @rank_zero_only
    def log_hyperparams(self, params):
        # params is an argparse.Namespace
        yaml_path = os.path.join(self.name, self.version, 'hparams.yaml')

        with open(yaml_path, 'w+') as hparams_file:
            yaml.dump(params, hparams_file, default_flow_style=False)
        pass

    @rank_zero_only
    def log_metrics(self, metrics, step):
        # metrics is a dictionary of metric names and values

        # Create a new row (a dictionary where keys are column names)
        new_row = {
            'step': step,
            'epoch': metrics.get('epoch', None),  # Access 'epoch' from metrics if available
            'train_loss': metrics.get('train_loss', None),  # Access 'train_loss' from metrics if available
            'val_loss': metrics.get('val_loss', None),  # Access 'val_loss' from metrics if available
            'max_deviation': metrics.get('deviation', None)  # Access 'deviation' from metrics if available
        }

        # Add the new row to the DataFrame
        self.df = pd.concat([self.df, pd.DataFrame([new_row])], ignore_index=True)

        # Write the updated DataFrame back to the CSV file
        csv_path = os.path.join(self.name, self.version, 'metrics.csv')
        self.df.to_csv(csv_path, index=False)

    @rank_zero_only
    def save(self):
        # Optional. Any code necessary to save logger data goes here
        pass

    @rank_zero_only
    def finalize(self, status):
        # Optional. Any code that needs to be run after training
        # finishes goes here
        pass
