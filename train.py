from dataset import RoofDataset
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from model import UNet
from torch.nn import BCEWithLogitsLoss
from utils import CombinedLoss, combined_loss_modified
from torch.optim import Adam
import torch
from utils import MyLogger


def train_model(hyper_params: dict):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    logger = MyLogger()
    logger.log_hyperparams(hyper_params)

    batch_size = hyper_params["batch_size"]
    num_epochs = hyper_params["num_epochs"]
    loss_rate = hyper_params["loss_rate"]
    bce_weight = hyper_params["bce_weight"]


    # transform = tv_trans.Compose([
    #     tv_trans.ToTensor(),
    #     tv_trans.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])
    # ])

    if hyper_params["greyscale_probability"] == 0:
        transform = transforms.Compose([
            transforms.ToTensor()
        ])
    else:
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.RandomGrayscale(p=hyper_params["greyscale_probability"])
        ])

    ''' Dataset and Dataloaders '''

    dataset = RoofDataset(
        image_dir="dida_test_task/images",
        label_dir="dida_test_task/labels",
        transform=transform
    )

    val_size = int(0.2 * len(dataset))  # 20% for validation
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    ''' Losses '''
    model = UNet(n_class=1).to(device)  # n_class=1: to roof or not to roof

    if hyper_params["loss_function"] == "BCE":
        criterion = BCEWithLogitsLoss()
    elif hyper_params["loss_function"] == "combined_BCE_dice":
        criterion = CombinedLoss()
    elif hyper_params["loss_function"] == "combined_BCE_dice_modified":
        criterion = None
    else:
        raise ValueError("Unsupported loss func.")

    if hyper_params["optimizer"] == "ADAM":
        optimizer = Adam(model.parameters(), lr=loss_rate)
    else:
        raise ValueError("Unsupported optimizer.")

    ''' Training (/ Val) Loop '''
    phases = ["train", "validate"]

    best_val_loss = float('inf')

    for epoch in range(num_epochs):

        train_loss = 0.0
        val_loss = 0.0

        for phase in phases:

            if phase == "train":
                model.train()

                for images, masks in train_dataloader:
                    images = images.to(device)
                    masks = masks.to(device)

                    optimizer.zero_grad()
                    outputs = model(images)
                    if criterion is None:
                        loss = combined_loss_modified(outputs, masks, bce_weight=bce_weight)
                    else:
                        loss = criterion(outputs, masks)
                    loss.backward()
                    optimizer.step()

                    train_loss += loss.item() * images.size(0)

                train_loss /= len(train_dataloader.dataset)
            else:
                model.eval()

                with torch.no_grad():

                    for images, masks in val_dataloader:
                        images = images.to(device)
                        masks = masks.to(device)

                        outputs = model(images)

                        if criterion is None:
                            loss_ = combined_loss_modified(outputs, masks, bce_weight=bce_weight)
                        else:
                            loss_ = criterion(outputs, masks)

                        val_loss += loss_.item() * images.size(0)

                val_loss /= len(val_dataloader.dataset)

        print(f"Epoch {epoch + 1}/{num_epochs}, Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")

        metrics = {
            'epoch': epoch,
            'train_loss': train_loss,
            'val_loss': val_loss
        }
        logger.log_metrics(metrics, step=epoch)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), f"{logger.name}/{logger.version}/model.pth")


if __name__ == '__main__':

    hp = {
        "num_epochs": 50,
        "batch_size": 4,
        "loss_rate": 1e-3,
        "loss_function": "combined_BCE_dice_modified",  # BCE, combined_BCE_dice, combined_BCE_dice_modified
        "optimizer": "ADAM",  # ADAM
        "bce_weight": 0.5,
        "greyscale_probability": 0
    }

    train_model(hyper_params=hp)
