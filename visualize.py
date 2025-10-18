import os
import torch
from model import UNet
import matplotlib.pyplot as plt
from PIL import Image
from torchvision import transforms
import pandas as pd


def visualize_predictions(model_version: int):

    # transform = transforms.Compose([
    #     transforms.Resize((256, 256)),
    #     transforms.ToTensor()
    # ])  # TODO clean up

    transform = transforms.Compose([
        transforms.ToTensor()
    ])

    model = UNet(n_class=1)

    model_path = os.path.join("roof_logs", str(model_version), "model.pth")
    model.load_state_dict(torch.load(model_path))
    model.eval()

    ''' Load images without labels '''
    files = sorted(set(os.listdir("dida_test_task/images")) - set(os.listdir("dida_test_task/labels")))
    print(files)

    fig, axes = plt.subplots(nrows=len(files), ncols=2, constrained_layout=True, figsize=(4, 8))

    ''' Load files and execute predictions with model '''
    for i, f_name in enumerate(files):

        img_path = os.path.join("dida_test_task", "images", f_name)

        image = Image.open(img_path).convert("RGB")

        ax = axes[i, 0]
        ax.imshow(image)
        ax.set_xticks([])
        ax.set_yticks([])

        # Get prediction
        input_tensor = transform(image).unsqueeze(0)
        with torch.no_grad():
            output = model(input_tensor)
            pred_mask = torch.sigmoid(output)
            # pred_mask = (pred_mask > 0.5).float()

        ax = axes[i, 1]
        ax.imshow(pred_mask.squeeze().cpu(), cmap='gray')
        ax.set_xticks([])
        ax.set_yticks([])

    plt.show()


def compare_model_convergence():

    fig, ax = plt.subplots()

    for i, model_name in enumerate(os.listdir("roof_logs")):

        path = os.path.join("roof_logs", model_name, "metrics.csv")

        df = pd.read_csv(path)

        epochs = df["epoch"]
        train_loss = df["train_loss"]
        val_loss = df["val_loss"]

        ax.scatter(epochs, train_loss, label=model_name, color=f'C{i}')
        ax.plot(epochs, train_loss, color=f'C{i}')

        if val_loss is not None:
            ax.scatter(epochs, val_loss, marker='v', color=f'C{i}')
            ax.plot(epochs, val_loss, ls='dashed', color=f'C{i}')

    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.legend(title="Model Name")

    plt.show()


if __name__ == '__main__':
    # visualize_predictions(model_version=9)  # Best version ATM: 7
    compare_model_convergence()
