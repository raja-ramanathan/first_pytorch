import torch
import requests
from pathlib import Path
from torchvision import transforms, models
from torchinfo import summary

from first_pytorch.get_data import setup
from first_pytorch.data_setup import create_dataloaders
from first_pytorch.engine import train, pred_plot_cm
from first_pytorch.utils import save_model, set_seeds
from first_pytorch.predictions import pred_and_plot_image


def main():
    device = "mps" if torch.mps.is_available else "cpu"
    print(device)
    # data directories
    dataDir = "data/"
    train_dir = dataDir + "pizza_steak_sushi/train"
    test_dir = dataDir + "pizza_steak_sushi/test"
    # Download custom image and test
    custom_image_path = Path("data/04-pizza-dad.jpeg")
    if not custom_image_path.is_file():
        with open(custom_image_path, "wb") as f:
            # When downloading from GitHub, need to use the "raw" file link
            request = requests.get("https://raw.githubusercontent.com/mrdbourke/pytorch-deep-learning/main/images/04-pizza-dad.jpeg")
            print(f"Downloading {custom_image_path}...")
            f.write(request.content)
    else:
        print(f"{custom_image_path} already exists, skipping download.")

    # Setup hyperparameters
    NUM_EPOCHS = 10
    BATCH_SIZE = 32
    LEARNING_RATE = 1e-3

    # download images
    setup(dataDir)

    # Create image size (from Table 3 in the ViT paper)
    IMG_SIZE = 224

    # 1. Get pretrained weights for ViT-Base
    pretrained_vit_weights = models.ViT_B_16_Weights.DEFAULT


    # 2. Get automatic transforms from pretrained ViT weights
    pretrained_vit_transforms = pretrained_vit_weights.transforms()
    #print(pretrained_vit_transforms)

    # 3. Create data loaders
    train_loader, test_loader, class_names = create_dataloaders(
        train_dir=train_dir,
        test_dir=test_dir,
        transform=pretrained_vit_transforms,
        batch_size=BATCH_SIZE
    )
    train_features_batch, train_labels_batch = next(iter(train_loader))
    print(train_features_batch.shape, train_labels_batch.shape,class_names)

    # 4. Setup a ViT model instance with pretrained weights
    pretrained_vit = models.vit_b_16(weights=pretrained_vit_weights).to(device)

    # 5. Freeze the base parameters
    for parameter in pretrained_vit.parameters():
        parameter.requires_grad = False

    # 6. Change the classifier head (set the seeds to ensure same initialization with linear head)
    pretrained_vit.heads = torch.nn.Linear(in_features=768, out_features=len(class_names)).to(device)
    summary(model=pretrained_vit,
         input_size=(32, 3, 224, 224), # (batch_size, color_channels, height, width)
         # col_names=["input_size"], # uncomment for smaller output
         device=device,
         col_names=["input_size", "output_size", "num_params", "trainable"],
         col_width=20,
         row_settings=["var_names"]
    )

    # 7. Create optimizer and loss function
    optimizer = torch.optim.Adam(params=pretrained_vit.parameters(),lr=LEARNING_RATE)
    loss_fn = torch.nn.CrossEntropyLoss()

    # 8. Train the classifier head of the pretrained ViT feature extractor model
    set_seeds(device)
    pretrained_vit_results = train(model=pretrained_vit,
                                      train_dataloader=train_loader,
                                      test_dataloader=test_loader,
                                      optimizer=optimizer,
                                      loss_fn=loss_fn,
                                      epochs=NUM_EPOCHS,
                                      device=device)

    # 9. test and plot confusion matrix 
    pred_plot_cm(model=pretrained_vit, 
        dataloader=test_loader,
        loss_fn=loss_fn,
        device=device,
        class_names=class_names,
        plot_path="output/vit.png")


    # Predict on custom image
    pred_and_plot_image(model=pretrained_vit,
        image_path=str(custom_image_path),
        class_names=class_names,
        plot_path="output/dad.png")


if __name__ == "__main__":
    main()