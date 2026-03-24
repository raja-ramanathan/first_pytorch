import torch
from torchvision import transforms

from first_pytorch.get_data import setup
from first_pytorch.data_setup import create_dataloaders
from first_pytorch.model_builder import TinyVGG
from first_pytorch.engine import train
from first_pytorch.utils import save_model

def main():
    device = "mps" if torch.mps.is_available else "cpu"
    # data directories
    dataDir = "data/"
    train_dir = dataDir + "pizza_steak_sushi/train"
    test_dir = dataDir + "pizza_steak_sushi/test"

    # Setup hyperparameters
    NUM_EPOCHS = 5
    BATCH_SIZE = 32
    HIDDEN_UNITS = 10
    LEARNING_RATE = 0.001

    # download images
    setup(dataDir)

    # Configure transformation for images to tensors
    data_transform = transforms.Compose([
        # Resize the images to 64x64
        transforms.Resize(size=(64, 64)),
        transforms.ToTensor()
    ])

    # Create loaders using the above transformation to train/test.
    train_loader, test_loader, class_names = create_dataloaders (
        train_dir, test_dir, data_transform, BATCH_SIZE)

    # create the model
    tinyVGGModel = TinyVGG(3,10,len(class_names)).to(device)
    print(tinyVGGModel)

    # create the loss fn
    loss_fn = torch.nn.CrossEntropyLoss()

    # optimizer (Adam)
    optimizer = torch.optim.Adam(tinyVGGModel.parameters(),
                                 lr=LEARNING_RATE)
    # train and test the model
    results = train(tinyVGGModel, 
        train_loader, test_loader,
        optimizer, loss_fn, NUM_EPOCHS, device)

    # Save the model
    save_model(model=tinyVGGModel,
                     target_dir="models",
                     model_name="modular_tinyvgg_model.pth")


if __name__ == "__main__":
    main()
