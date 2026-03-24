import torch
from torchvision import transforms, models
from torchinfo import summary

from first_pytorch.get_data import setup
from first_pytorch.data_setup import create_dataloaders
from first_pytorch.engine import train, pred_plot_cm
from first_pytorch.utils import save_model

def main():
    device = "mps" if torch.mps.is_available else "cpu"
    print(device)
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

    # Get a set of pretrained model weights
    weights = models.EfficientNet_B0_Weights.DEFAULT
    #print(weights)
    auto_transforms = weights.transforms()
    #print(auto_transforms)

     # Create loaders using the above transformation to train/test.
    train_loader, test_loader, class_names = create_dataloaders (
        train_dir, test_dir, auto_transforms, BATCH_SIZE)
    train_features_batch, train_labels_batch = next(iter(train_loader))
    #print(train_features_batch.shape, train_labels_batch.shape)

    test_features_batch, test_labels_batch = next(iter(test_loader))
    #print(test_features_batch.shape, test_labels_batch.shape)

    pre_train_model = models.efficientnet_b0(weights=weights).to(device)
    # Freeze all base layers in the "features" section of the model (the feature extractor) by setting requires_grad=False
    for param in pre_train_model.features.parameters():
        param.requires_grad = False
    # Fix the classifier
    output_shape = len(class_names) # (one output unit for each class)
    # Recreate the classifier layer and seed it to the target device
    pre_train_model.classifier = torch.nn.Sequential(
    torch.nn.Dropout(p=0.2, inplace=True), 
    torch.nn.Linear(in_features=1280, 
                    out_features=output_shape, # same number of output units as our number of classes
                    bias=True)).to(device)
    summary(model=pre_train_model, 
        input_size=(32, 3, 224, 224), # make sure this is "input_size", not "input_shape"
        device=device,
        col_names=["input_size", "output_size", "num_params", "trainable"],
        col_width=20,
        row_settings=["var_names"]
    )
    # Define loss and optimizer
    loss_fn = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(pre_train_model.parameters(), lr=0.001)
    # train
    torch.manual_seed(42)
    torch.mps.manual_seed(42)

    results = train(model=pre_train_model,
                       train_dataloader=train_loader,
                       test_dataloader=test_loader,
                       optimizer=optimizer,
                       loss_fn=loss_fn,
                       epochs=5,
                       device=device)

    #test and plot confusion matrix 
    pred_plot_cm(model=pre_train_model, 
        dataloader=test_loader,
        loss_fn=loss_fn,
        device=device,
        class_names=class_names,
        plot_path="output/cm.png")


if __name__ == "__main__":
    main()
