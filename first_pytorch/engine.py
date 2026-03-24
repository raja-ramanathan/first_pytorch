"""
Contains functions for training and testing a PyTorch model.
"""
from pathlib import Path
import torch
from torchmetrics import ConfusionMatrix
from mlxtend.plotting import plot_confusion_matrix
import matplotlib.pyplot as plt

from tqdm.auto import tqdm
from typing import Dict, List, Tuple

def train_step(model: torch.nn.Module, 
               dataloader: torch.utils.data.DataLoader, 
               loss_fn: torch.nn.Module, 
               optimizer: torch.optim.Optimizer,
               device: torch.device) -> Tuple[float, float]:
  """Trains a PyTorch model for a single epoch.

  Turns a target PyTorch model to training mode and then
  runs through all of the required training steps (forward
  pass, loss calculation, optimizer step).

  Args:
    model: A PyTorch model to be trained.
    dataloader: A DataLoader instance for the model to be trained on.
    loss_fn: A PyTorch loss function to minimize.
    optimizer: A PyTorch optimizer to help minimize the loss function.
    device: A target device to compute on (e.g. "cuda" or "cpu").

  Returns:
    A tuple of training loss and training accuracy metrics.
    In the form (train_loss, train_accuracy). For example:

    (0.1112, 0.8743)
  """

  # put model in training mode
  model.train()

  train_loss, train_acc = 0.0, 0.0

  for (batch, (X,y)) in enumerate(dataloader):

    # predict
    X, y = X.to(device), y.to(device)
    y_logits = model.forward(X) #[Batch,numClasses]
    y_probs = torch.softmax(y_logits,dim=1) #[Batch,numClasses]
    y_preds = torch.argmax(y_probs,dim=1) #[numClasses]
    train_acc += (y_preds == y).sum().item()/len(y_preds)

    # calculate loss
    loss = loss_fn(y_logits,y)
    train_loss += loss.item()

    # reset gradient
    optimizer.zero_grad()

    # calculate gradient
    loss.backward()

    # adjust the weight
    optimizer.step()

  # Adjust metrics to get average loss and accuracy per batch 
  train_loss = train_loss/len(dataloader)
  train_acc  = train_acc/len(dataloader)
  return (train_loss, train_acc)

def pred_plot_cm(model: torch.nn.Module, 
              dataloader: torch.utils.data.DataLoader, 
              loss_fn: torch.nn.Module,
              device: torch.device,
              class_names: [],
              plot_path: str):
  """Tests a PyTorch model for a single epoch.

  Turns a target PyTorch model to "eval" mode and then performs
  a forward pass on a testing dataset.

  Args:
    model: A PyTorch model to be tested.
    dataloader: A DataLoader instance for the model to be tested on.
    loss_fn: A PyTorch loss function to calculate loss on the test data.
    device: A target device to compute on (e.g. "cuda" or "cpu").
    class_names: list of class names
    plot_path: path to plot the confusion matrix 
  """

  model.eval()

  y_test_predictions = []
  y_test_labels = []
  with torch.inference_mode():
    for (batch, (X_test,y_test)) in enumerate(dataloader):
      X_test, y_test = X_test.to(device), y_test.to(device)
      y_test_logits  = model.forward(X_test) #[batch,numClasses]
      y_test_probs = torch.softmax(y_test_logits,dim=1) #[batch,numClasses]
      y_test_preds = torch.argmax(y_test_logits,dim=1) #[numClasses]
      y_test_predictions.append(y_test_preds)
      y_test_labels.append(y_test)

  # build the matrix
  y_test_predictions_cat = torch.cat(y_test_predictions)
  print("y_test_predictions_cat",y_test_predictions_cat)
  y_test_labels_cat = torch.cat(y_test_labels)
  print("y_test_labels_cat", y_test_labels_cat)

  confmat = ConfusionMatrix(num_classes=len(class_names), task='multiclass')
  confmat_tensor = confmat(preds=y_test_predictions_cat.cpu(),
                         target=y_test_labels_cat.cpu())
  fig, ax = plot_confusion_matrix(
    conf_mat=confmat_tensor.numpy(), # matplotlib likes working with NumPy 
    class_names=class_names, # turn the row and column labels into class names
    figsize=(10, 7)
  );
  out_path = Path(plot_path)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(out_path, dpi=200, bbox_inches="tight")
  plt.close(fig)  



def test_step(model: torch.nn.Module, 
              dataloader: torch.utils.data.DataLoader, 
              loss_fn: torch.nn.Module,
              device: torch.device) -> Tuple[float, float]:
  """Tests a PyTorch model for a single epoch.

  Turns a target PyTorch model to "eval" mode and then performs
  a forward pass on a testing dataset.

  Args:
    model: A PyTorch model to be tested.
    dataloader: A DataLoader instance for the model to be tested on.
    loss_fn: A PyTorch loss function to calculate loss on the test data.
    device: A target device to compute on (e.g. "cuda" or "cpu").

  Returns:
    A tuple of testing loss and testing accuracy metrics.
    In the form (test_loss, test_accuracy, test_predictions). For example:

    (0.0223, 0.8985)
  """

  model.eval()

  test_loss, test_acc = 0.0, 0.0

  with torch.inference_mode():
    for (batch, (X_test,y_test)) in enumerate(dataloader):
      X_test, y_test = X_test.to(device), y_test.to(device)
      y_test_logits  = model.forward(X_test) #[batch,numClasses]
      y_test_probs = torch.softmax(y_test_logits,dim=1) #[batch,numClasses]
      y_test_preds = torch.argmax(y_test_logits,dim=1) #[numClasses]

      loss = loss_fn(y_test_logits,y_test)
      test_loss += loss.item()

      test_acc += (y_test_preds == y_test).sum().item()/len(y_test)

    # adjust for batch
    test_loss = test_loss/len(dataloader)
    test_acc = test_acc/len(dataloader)

  return (test_loss, test_acc)


def train(model: torch.nn.Module, 
          train_dataloader: torch.utils.data.DataLoader, 
          test_dataloader: torch.utils.data.DataLoader, 
          optimizer: torch.optim.Optimizer,
          loss_fn: torch.nn.Module,
          epochs: int,
          device: torch.device) -> Dict[str, List]:
  """Trains and tests a PyTorch model.

  Passes a target PyTorch models through train_step() and test_step()
  functions for a number of epochs, training and testing the model
  in the same epoch loop.

  Calculates, prints and stores evaluation metrics throughout.

  Args:
    model: A PyTorch model to be trained and tested.
    train_dataloader: A DataLoader instance for the model to be trained on.
    test_dataloader: A DataLoader instance for the model to be tested on.
    optimizer: A PyTorch optimizer to help minimize the loss function.
    loss_fn: A PyTorch loss function to calculate loss on both datasets.
    epochs: An integer indicating how many epochs to train for.
    device: A target device to compute on (e.g. "cuda" or "cpu").

  Returns:
    A dictionary of training and testing loss as well as training and
    testing accuracy metrics. Each metric has a value in a list for 
    each epoch.
    In the form: {train_loss: [...],
                  train_acc: [...],
                  test_loss: [...],
                  test_acc: [...]} 
    For example if training for epochs=2: 
                 {train_loss: [2.0616, 1.0537],
                  train_acc: [0.3945, 0.3945],
                  test_loss: [1.2641, 1.5706],
                  test_acc: [0.3400, 0.2973]} 
  """

  results = { "train_loss": [],"train_acc": [],
              "test_loss": [],"test_acc": []
  }

  for epoch in tqdm(range(epochs)):
    train_loss,train_acc = train_step(model, train_dataloader, 
      loss_fn, optimizer,device)

    test_loss, test_acc = test_step(model, test_dataloader,
     loss_fn, device)

    # Print out what's happening
    print(
          f"Epoch: {epoch+1} | "
          f"train_loss: {train_loss:.4f} | "
          f"train_acc: {train_acc:.4f} | "
          f"test_loss: {test_loss:.4f} | "
          f"test_acc: {test_acc:.4f}"
    )

    results["train_loss"].append(train_loss)
    results["train_acc"].append(train_acc)
    results["test_loss"].append(test_loss)
    results["test_acc"].append(test_acc)

  return results






