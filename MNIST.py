from tensorflow.keras import datasets
import cupy as cp
import argparse
import matplotlib.pyplot as plt
from Neural_Network import NN

def load_mnist():
    (train_images, train_labels), (test_images, test_labels) = datasets.mnist.load_data()

    # Remake the pixels of the images to gray scale
    train_images = train_images / 255.0
    test_images = test_images / 255.0

    # Normalization
    train_images = (train_images - 0.5) / 0.5
    test_images = (test_images - 0.5) / 0.5

    # Changing shape of images from (60000, 28, 28, 1) to (60000, 784)
    train_images = train_images.reshape(-1, 784)
    test_images = test_images.reshape(-1, 784)

    # Convert np array to cp array
    train_images = cp.asarray(train_images)
    test_images = cp.asarray(test_images)
    train_labels = cp.asarray(train_labels)
    test_labels = cp.asarray(test_labels)

    return train_images, train_labels, test_images, test_labels

def plot_dataset_images():
    train_images, train_labels, test_images, test_labels = load_mnist()
    # Plot the training dataset
    fig, axes = plt.subplots(2, 10, figsize=(10, 5))
    for i in range(20):
        row, col = divmod(i, 10)
        axes[row, col].imshow(train_images[i].get().reshape(28, 28), cmap="gray")
        axes[row, col].axis('off')
        axes[row, col].set_title(f"Label: {train_labels[i]}", fontsize=10)
    plt.suptitle("MNIST Training Dataset", fontsize=15)
    plt.show()

    # Plot the testing dataset
    fig2, axes2 = plt.subplots(2, 10, figsize=(10, 5))
    for i in range(20):
        row, col = divmod(i, 10)
        axes2[row, col].imshow(test_images[i].get().reshape(28, 28), cmap="gray")
        axes2[row, col].axis('off')
        axes2[row, col].set_title(f"Label: {test_labels[i]}", fontsize=10)
    plt.suptitle("MNIST Test Dataset", fontsize=15)
    plt.show()

def main():
    train_images, train_labels, test_images, test_labels = load_mnist()
    parser = argparse.ArgumentParser(description='Custom NN Model from Scratch towards MNIST')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs to train')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--lambda_l2', type=float, default=0.001, help='Lambda for L2 regularization')
    parser.add_argument('--lr_decay', type=float, default=0.95, help='Learning rate decay')
    parser.add_argument('--optimizer', type=str, choices=["SGD", "SGDM", "Adam", "AdamW"], default='AdamW', help='Optimizer to use')
    parser.add_argument('--dropout_rate', type=float, default=0.0, help='Dropout rate')
    parser.add_argument('--no_early_stopping', action='store_false', dest='EarlyStopping', help='Early Stopping Toggle off')
    parser.add_argument('--plot_dataset_images', action='store_true', help='Plot dataset images')

    args = parser.parse_args()

    # Set up the NN model
    NN_Model = NN(
        lr=args.lr,
        epoch=args.epochs,
        batch_size=args.batch_size,
        lambda_l2=args.lambda_l2,
        lr_decay=args.lr_decay,
        optimizer=args.optimizer,
        dropout_rate=args.dropout_rate,
        EarlyStopping=args.EarlyStopping,
    )

    # Train and test the model
    test_pred = NN_Model.gradient_descent(train_images, train_labels, test_images, test_labels)
    accuracy = cp.mean(test_pred == test_labels)
    print(f"test accuracy: {accuracy * 100}%")

    if args.plot_dataset_images:
        plot_dataset_images()
        # Print the test datasets with predicted label
        fig, axes = plt.subplots(2, 10, figsize=(10, 5))
        for i in range(20):
            row, col = divmod(i, 10)
            axes[row, col].imshow(test_images[i].get().reshape(28, 28), cmap="gray")
            axes[row, col].axis('off')
            axes[row, col].set_title(f"Pred: {test_pred[i]}", fontsize=10)
        plt.suptitle("MNIST Testing Dataset", fontsize=15)
        plt.show()

if __name__ == "__main__":
    main()
