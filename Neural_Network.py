import cupy as cp
import math
import matplotlib.pyplot as plt

class NN:
    def __init__(self, lr=0.001, epoch=100, batch_size=256, lambda_l2=0.001, lr_decay=0.95, optimizer='Adam', dropout_rate=0.2, EarlyStopping=True):
        self.lr = lr
        self.epoch = epoch
        self.batch_size = batch_size
        self.lambda_l2 = lambda_l2
        self.lr_decay = lr_decay
        self.optimizer = optimizer
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.epsilon = 1e-08
        self.t_Adam = 0
        self.t_SGDM = 0
        self.m_W1, self.v_W1 = None, None
        self.m_b1, self.v_b1 = None, None
        self.m_W2, self.v_W2 = None, None
        self.m_b2, self.v_b2 = None, None
        self.m_W3, self.v_W3 = None, None
        self.m_b3, self.v_b3 = None, None
        self.dropout_rate = dropout_rate
        self.EarlyStopping = EarlyStopping

    def initialize_parameters(self, X):
        num_class = 10
        m, n = X.shape  # X dimension = (60000, 784)
        # Explanation: np.random.randn(num_class, m) creates an array of size 10x784 of random numbers from 0 to 1. -0.5 is used to normalize it\
        W1 = cp.random.randn(n, 128) * cp.sqrt(2 / n)  # (784, 128)
        b1 = cp.zeros((1, 128))  # (60000, 128)

        W2 = cp.random.randn(128, 64) * cp.sqrt(2 / 128)  # (128, 64)
        b2 = cp.zeros((1, 64))  # (60000, 64)

        W3 = cp.random.randn(64, 10) * cp.sqrt(2 / 64)  # (64, 10)
        b3 = cp.zeros((1, 10))  # (60000, 10)

        return W1, b1, W2, b2, W3, b3

    def ReLU(self, X):
        return cp.maximum(X, 0) # ReLU function, when a value is positive, it will return the value but if its negative it will return 0

    def derivativeReLU(self, X):
        return (X > 0).astype(float) # Derivative of ReLU function is simpler to understand. Positive number return 1 and negative number return 0

    def softmax(self, X): # Softmax regression will take the weight and biases and compute it to a probability of the number of output. For example in this MNIST dataset, softmax calculates the probability the image is 0 to 9 based on weight and bias
        exp_x = cp.exp(X - cp.max(X, axis=1, keepdims=True))
        return exp_x / cp.sum(exp_x, axis=1, keepdims=True)

    def oneHotEncode(self, Y): # Make a digit gate based on the shape of data. For example, in MNIST, you have number 0 to 9, so among 60000 images, each images will have a probability of being 0 to 9. To visuallise it, if the first image is 8, then after one hot encode the y matrix will be [0 0 0 0 0 0 0 0 1 0]
        # Y.shape = (60000,)
        num_class = 10
        one_hot = cp.zeros((len(Y), num_class))  # creates a 60000x10 array
        one_hot[cp.arange(
            len(Y)), Y] = 1  # np.arange(len(labels)) generate row indices of [0 1 2 3 4 5 6 7 8 9]; with the row and column indices you can set the value of which number to be 1. Exp: one_hot(0, 2) = 1
        return one_hot  # (60000, 10)

    def forward_propagation(self, W1, b1, W2, b2, W3, b3, X, training=True):
        z1 = cp.dot(X, W1) + b1  # (60000, 128)
        a1 = self.ReLU(z1)  # (60000, 128)
        if self.dropout_rate > 0 and training:
            a1 = a1 * cp.random.binomial(1, 1 - self.dropout_rate, size=a1.shape) / (1 - self.dropout_rate)

        z2 = cp.dot(a1, W2) + b2  # (60000, 64)
        a2 = self.ReLU(z2)  # (60000, 64)
        if self.dropout_rate > 0 and training:
            a2 = a2 * cp.random.binomial(1, 1 - self.dropout_rate, size=a2.shape) / (1 - self.dropout_rate)

        z3 = cp.dot(a2, W3) + b3  # (60000, 10)
        a3 = self.softmax(z3)  # (60000, 10)
        if self.dropout_rate > 0 and training:
            a3 = a3 * cp.random.binomial(1, 1 - self.dropout_rate, size=a3.shape) / (1 - self.dropout_rate)

        return z1, a1, z2, a2, z3, a3


    def back_propagation(self, z1, a1, z2, a2, z3, a3, W1, W2, W3, X, Y):
        n = X.shape[0]  # 60000
        oneHotEncodedY = self.oneHotEncode(Y)  # (60000, 10)
        dz3 = (a3 - oneHotEncodedY)  # (60000, 10)
        dw3 = 1 / n * cp.dot(a2.T, dz3) + self.lambda_l2 * W3  # (64, 10)
        db3 = 1 / n * cp.sum(dz3, 0, keepdims=True)  # (1, 10)

        dz2 = cp.dot(dz3, W3.T) * self.derivativeReLU(z2)  # (60000, 64)
        dw2 = 1 / n * cp.dot(a1.T, dz2) + self.lambda_l2 * W2  # (128, 64)
        db2 = 1 / n * cp.sum(dz2, 0, keepdims=True)  # (1, 64)

        dz1 = cp.dot(dz2, W2.T) * self.derivativeReLU(z1)  # (60000, 128)
        dw1 = 1 / n * cp.dot(X.T, dz1) + self.lambda_l2 * W1  # (784, 128)
        db1 = 1 / n * cp.sum(dz1, 0, keepdims=True)  # (1, 128)

        return dw1, db1, dw2, db2, dw3, db3

    def updateParameters_SGD(self, W1, b1, dw1, db1, W2, b2, dw2, db2, W3, b3, dw3, db3):
        W1 -= self.lr * dw1;
        b1 -= self.lr * db1;

        W2 -= self.lr * dw2;
        b2 -= self.lr * db2;

        W3 -= self.lr * dw3;
        b3 -= self.lr * db3;

        return W1, b1, W2, b2, W3, b3

    def updateParameters_SGDM(self, W1, b1, dw1, db1, W2, b2, dw2, db2, W3, b3, dw3, db3):
        self.t_SGDM += 1
        if self.t_SGDM == 1:
            self.v_W1, self.v_b1 = cp.zeros_like(W1), cp.zeros_like(b1)
            self.v_W2, self.v_b2 = cp.zeros_like(W2), cp.zeros_like(b2)
            self.v_W3, self.v_b3 = cp.zeros_like(W3), cp.zeros_like(b3)

        self.v_W1 = self.beta1 * self.v_W1 - self.lr * dw1
        W1 += self.v_W1

        self.v_b1 = self.beta1 * self.v_b1 - self.lr * db1
        b1 += self.v_b1

        self.v_W2 = self.beta1 * self.v_W2 - self.lr * dw2
        W2 += self.v_W2

        self.v_b2 = self.beta1 * self.v_b2 - self.lr * db2
        b2 += self.v_b2

        self.v_W3 = self.beta1 * self.v_W3 - self.lr * dw3
        W3 += self.v_W3

        self.v_b3 = self.beta1 * self.v_b3 - self.lr * db3
        b3 += self.v_b3

        return W1, b1, W2, b2, W3, b3

    def updateParameters_Adam(self, W1, b1, dw1, db1, W2, b2, dw2, db2, W3, b3, dw3, db3):
        self.t_Adam += 1

        if self.t_Adam == 1:
            self.m_W1, self.v_W1 = cp.zeros_like(W1), cp.zeros_like(W1)
            self.m_b1, self.v_b1 = cp.zeros_like(b1), cp.zeros_like(b1)
            self.m_W2, self.v_W2 = cp.zeros_like(W2), cp.zeros_like(W2)
            self.m_b2, self.v_b2 = cp.zeros_like(b2), cp.zeros_like(b2)
            self.m_W3, self.v_W3 = cp.zeros_like(W3), cp.zeros_like(W3)
            self.m_b3, self.v_b3 = cp.zeros_like(b3), cp.zeros_like(b3)

        self.m_W1 = self.beta1 * self.m_W1 + (1 - self.beta1) * dw1
        self.v_W1 = self.beta2 * self.v_W1 + (1 - self.beta2) * cp.power(dw1, 2)
        m_hat_W1 = self.m_W1 / (1 - self.beta1 ** self.t_Adam)
        v_hat_W1 = self.v_W1 / (1 - self.beta2 ** self.t_Adam)
        W1 -= self.lr * m_hat_W1 / (cp.sqrt(v_hat_W1) + self.epsilon)

        self.m_b1 = self.beta1 * self.m_b1 + (1 - self.beta1) * db1
        self.v_b1 = self.beta2 * self.v_b1 + (1 - self.beta2) * cp.power(db1, 2)
        m_hat_b1 = self.m_b1 / (1 - self.beta1 ** self.t_Adam)
        v_hat_b1 = self.v_b1 / (1 - self.beta2 ** self.t_Adam)
        b1 -= self.lr * m_hat_b1 / (cp.sqrt(v_hat_b1) + self.epsilon)

        self.m_W2 = self.beta1 * self.m_W2 + (1 - self.beta1) * dw2
        self.v_W2 = self.beta2 * self.v_W2 + (1 - self.beta2) * cp.power(dw2, 2)
        m_hat_W2 = self.m_W2 / (1 - self.beta1 ** self.t_Adam)
        v_hat_W2 = self.v_W2 / (1 - self.beta2 ** self.t_Adam)
        W2 -= self.lr * m_hat_W2 / (cp.sqrt(v_hat_W2) + self.epsilon)

        self.m_b2 = self.beta1 * self.m_b2 + (1 - self.beta1) * db2
        self.v_b2 = self.beta2 * self.v_b2 + (1 - self.beta2) * cp.power(db2, 2)
        m_hat_b2 = self.m_b2 / (1 - self.beta1 ** self.t_Adam)
        v_hat_b2 = self.v_b2 / (1 - self.beta2 ** self.t_Adam)
        b2 -= self.lr * m_hat_b2 / (cp.sqrt(v_hat_b2) + self.epsilon)

        self.m_W3 = self.beta1 * self.m_W3 + (1 - self.beta1) * dw3
        self.v_W3 = self.beta2 * self.v_W3 + (1 - self.beta2) * cp.power(dw3, 2)
        m_hat_W3 = self.m_W3 / (1 - self.beta1 ** self.t_Adam)
        v_hat_W3 = self.v_W3 / (1 - self.beta2 ** self.t_Adam)
        W3 -= self.lr * m_hat_W3 / (cp.sqrt(v_hat_W3) + self.epsilon)

        self.m_b3 = self.beta1 * self.m_b3 + (1 - self.beta1) * db3
        self.v_b3 = self.beta2 * self.v_b3 + (1 - self.beta2) * cp.power(db3, 2)
        m_hat_b3 = self.m_b3 / (1 - self.beta1 ** self.t_Adam)
        v_hat_b3 = self.v_b3 / (1 - self.beta2 ** self.t_Adam)
        b3 -= self.lr * m_hat_b3 / (cp.sqrt(v_hat_b3) + self.epsilon)

        return W1, b1, W2, b2, W3, b3

    def updateParameters_AdamW(self, W1, b1, dw1, db1, W2, b2, dw2, db2, W3, b3, dw3, db3):
        self.t_Adam += 1

        if self.t_Adam == 1:
            self.m_W1, self.v_W1 = cp.zeros_like(W1), cp.zeros_like(W1)
            self.m_b1, self.v_b1 = cp.zeros_like(b1), cp.zeros_like(b1)
            self.m_W2, self.v_W2 = cp.zeros_like(W2), cp.zeros_like(W2)
            self.m_b2, self.v_b2 = cp.zeros_like(b2), cp.zeros_like(b2)
            self.m_W3, self.v_W3 = cp.zeros_like(W3), cp.zeros_like(W3)
            self.m_b3, self.v_b3 = cp.zeros_like(b3), cp.zeros_like(b3)

        self.m_W1 = self.beta1 * self.m_W1 + (1 - self.beta1) * dw1
        self.v_W1 = self.beta2 * self.v_W1 + (1 - self.beta2) * cp.power(dw1, 2)
        m_hat_W1 = self.m_W1 / (1 - self.beta1 ** self.t_Adam)
        v_hat_W1 = self.v_W1 / (1 - self.beta2 ** self.t_Adam)
        W1 = W1 - self.lr * m_hat_W1 / (cp.sqrt(v_hat_W1) + self.epsilon) - self.lr * self.lambda_l2 * W1

        self.m_b1 = self.beta1 * self.m_b1 + (1 - self.beta1) * db1
        self.v_b1 = self.beta2 * self.v_b1 + (1 - self.beta2) * cp.power(db1, 2)
        m_hat_b1 = self.m_b1 / (1 - self.beta1 ** self.t_Adam)
        v_hat_b1 = self.v_b1 / (1 - self.beta2 ** self.t_Adam)
        b1 = b1 - self.lr * m_hat_b1 / (cp.sqrt(v_hat_b1) + self.epsilon) - self.lr * self.lambda_l2 * b1

        self.m_W2 = self.beta1 * self.m_W2 + (1 - self.beta1) * dw2
        self.v_W2 = self.beta2 * self.v_W2 + (1 - self.beta2) * cp.power(dw2, 2)
        m_hat_W2 = self.m_W2 / (1 - self.beta1 ** self.t_Adam)
        v_hat_W2 = self.v_W2 / (1 - self.beta2 ** self.t_Adam)
        W2 = W2 - self.lr * m_hat_W2 / (cp.sqrt(v_hat_W2) + self.epsilon) - self.lr * self.lambda_l2 * W2

        self.m_b2 = self.beta1 * self.m_b2 + (1 - self.beta1) * db2
        self.v_b2 = self.beta2 * self.v_b2 + (1 - self.beta2) * cp.power(db2, 2)
        m_hat_b2 = self.m_b2 / (1 - self.beta1 ** self.t_Adam)
        v_hat_b2 = self.v_b2 / (1 - self.beta2 ** self.t_Adam)
        b2 = b2 - self.lr * m_hat_b2 / (cp.sqrt(v_hat_b2) + self.epsilon) - self.lr * self.lambda_l2 * b2

        self.m_W3 = self.beta1 * self.m_W3 + (1 - self.beta1) * dw3
        self.v_W3 = self.beta2 * self.v_W3 + (1 - self.beta2) * cp.power(dw3, 2)
        m_hat_W3 = self.m_W3 / (1 - self.beta1 ** self.t_Adam)
        v_hat_W3 = self.v_W3 / (1 - self.beta2 ** self.t_Adam)
        W3 = W3 - self.lr * m_hat_W3 / (cp.sqrt(v_hat_W3) + self.epsilon) - self.lr * self.lambda_l2 * W3

        self.m_b3 = self.beta1 * self.m_b3 + (1 - self.beta1) * db3
        self.v_b3 = self.beta2 * self.v_b3 + (1 - self.beta2) * cp.power(db3, 2)
        m_hat_b3 = self.m_b3 / (1 - self.beta1 ** self.t_Adam)
        v_hat_b3 = self.v_b3 / (1 - self.beta2 ** self.t_Adam)
        b3 = b3 - self.lr * m_hat_b3 / (cp.sqrt(v_hat_b3) + self.epsilon) - self.lr * self.lambda_l2 * b3

        return W1, b1, W2, b2, W3, b3

    def predict(self, a3):
        return cp.argmax(a3, axis=1)  # (60000, 1)

    def lossFunction(self, y_pred, Y):
        oneHotEncodedY = self.oneHotEncode(Y)
        cross_entropy = -cp.mean(oneHotEncodedY * cp.log(y_pred + self.epsilon))
        return cross_entropy

    def gradient_descent(self, X_train, Y_train, X_test, Y_test):
        W1, b1, W2, b2, W3, b3 = self.initialize_parameters(X_train)
        num_batch = math.ceil(X_train.shape[0] / self.batch_size)
        train_losses = []
        train_accuracies = []
        test_losses = []
        test_accuracies = []
        patience = 50
        best_loss = cp.inf
        wait = 0

        for _ in range(self.epoch):
            for i in range(num_batch):  # mini-batch
                batch_X = X_train[i * self.batch_size: (i + 1) * self.batch_size]  # eg: X[0:64], X[64:128]...
                batch_Y = Y_train[i * self.batch_size: (i + 1) * self.batch_size]  # eg: Y[0: 64], Y[64: 128]...
                z1, a1, z2, a2, z3, a3 = self.forward_propagation(W1, b1, W2, b2, W3, b3, batch_X, training=True)
                dw1, db1, dw2, db2, dw3, db3 = self.back_propagation(z1, a1, z2, a2, z3, a3, W1, W2, W3, batch_X, batch_Y)

                if self.optimizer == 'Adam':
                    W1, b1, W2, b2, W3, b3 = self.updateParameters_Adam(W1, b1, dw1, db1, W2, b2, dw2, db2, W3, b3, dw3, db3)
                elif self.optimizer == 'SGDM':
                    W1, b1, W2, b2, W3, b3 = self.updateParameters_SGDM(W1, b1, dw1, db1, W2, b2, dw2, db2, W3, b3, dw3, db3)
                elif self.optimizer == 'SGD':
                    W1, b1, W2, b2, W3, b3 = self.updateParameters_SGD(W1, b1, dw1, db1, W2, b2, dw2, db2, W3, b3, dw3, db3)
                elif self.optimizer == 'AdamW':
                    W1, b1, W2, b2, W3, b3 = self.updateParameters_AdamW(W1, b1, dw1, db1, W2, b2, dw2, db2, W3, b3, dw3, db3)

            # Train the model
            z1, a1, z2, a2, z3, a3 = self.forward_propagation(W1, b1, W2, b2, W3, b3, X_train, training=True)
            train_loss = self.lossFunction(a3, Y_train, W1, W2, W3)
            train_pred = self.predict(a3)
            train_accuracy = cp.mean(train_pred == Y_train)

            # Test the model
            z1, a1, z2, a2, z3, a3 = self.forward_propagation(W1, b1, W2, b2, W3, b3, X_test, training=False)
            test_loss = self.lossFunction(a3, Y_test, W1, W2, W3)
            test_pred = self.predict(a3)
            test_accuracy = cp.mean(test_pred == Y_test)

            if self.EarlyStopping:
                if test_loss < best_loss:
                    best_loss = test_loss
                    wait = 0
                else:
                    wait += 1

                if wait >= patience:
                    print(f"Early stopping at {_} epochs Best test loss: {best_loss}")
                    break

            train_losses.append(train_loss)
            train_accuracies.append(train_accuracy)
            test_losses.append(test_loss)
            test_accuracies.append(test_accuracy)

            self.lr *= self.lr_decay

            if _ % 10 == 0:
                print(f"epoch: {_}, training loss: {train_loss}, training accuracy: {train_accuracy}, test loss: {test_loss}, test accuracy: {test_accuracy}")

        plt.plot([train_Loss.get() for train_Loss in train_losses], label='training loss', color="red")
        plt.plot([test_Loss.get() for test_Loss in test_losses], label='test loss', color="blue", linestyle="dashed")
        plt.xlabel("epoch")
        plt.ylabel("loss")
        plt.legend()
        plt.show()

        plt.plot([train_Accuracy.get() for train_Accuracy in train_accuracies], label='training accuracy', color="red")
        plt.plot([test_Accuracy.get() for test_Accuracy in test_accuracies], label='test accuracy', color="blue", linestyle="dashed")
        plt.xlabel("epoch")
        plt.ylabel("accuracy")
        plt.legend()
        plt.show()

        return test_pred