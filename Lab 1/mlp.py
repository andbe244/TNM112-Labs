import numpy as np
import data_generator

# Different activations functions
def activation(x, activation):
    
    #TODO: specify the different activation functions
    # 'activation' could be: 'linear', 'relu', 'sigmoid', or 'softmax'
    if activation == 'linear':
        return x
        
    elif activation == 'relu':
        
        return np.maximum(0, x)
    
    elif activation == 'softmax':
        
        exps = np.exp(x - np.max(x))
        return exps / np.sum(exps)

    elif activation == 'sigmoid':
            
         return 1 / (1 + np.exp(-x))
           
    else:
        raise Exception("Activation function is not valid", activation) 

#-------------------------------
# Our own implementation of an MLP
#-------------------------------
class MLP:
    def __init__(
        self,
        dataset,         # DataGenerator
    ):
        self.dataset = dataset

    # Set up the MLP from provided weights and biases
    def setup_model(
        self,
        W,                   # List of weight matrices
        b,                   # List of bias vectors
        activation='linear'  # Activation function of layers
    ):
        self.activation = activation

        # TODO: specify the number of hidden layers based on the length of the provided lists
        self.hidden_layers = len(W) - 1

        self.W = W
        self.b = b

        # TODO: specify the total number of weights in the model (both weight matrices and bias vectors)
        # W is a list of weight matrices
        # b is a list of bias vectors
        self.N = sum([w.size for w in W]) + sum([bv.size for bv in b])

        print('Number of hidden layers: ', self.hidden_layers)
        print('Number of model weights: ', self.N)

    # Feed-forward through the MLP
    def feedforward(
        self,
        x      # Input data points
    ):
        # TODO: specify a matrix for storing output values
        y = np.zeros((len(x), self.dataset.K))

        # TODO: implement the feed-forward layer operations

        # 1. Specify a loop over all the datapoints
        for n, xn in enumerate(x):
            # 2. Specify the input layer (2x1 matrix)
            a = xn.reshape(-1, 1)  # ensure it's a column vector

            # 3. For each hidden layer, perform the MLP operations
            for l in range(self.hidden_layers):
                #    - multiply weight matrix and output from previous layer
                #    - add bias vector
                #    - apply activation function
                z = self.W[l] @ a + self.b[l]  # weighted sum + bias
                a = activation(z, self.activation)  # apply chosen activation

            # 4. Specify the final layer, with 'softmax' activation
            z_out = self.W[-1] @ a + self.b[-1]
            y[n, :] = activation(z_out, 'softmax').flatten()  # softmax for output

        return y

    # Measure performance of model
    def evaluate(self):
        print('Model performance:')

        # TODO: formulate the training loss and accuracy of the MLP
        # Assume the mean squared error loss
        # Hint: For calculating accuracy, use np.argmax to get predicted class

        # Get predictions for training and test sets
        outputs = self.feedforward(self.dataset.x_train)        
        outputs_test = self.feedforward(self.dataset.x_test)

        train_loss = np.mean((outputs - self.dataset.y_train_oh)**2)  # MSE with one-hot labels
        train_acc  = np.mean(np.argmax(outputs, axis=1) == self.dataset.y_train) * 100  # Accuracy in %

        print("\tTrain loss:     %0.4f"%train_loss)
        print("\tTrain accuracy: %0.2f"%train_acc)

        # TODO: formulate the test loss and accuracy of the MLP
        test_loss = np.mean((outputs_test - self.dataset.y_test_oh)**2)  # MSE with one-hot labels
        test_acc  = np.mean(np.argmax(outputs_test, axis=1) == self.dataset.y_test) * 100

        print("\tTest loss:      %0.4f"%test_loss)
        print("\tTest accuracy:  %0.2f"%test_acc)