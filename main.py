import numpy as np

def threshold(x):
    return np.where(x >= 0, 1, 0)

class OurNeuralNetwork:
    def __init__(self):
        self.w1 = np.random.uniform(0, 1)
        self.w2 = np.random.uniform(0, 1)
        self.w3 = np.random.uniform(0, 1)
        self.w4 = np.random.uniform(0, 1)
        self.w5 = np.random.uniform(0, 1)
        self.w6 = np.random.uniform(0, 1)
        self.w7 = np.random.uniform(0, 1)
        self.w8 = np.random.uniform(0, 1)
        self.w9 = np.random.uniform(0, 1)

        self.b1 = np.random.uniform(0, 1)
        self.b2 = np.random.uniform(0, 1)
        self.b3 = np.random.uniform(0, 1)

    def feedforward(self, x):
        h1 = threshold(self.w1 * x[0] + self.w2 * x[1] + self.w3 * x[2] + self.b1)
        h2 = threshold(self.w4 * x[0] + self.w5 * x[1] + self.w6 * x[2] + self.b2)
        o1 = threshold(self.w7 * h1 + self.w8 * h2 + self.b3)
        return o1

    def train(self, data, all_y_trues):
        learn_rate = 0.1
        epochs = 1000

        for epoch in range(epochs):
            for x, y_true in zip(data, all_y_trues):
                neuro_1_sum = self.w1 * x[0] + self.w2 * x[1] + self.w3 * x[2] + self.b1
                neuro_1_result = threshold(neuro_1_sum)

                neuro_2_sum = self.w4 * x[0] + self.w5 * x[1] + self.w6 * x[2] + self.b2
                neuro_2_result = threshold(neuro_2_sum)

                neuro_3_sum = self.w7 * neuro_1_result + self.w8 * neuro_2_result + self.b3
                neuro_3_result = threshold(neuro_3_sum)

                y_pred = neuro_3_result

                d_L_d_ypred = -2 * (y_true - y_pred)

                d_ypred_d_w7 = neuro_1_result * 1
                d_ypred_d_w8 = neuro_2_result * 1
                d_ypred_d_b3 = 1

                d_ypred_d_h1 = self.w7 * 1
                d_ypred_d_h2 = self.w8 * 1

                d_h1_d_w1 = x[0] * 1
                d_h1_d_w2 = x[1] * 1
                d_h1_d_w3 = x[2] * 1
                d_h1_d_b1 = 1

                d_h2_d_w4 = x[0] * 1
                d_h2_d_w5 = x[1] * 1
                d_h2_d_w6 = x[2] * 1
                d_h2_d_b2 = 1

                self.w1 -= learn_rate * d_L_d_ypred * d_ypred_d_h1 * d_h1_d_w1
                self.w2 -= learn_rate * d_L_d_ypred * d_ypred_d_h1 * d_h1_d_w2
                self.w3 -= learn_rate * d_L_d_ypred * d_ypred_d_h1 * d_h1_d_w3
                self.b1 -= learn_rate * d_L_d_ypred * d_ypred_d_h1 * d_h1_d_b1

                self.w4 -= learn_rate * d_L_d_ypred * d_ypred_d_h2 * d_h2_d_w4
                self.w5 -= learn_rate * d_L_d_ypred * d_ypred_d_h2 * d_h2_d_w5
                self.w6 -= learn_rate * d_L_d_ypred * d_ypred_d_h2 * d_h2_d_w6
                self.b2 -= learn_rate * d_L_d_ypred * d_ypred_d_h2 * d_h2_d_b2

                self.w7 -= learn_rate * d_L_d_ypred * d_ypred_d_w7
                self.w8 -= learn_rate * d_L_d_ypred * d_ypred_d_w8
                self.b3 -= learn_rate * d_L_d_ypred * d_ypred_d_b3

            if epoch % 100 == 0:
                y_preds = np.apply_along_axis(self.feedforward, 1, data)
                loss = ((all_y_trues - y_preds) ** 2).mean()
                print("Epoch %d loss: %.3f" % (epoch, loss))

data = np.array([
    [70, 175, 25], [80, 180, 30], [65, 170, 28], [90, 185, 35],
    [75, 178, 32], [85, 182, 40], [60, 168, 26], [55, 160, 22],
    [50, 155, 20], [45, 150, 18], [48, 158, 16], [52, 162, 17],
    [58, 172, 19], [95, 190, 45], [68, 173, 27], [62, 165, 24],
    [5, 50, 2], [3, 30, 1], [2, 25, 1], [1, 20, 1],
    [4, 35, 2], [8, 60, 4], [10, 70, 5], [15, 80, 6],
    [20, 90, 7], [25, 45, 7], [30, 55, 8], [12, 30, 4]
])

all_y_trues = np.array([
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
])

network = OurNeuralNetwork()
network.train(data, all_y_trues)

test_cases = [
    ([70, 175, 25], "Человек 1"),
    ([5, 50, 2], "Животное"),
    ([75, 178, 32], "Человек 2"),
    ([25, 45, 7], "Бультерьер"),
    ([30,55,2],"Лабрадор"),
    ([0.3,0.1,3],"Крыса"),
    ([0.4,0.2,5],"Белка"),
    ([800,500,15],"Жираф")
]
for test_data, description in test_cases:
    result = network.feedforward(test_data)
    classification = "Человек" if result == 1 else "Не человек"
    print(f"{description}: {classification}")
