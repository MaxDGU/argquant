
import numpy as np
import matplotlib.pyplot as plt

class DeGrootModel:
    def __init__(self, num_agents, true_rate):
        self.num_agents = num_agents
        self.true_rate = true_rate
        self.beliefs = np.random.uniform(0, 1, num_agents)
        self.trust_matrix = np.zeros((num_agents, num_agents))

    def set_stubborn_agents(self, stubborn_ratio):
        num_stubborn = int(self.num_agents * stubborn_ratio)
        self.trust_matrix = np.zeros((self.num_agents, self.num_agents))
        # 'wolf' agents trust only themselves
        for i in range(num_stubborn):
            self.trust_matrix[i, i] = 1
        # 'sheep' agents have equal trust in all other agents
        for i in range(num_stubborn, self.num_agents): #equal to a 'neutral strategy'
            for j in range(self.num_agents):
                self.trust_matrix[i, j] = 1 / self.num_agents

    def update_beliefs(self):
        self.beliefs = np.dot(self.trust_matrix, self.beliefs)

    def calculate_total_error(self):
        return np.sum(np.abs(self.beliefs - self.true_rate))

    def run_simulation(self, stubborn_ratio):
        self.set_stubborn_agents(stubborn_ratio)
        self.update_beliefs()
        return self.calculate_total_error()

num_agents = 100
true_rate = 0.5
model = DeGrootModel(num_agents, true_rate)
stubborn_ratios = np.linspace(0, 1, 11)
errors = []

for ratio in stubborn_ratios:
    model = DeGrootModel(num_agents, true_rate)
    error = model.run_simulation(ratio)
    errors.append(error)

plt.figure()
plt.plot(stubborn_ratios, errors, marker='o')
plt.title('Total Error vs. Stubborn Agent Ratio')
plt.xlabel('Stubborn Agent Ratio')
plt.ylabel('Total Error')
plt.grid(True)
plt.show()
