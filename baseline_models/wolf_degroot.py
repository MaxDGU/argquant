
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
        # Stubborn agents trust only themselves
        for i in range(num_stubborn):
            self.trust_matrix[i, i] = 1
        # Non-stubborn agents have equal trust in all agents including themselves
        equal_trust = 1.0 / self.num_agents
        for i in range(num_stubborn, self.num_agents):
            for j in range(self.num_agents):
                self.trust_matrix[i, j] = equal_trust

    def update_beliefs(self):
        self.beliefs = np.dot(self.trust_matrix, self.beliefs)

    def calculate_total_error(self):
        return np.sum(np.abs(self.beliefs - self.true_rate))

def run_simulation(num_agents, true_rate, stubborn_ratio, trials):
    errors = []
    for _ in range(trials):
        model = DeGrootModel(num_agents, true_rate)
        model.set_stubborn_agents(stubborn_ratio)
        model.update_beliefs()
        errors.append(model.calculate_total_error())
    return np.mean(errors)

num_agents = 100
true_rate = 0.5
trials = 10
stubborn_ratios = np.linspace(0, 1, 11)
average_errors = []

for ratio in stubborn_ratios:
    avg_error = run_simulation(num_agents, true_rate, ratio, trials)
    average_errors.append(avg_error)

plt.figure()
plt.plot(stubborn_ratios, average_errors, marker='o')
plt.title('Average Total Error vs. Stubborn Agent Ratio')
plt.xlabel('Stubborn Agent Ratio')
plt.ylabel('Average Total Error')
plt.grid(True)
plt.show()
