import numpy as np
import networkx as nx
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

states = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

class DeGrootModel:
    def __init__(self, num_agents, true_rate):
        self.num_agents = num_agents
        self.true_rate = true_rate
        self.beliefs = np.zeros((num_agents, len(states)))
        self.trust_matrix = np.ones((num_agents, num_agents)) / num_agents  # can delete


    def initialize_biased_beliefs(self, bias_level):
        for i in range(self.num_agents):
            if bias_level == 0: 
                self.beliefs[i] = np.full(len(states), 1 / len(states))
            else:
                high_or_low = np.random.choice([0, -1])
                biased_beliefs = np.zeros(len(states))
                biased_beliefs[high_or_low] = bias_level  # Assign most belief to one extreme
                # Distribute the remaining belief evenly among the other states
                remaining_belief = (1-bias_level) / (len(states) - 1)
                for j in range(len(states)):
                    if j != 0 and j != 8:
                        biased_beliefs[j] = remaining_belief
                #print(biased_beliefs)
                #print(self.beliefs[i])
                self.beliefs[i] = biased_beliefs

    def calculate_expected_belief(self, agent_beliefs):
        # Calculate expected belief as a weighted sum of states
        return np.sum(agent_beliefs * np.arange(1, 10))
    
    def calculate_total_error(self):
        errors = np.abs((self.true_rate * 10) - np.array([self.calculate_expected_belief(agent_beliefs) for agent_beliefs in self.beliefs]))
        return np.sum(errors)
    
    def update_beliefs(self, trials):
        for agent_belief in self.beliefs:
            curr_belief = agent_belief
            for _ in range(trials):
                #print(f'old agent belief : {agent_belief}')
                new_belief = np.sum(self.beliefs, axis = 0)/self.num_agents #avg across all agents
                new_belief = new_belief / np.sum(curr_belief)
                self.beliefs = np.tile(new_belief,(self.num_agents,1))
                #print(f'new agent belief : {new_belief}')
                curr_belief = new_belief

'''
#TESTING
de = DeGrootModel(10, 0.5)
#print(de.beliefs)
de.initialize_biased_beliefs(0.8)
de.update_beliefs(trials = 10)
print(de.beliefs)
print(de.calculate_total_error()/de.num_agents)
'''
    
#MAIN SIMULATION
bias_levels = [0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1]  # 11 distinct bias rates from 0 (true state) to 1 (most biased)
errors_per_bias = []
errors = {bias: [] for bias in bias_levels}  # Dictionary to store errors for each bias level

#add average over runs 
for bias in bias_levels:
    for _ in range(100):

        de = DeGrootModel(20, 0.5)
        de.initialize_biased_beliefs(bias)
        de.update_beliefs(trials = 10)
        error = de.calculate_total_error()
        errors[bias].append(error)


average_errors = {bias: np.mean(error_list) for bias, error_list in errors.items()}
print(average_errors)


# Prepare data for plotting
bias_levels_list = list(average_errors.keys())
average_errors_list = list(average_errors.values())

# Plotting the results using Seaborn
sns.set(style="whitegrid", context='talk')
plt.figure(figsize=(12, 6))
ax = sns.lineplot(x=bias_levels_list, y=average_errors_list, marker='o')
ax.set_title('Average Belief Error over Increasing Biases')
ax.set_xlabel('Bias Level')
ax.set_ylabel('Average Belief Error')
plt.show()
