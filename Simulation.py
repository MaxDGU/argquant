#network simulation
#SETUP
#vary ratio of vigilant listeners and of arg speakers - start w/ 20 agents
# speaker types  ::: 0 informative, 1 arg up, 2 arg down
# listener types ::: 0 credulous, 1 vigilant
#sampling edges and randomly choosing a speaker/listener dyad
#running this 1000 times or so...plotting beliefs at the end

#PLOTTING
#1) beliefs over 'trials' - bar charts, beliefs in 9 world states after full simulation 



import numpy as np
import random
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx

class Simulation:
    def __init__(self, num_agents, num_rounds):
        self.num_agents = num_agents
        self.num_rounds = num_rounds
        self.agents = [self.create_agent(i) for i in range(num_agents)]
        self.network = self.create_network(num_agents)

    def create_agent(self, id):
        speaker_type = np.random.choice([0, 1, 2], p = [.6, .2, .2])   
        listener_type = np.random.choice([0, 1], p = [.75, .25])  
        return Agent(id, speaker_type, listener_type)

    def create_network(self, num_agents):
        G = nx.erdos_renyi_graph(num_agents, 0.75) 
        self.network = G
        for idx, agent in enumerate(self.agents):
            self.network.nodes[idx]['agent'] = agent
        return G

    def draw_network(self):
        pos = nx.spring_layout(self.network) 
        nx.draw(self.network, pos, with_labels=True)

        labels = nx.get_edge_attributes(self.network, 'weight')
        nx.draw_networkx_edge_labels(self.network, pos, edge_labels=labels)
        plt.show()

    def run_simulation(self):
        for _ in range(self.num_rounds):
            self.simulate_round()

    def simulate_round(self):
        #ground truth = 0.8
        edges = list(self.network.edges)
        random.shuffle(edges)
        for edge in edges:
            speaker_idx, listener_idx = random.sample(edge, 2)
            speaker = self.agents[speaker_idx]
            listener = self.agents[listener_idx]
            state = np.random.choice(observations, p =setup['state_prob_theta_0.8'].values) #this line sets the GT
            utterance = speaker.Speaker(state)
            #print(f'in state {state}, agent {speaker.agent_id} of type {speaker.speaker_type} said: {utterance}')

            listener.update_belief_after_utterance(utterance)


    def visualize_beliefs(self):

        # Determine the number of rows and columns for the subplot grid
        num_columns = min(self.num_agents, 4)
        num_rows = self.num_agents // num_columns + (self.num_agents % num_columns > 0)

        fig, axes = plt.subplots(num_rows, num_columns, figsize=(num_columns * 5, num_rows * 5))

        # Flatten axes array for easy indexing
        axes = axes.flatten()

        # Create a bar chart for each agent in the appropriate subplot
        for agent_idx, agent in enumerate(self.agents):
            belief = agent.get_belief()
            belief_rate = np.round(np.sum(belief, axis =0),4) #ensure this is being summed the right way
            axes[agent_idx].bar(range(1, len(belief_rate)+1), belief_rate)
            axes[agent_idx].set_xlabel('World States')
            axes[agent_idx].set_title(f'Agent {agent_idx} of LT {agent.listener_type}')
            axes[agent_idx].set_ylim(0, 1)  # Assuming beliefs are probabilities

        # Hide any unused subplots
        for idx in range(self.num_agents, len(axes)):
            fig.delaxes(axes[idx])

        plt.tight_layout()
        plt.show()
    
          
s1 = Simulation(10, 100)
s1.run_simulation()
s1.visualize_beliefs()
s1.draw_network()
