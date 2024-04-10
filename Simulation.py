
import numpy as np
import scipy as scp
from scipy.stats import poisson, norm
import pandas as pd
from scipy.special import softmax
from joblib import Parallel, delayed
from matplotlib.animation import FuncAnimation
from agent import *
import math
import random
import matplotlib.pyplot as plt
import networkx as nx
import seaborn as sns


'''
Simulation Overview: 
We construct a Erdos-Renyi-Gilbert network of RSA agents instantiating the RSA protocols inherited from the agent class. 
We initialize 20 agents as nodes on the graph, with connection probability = 0.9. Dyadic interactions are simulated randomly, 
over 1000 rounds, one at a time between neighboring agents. In each round, we randomly sample a graph edge and assign a speaker role and a listener role 
to each agent on the edge’s vertices. The speaker observes a sample randomly generated from the probability distribution informed by the world rate, 
which is fixed at the beginning of the simulation (we set r = 0.5). According to the RSA model defined in Agent.py, the speaker then selects an utterance 
from their softmax utilities, given the rate. This utterance is passed to the listener, who then updates their beliefs across world rates 
and (if vigilant) speaker types based on the informational and argumentative content of the utterance, as shown above. 
The final posterior beliefs are stored in each agents memory and measured against the ground truth after simulation results have been averaged.
'''

class Simulation:
    def __init__(self, rate, num_agents, num_rounds, p_listener, p_speaker):
        self.num_agents = num_agents
        self.p_listener = p_listener
        self.p_speaker = p_speaker
        self.rounds = num_rounds
        self.agents = [self.create_agent(i) for i in range(num_agents)]
        self.network = self.create_network(num_agents)
        self.rate = rate  # sets the GT 

    def create_agent(self, id):
        speaker_type = np.random.choice([0, 1, 2], p = self.p_speaker)   
        listener_type = np.random.choice([0, 1], p = self.p_listener)  
        return Agent(id, speaker_type, listener_type)

    def create_network(self, num_agents):
        G = nx.erdos_renyi_graph(num_agents, 0.9) 
        self.network = G
        for idx, agent in enumerate(self.agents):
            self.network.nodes[idx]['agent'] = agent
        return G

    def draw_network_colored(self):
        speaker_colors = {
            'informative': 'lightblue',
            'arg_up': 'lightgreen',
            'arg_down': 'salmon'
        }

        # Set up the plot
        plt.figure(figsize=(10, 10))
        pos = nx.spring_layout(self.network)  # or any other layout
        
        # Draw each node with color based on the speaker type and label based on listener type
        for node in self.network.nodes(data=True):
            agent = node[1]['agent']
            nx.draw_networkx_nodes(self.network, pos, nodelist=[node[0]],
                                   node_color= speaker_colors[agent.print_types()[0]],
                                   label=agent.print_types()[1])

        # Draw edges and labels
        nx.draw_networkx_edges(self.network, pos)
        listener_labels = {}
        for i, node in enumerate(self.network):
            listener_labels[node] = str(self.network.nodes[node]['agent'].print_types()[1][0]) + str(i+1)
       
        # Use custom labels with draw_networkx_labels to display them on the nodes
        nx.draw_networkx_labels(self.network, pos, labels=listener_labels, font_size=8)
        

        # Create a legend for the speaker types
        legend_labels = [plt.Line2D([0], [0], color=color, lw=4, label=speaker_type)
                         for speaker_type, color in speaker_colors.items()]
        plt.legend(handles=legend_labels, loc='best')

        # Display the plot
        plt.axis('off')
        plt.show()

    def draw_network(self):
        pos = nx.spring_layout(self.network) 
        nx.draw(self.network, pos, with_labels=True)

        labels = nx.get_edge_attributes(self.network, 'weight')
        nx.draw_networkx_edge_labels(self.network, pos, edge_labels=labels)
        plt.show()

    def run_simulation(self):
        mean_beliefs_total = []
        for i in range(self.rounds):
            self.simulate_round()
            if i%10 == 0:
                mean_beliefs_total.append(self.get_mean_beliefs()) #returns a n(agent)-dim list 
        return mean_beliefs_total

    def simulate_round(self):
        edges = list(self.network.edges)
        random.shuffle(edges)
        edge = edges[0] #1 edge, randomly, one at a time
        speaker_idx, listener_idx = random.sample(edge, 2)
        speaker = self.agents[speaker_idx]
        listener = self.agents[listener_idx]
        a = [x for x in range(len(observations))]
        state_idx = np.random.choice(a, p=setup[f'state_prob_theta_{self.rate}'].values)
        state = observations[state_idx]
        utterance = speaker.Speaker(state)
        #update, get errors after all updating is done
        listener.update_belief_after_utterance(utterance)
    
    def plot_network_with_belief_colors(self):
        beliefs = np.array([np.sum(agent.get_belief(), axis =0) for agent in self.agents])
        color_map = []
        for agent_belief in beliefs:
            weighted_avg_belief = np.average(agent_belief, weights=self.states)
            color_value = weighted_avg_belief / max(self.states)
            color_map.append((color_value, color_value, color_value))
        
        plt.figure(figsize=(10, 8))
        pos = nx.spring_layout(self.network)
        nx.draw(self.network, pos, node_color=color_map, with_labels=True)
        plt.show()


    def plot_opinion_dynamics(self, all_opinion_probs):

        G = self.network
        pos = nx.nx_agraph.graphviz_layout(G)

        min_x = min([pos[node][0] for node in G.nodes()])
        max_x = max([pos[node][0] for node in G.nodes()])
        min_y = min([pos[node][1] for node in G.nodes()])
        max_y = max([pos[node][1] for node in G.nodes()])

        T = all_opinion_probs.shape[0]
        
        fig, ax = plt.subplots()
        cmap = plt.get_cmap('viridis', all_opinion_probs.shape[-1])
        colors = [cmap(i) for i in range(cmap.N)]

        def update(itr: int):

            ax.clear()

            opinion_probs = all_opinion_probs[itr]
            for node in G.nodes():
                ax.pie(opinion_probs[node], 
                        center=pos[node],
                        radius=10, 
                        colors=colors)

            nx.draw_networkx_edges(G, ax=ax, pos=pos)

            ax.set_xlim([min_x, max_x])
            ax.set_ylim([min_y, max_y])

            ax.set_title(f"Iter {itr}")

        ani = FuncAnimation(fig, update, frames=T, interval=50, repeat=True)

        ani.save('opinion_dynamics.gif')
 
    #error per agent
    def get_sum_errors(self):
        mean_error = 0
        for agent in self.agents:
            agent_sum = 0
            if agent.listener_type == 0: 
                agent_belief = agent.get_belief()[0]
            else:
                agent_belief = np.sum(agent.get_belief(), axis =0)
            #print(agent.get_belief(), agent.listener_type)
            #print(agent_belief, len(agent_belief))
            for i in range(1,10): 
                agent_sum += i*agent_belief[i-1]
            agent_error = abs((self.rate*10)-agent_sum)
            mean_error += agent_error 
        return mean_error

    def get_mean_beliefs(self):
        mean_beliefs = []
        for agent in self.agents:
            mean_belief = 0
            if agent.listener_type == 0: 
                agent_belief = agent.get_belief()[0]
            else:
                agent_belief = np.sum(agent.get_belief(), axis =0)
                
            for i in range(1,10): 
                mean_belief += i*agent_belief[i-1]
            
            mean_beliefs.append(mean_belief)
        return mean_beliefs

'''
#TESTING SIMULATION CLASS 
test_suite_speakers = [[1, 0, 0],[.9, .05, .05], [.8, .1, .1],[.7, .15, .15], [.6, .2, .2], [.5, .25, .25], [.4, .3, .3], [.3, .35, .35], [.2, .4, .4], [.1, .45, .45], [0, .5, .5]]
test_suite_listeners = [[round(1-i,1), round(i,1)] for i in np.linspace(0, 1, num=11)] 
#print(test_suite_listeners[2], test_suite_listeners[2])
sim1 = Simulation(5, 200, test_suite_listeners[6], test_suite_speakers[5])
sim2 = Simulation(10, 200, test_suite_listeners[6], test_suite_speakers[5])

sims = [sim1, sim2]
with Parallel(n_jobs=-1) as parallel:
    delayed_funcs = [delayed(lambda x:x.run_simulation())(sim) for sim in sims]
    errors = parallel(delayed_funcs)

print(errors)
#err = s.run_simulation()
#print(err)
#for agent in s.agents:
  #  print(np.round(np.sum(agent.belief, axis =0),4), agent.listener_type)
'''
