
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
sns.set_theme(style="whitegrid")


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
    def __init__(self, num_agents, num_rounds, p_listener, p_speaker):
        self.num_agents = num_agents
        self.p_listener = p_listener
        self.p_speaker = p_speaker
        self.rounds = num_rounds
        self.agents = [self.create_agent(i) for i in range(num_agents)]
        self.network = self.create_network(num_agents)
        self.rate = 0.5  # sets the GT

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

    def draw_network(self):
        pos = nx.spring_layout(self.network) 
        nx.draw(self.network, pos, with_labels=True)

        labels = nx.get_edge_attributes(self.network, 'weight')
        nx.draw_networkx_edge_labels(self.network, pos, edge_labels=labels)
        plt.show()

    def run_simulation(self):
        #error = 0
        for _ in range(self.rounds):
            self.simulate_round()
        return self.get_sum_errors()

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
        # Get the beliefs from all agents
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

    #forked from princeton social sheaves -editing 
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


#Create a full suite of all possible speaker type and listener type ratios 
test_suite_speakers = [[1, 0, 0],[.9, .05, .05], [.8, .1, .1],[.7, .15, .15], [.6, .2, .2], [.5, .25, .25], [.4, .3, .3], [.3, .35, .35], [.2, .4, .4], [.1, .45, .45], [0, .5, .5]]
x_labels = [x[1] + x[2] for x in test_suite_speakers]

test_suite_listeners = [[round(1-i,1), round(i,1)] for i in np.linspace(0, 1, num=11)] 
percent_vigilant = [x[1] for x in test_suite_listeners]

'''
MAIN SIMULATION
Running N averaged simulations with n rounds for each speaker/listener type ratio. 
Run in parallel for optimized efficiency. 
'''

trials = 1000

mean_errors_to_plot = pd.DataFrame(columns = percent_vigilant, index = x_labels) 
for p_l in test_suite_listeners:
    vig_rate = p_l[1]
    mean_errors_by_listener = []
    for p_s in test_suite_speakers:
        sims = [Simulation(10, 1000, p_l, p_s) for _ in range(trials)] 
        #print([agent.print_types() for agent in sims[0].agents])
        #print(p_l)
        with Parallel(n_jobs=-1) as parallel:
            delayed_funcs = [delayed(lambda x:x.run_simulation())(sim) for sim in sims]
            errors = parallel(delayed_funcs)
        #plot sims here
        mean_error = sum(errors) / trials
        mean_errors_by_listener.append(mean_error)
    print(mean_errors_by_listener, len(mean_errors_by_listener))
    mean_errors_to_plot[vig_rate] = mean_errors_by_listener

#save results of the errors for each speaker/listener ratio, for plotting/analysis
mean_errors_to_plot.to_csv('mean_errors_to_plot18.csv')

#plotting the above CSV to see Belief Error by Increasing Speaker Argumentativity and Listener Vigilance
def plot_beliefs(df):
    df = df.drop('Unnamed: 0', axis=1)
    sns.set_style("whitegrid")
    plt.figure(figsize=(10, 6))
    palette = sns.light_palette("navy", n_colors=len(df.columns))

    # each listener ratio is a separate line on the plot
    for i, column in enumerate(df.columns):
        sns.lineplot(x=x_labels, y=df[column], label=column, color=palette[i])

    plt.xlabel('Argumentative Speaker Ratio')
    plt.ylabel('Mean Belief Error')
    plt.title('Belief Error by Increasing Speaker Argumentativity and Listener Vigilance')
    plt.legend(title='Listener Vigilance', loc='center left', bbox_to_anchor=(1, 0.5), frameon=False)

    plt.tight_layout(rect=[0, 0, 0.85, 1])  # Adjust the layout to make space for the legend
    plt.show()
    plt.savefig('mean_errors_18.png')

#plot_beliefs(mean_errors_to_plot)
mean_errors_to_plot = pd.read_csv('mean_errors_to_plot18.csv')
plot_beliefs(mean_errors_to_plot)

'''
simulation = Simulation(num_agents=10, num_rounds=200, p_listener=[0.5, 0.5], p_speaker=[1/3,1/3, 1/3])
simulation.create_network(num_agents=10)  # Make sure the network and agents are created
simulation.plot_network_with_belief_colors()
'''
