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
import math
import random
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
import seaborn as sns
sns.set_theme(style="whitegrid")


class Simulation:
    def __init__(self, num_agents, num_rounds, p_listener, p_speaker):
        self.num_agents = num_agents
        self.p_listener = p_listener
        self.p_speaker = p_speaker
        self.num_rounds = num_rounds
        self.agents = [self.create_agent(i) for i in range(num_agents)]
        self.network = self.create_network(num_agents)
        self.error = None
        self.rate = 0.8  # sets the GT

    def create_agent(self, id):
        speaker_type = np.random.choice([0, 1, 2], p = self.p_speaker)   
        listener_type = np.random.choice([0, 1], p = self.p_listener)  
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
        edge = edges[0] #1 edge, randomly, one at a time
        speaker_idx, listener_idx = random.sample(edge, 2)
        speaker = self.agents[speaker_idx]
        listener = self.agents[listener_idx]
        state = np.random.choice(observations, p =setup[f'state_prob_theta_{self.rate}'].values)
        utterance = speaker.Speaker(state)
        #print(f'in state {state}, agent {speaker.agent_id} of type {speaker.speaker_type} said: {utterance}')

        listener.update_belief_after_utterance(utterance)

    #call this after run_Sim()
    def get_sum_errors(self):
        errors = 0
        for agent in self.agents:
            agent_sum = 0
            agent_belief = agent.get_belief()
            agent_beliefs = np.round(np.sum(agent_belief, axis =0),4)
            for i in range(1,10):
                agent_sum += i*agent_beliefs[i-1]
            agent_error = abs((self.rate*10)-agent_sum)
            errors += agent_error 
        return errors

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
            belief_rate = np.round(np.sum(belief, axis =0),4) 
            axes[agent_idx].bar(range(1, len(belief_rate)+1), belief_rate)
            axes[agent_idx].set_xlabel('World States')
            axes[agent_idx].set_title(f'Agent {agent_idx} of LT {agent.listener_type}')
            axes[agent_idx].set_ylim(0, 1) 

        # Hide any unused subplots
        for idx in range(self.num_agents, len(axes)):
            fig.delaxes(axes[idx])
        plt.tight_layout()
        plt.show()
    

#15 speaker ratios
test_suite_speakers = [[1, 0, 0],[.9, .05, .05], [.8, .1, .1],[.7, .15, .15], [.6, .2, .2], [.5, .25, .25], [.4, .3, .3], [.3, .35, .35], [.2, .4, .4], [.1, .45, .45], [0, .5, .5]]
#speaker ratios 'collapsed' into %arg for plot
x_labels = [x[1] + x[2] for x in test_suite_speakers]
#10 listener ratios
test_suite_listeners = [[round(1-i,1), round(i,1)] for i in np.linspace(0, 1, num=11)] 
percent_vigilant = [x[1] for x in test_suite_listeners]

#MAIN SIMULATION
#TO-DO: NEST the listener ratio testing within this loop and add speaker-ratio as different hue lines in Seaborn

mean_errors_to_plot = pd.DataFrame(columns = percent_vigilant, index = x_labels) #columns = L_V, rows = S_A
trials = 50 

for p_l in test_suite_listeners: #11, columns
    mean_errors = []
    for p_s in test_suite_speakers: #15, rows
        mean_error = 0
        for _ in range(trials):
            s = Simulation(20, 1000, p_l, p_s) #keeping listener ratio the same, iterate over speaker ratios
            s.run_simulation()
            mean_error += s.get_sum_errors()
        mean_error /= trials
        mean_errors.append(mean_error)

    mean_errors_to_plot[p_l[1]] = mean_errors



'''
#listener testing
#TO-DO: add axis labels, titles, ticks w labels etc to graphs 
l_mean_errors_to_plot = []
trials = 50 #increase n if running parallel on server
for p_l in test_suite_listeners:
    mean_error = 0
    for _ in range(trials):
        s = Simulation(20, 1000, p_l, [1/3, 1/3, 1/3]) #keeping listener ratio the same, iterate over speaker ratios
        s.run_simulation()
        mean_error += s.get_sum_errors()
    mean_error /= trials
    l_mean_errors_to_plot.append(mean_error) #may need to reverse this list if we want an ascending error plot..

plt.plot(l_mean_errors_to_plot)
plt.xticks(range(10), labels = [f'{100*x[1]}%' for x in test_suite_listeners], rotation ='vertical') 
plt.xlabel('% Vigilance of Listeners')
plt.ylabel('Error from Ground Truth')
plt.title('Network Simulation')
plt.show()
'''

#3rd set of tests: varying network structure to place vigilant listeners/arg speakers in a crafted way on the network
#initial ideas: systematically increase degree connectivity of vigilant listeners, arg speakers and observe error rate 



#PLOTTING
def plot_beliefs(df):
    sns.set_style("whitegrid")
    plt.figure(figsize=(10, 6))
    palette = sns.light_palette("navy", n_colors=len(df.columns))

    # each listener ratio is a separate line on the plot
    for i, column in enumerate(df.columns):
        sns.lineplot(x=df.index, y=df[column], label=column, color=palette[i])

    plt.xlabel('Argumentative Speaker Ratio')
    plt.ylabel('Mean Error')
    plt.title('Belief Error by Increasing Speaker Argumentativity and Listener Vigilance')
    plt.legend(title='Listener Vigilance', loc='center left', bbox_to_anchor=(1, 0.5), frameon=False)

    plt.tight_layout(rect=[0, 0, 0.85, 1])  # Adjust the layout to make space for the legend
    plt.show()

plot_beliefs(mean_errors_to_plot)
