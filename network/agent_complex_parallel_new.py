import numpy as np
import scipy as scp
from scipy.stats import poisson, norm
import random
import pandas as pd
from scipy.special import softmax
from joblib import Parallel, delayed
from matplotlib.animation import FuncAnimation


import math
import random
import matplotlib.pyplot as plt
import networkx as nx
import seaborn as sns
sns.set_theme(style="whitegrid")

#complex baseline 
setup = pd.read_csv('RSArgNet-statePrior-lookup.csv')

#complex arginfo - expected rate version
sentence_arginfo = pd.read_csv('_RSArgNet-info-argSrt-lookup.csv')
sentence_info = sentence_arginfo.set_index('sentence')[['informativity', 'argStr_expRate']]

setup['row_number'] = setup[['x_1', 'x_2', 'x_3', 'x_4', 'x_5']].values.tolist()
setup['row_number'] = setup['row_number'].astype(str)

sentence_columns = [col for col in setup.columns if '|' in col]
observations = list(setup['row_number'].values)
len_obs = len(observations) 


##HELPER FUNCTIONS
#gets truth values for each row_number in main lookup
def get_utterance_truths(row_number, dataframe):
    matching_row = dataframe.loc[row_number]
    sentence_values = {sentence: matching_row[sentence] for sentence in sentence_info}
    return sentence_values

def softmax(x, axis=0):
    e_x = np.exp(x - np.max(x, axis))
    return e_x / e_x.sum(axis=axis)

def softmax_dataframe(df):
    softmax_values = np.exp(df.values) / np.sum(np.exp(df.values), axis=1, keepdims=True)
    softmax_df = pd.DataFrame(softmax_values, index=df.index, columns=df.columns)
    return softmax_df
    
def normalize(arr, axis=0):
    """
    Normalize arr along axis
    """
    return arr / arr.sum(axis)

def normalize_dataframe(df):
    total_sum = df.sum().sum()
    normalized_df = df / total_sum
    return normalized_df


#get speaker lookup tables (pre-created in this case):
s1 = pd.read_csv('SP1_LU_probnorm_exp.csv')
s2 = pd.read_csv('SP2_LU_probnorm_exp.csv')
s3 = pd.read_csv('SP3_LU_probnorm_exp.csv')

s1['row_number'] = observations
s2['row_number'] = observations
s3['row_number'] = observations


#initialize listener parameters 
binomial_rates = [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]
speaker_types = [s1,s1,s3]
listener_likelihood_LU = np.zeros((len(speaker_types), len(binomial_rates), len(sentence_columns))) #3x9x32

# initialize listener (flat) prior beliefs -> used in Agent Init()
listener_belief = np.ones((len(speaker_types), len(binomial_rates))) * 1/len(speaker_types) * 1/len(binomial_rates)

#creating the main (pre-computed) listener lookup used in updating 
for r, rate in enumerate(binomial_rates):
    for i in range(len(sentence_columns)):
        for s,S in enumerate(speaker_types):
            speaker = S[sentence_columns[i]].values #160.000 - p(o|u) ; probabilities of each observation, given utterance  
            o_prior = setup[f'state_prob_theta_{rate}'].values #160,000 - p(o|r) ; probabilities of each observation, given rate
            listener_likelihood_LU[s,r,i] = np.dot(speaker.T, o_prior) 


a = speaker_types[1]
state = np.random.choice(observations,p=setup[f'state_prob_theta_{0.8}'].values)

#print(a.loc[a['row_number']==state][sentence_columns].values[0])

#np.random.choice(sentence_columns, p=utterance_choice_probabilities)


from scipy.special import softmax
import random 
class Agent:
    def __init__(self, agent_id, speaker_type = 0, listener_type = 0):
        self.agent_id = agent_id
        self.speaker_type = speaker_type
        self.listener_type = listener_type
        self.belief = np.ones((len(speaker_types), len(binomial_rates))) * 1/len(speaker_types) * 1/len(binomial_rates)
        if self.listener_type == 0:
            self.belief = self.belief * np.array([1,0,0])[:,np.newaxis]
            self.belief = self.belief / np.sum(self.belief)
        self.observation = None
    
    def print_types(self):
        print('speaker type:  ' + ['informative', 'arg_up', 'arg_down'][self.speaker_type])
        print('listener type: ' + ['credulous', 'vigilant'][self.listener_type]) 
       
    def Speaker(self, observation):
    
        a = speaker_types[self.speaker_type]
        utterance_choice_probabilities = a[a['row_number']==observation][sentence_columns].values[0]
        return np.random.choice(sentence_columns, p=utterance_choice_probabilities)

    def update_belief_after_utterance(self, observed_sentence): #maybe experiment with a softer form of updating? 
        idx = sentence_columns.index(observed_sentence)
        X = self.belief * listener_likelihood_LU[:,:,idx]
        
        self.belief = X / np.sum(X)
    
    def get_belief(self):
        return(self.belief)

'''
#TESTING AGENT CLASS (DYADIC)
belief = np.ones((len(speaker_types), len(binomial_rates))) * 1/len(speaker_types) * 1/len(binomial_rates)

idx = sentence_columns.index('some|some|wrong')
print(listener_likelihood_LU[:,:,idx])
x = belief * listener_likelihood_LU[:,:,idx]
print(x)
belief = x / np.sum(x)
print(np.sum(belief, axis =0))

a = Agent(1,1,0)
b = Agent(2,1,1)
a.print_types()

state = random.choice(observations) # states are strings of lists of numbers 0 -- 12, indicating which of 5 students got how many Qs rigth
print('S observed state: ' + '[2, 4, 4, 4, 5]')

utterance = a.Speaker('[2, 4, 4, 4, 5]')
print("S chose utterance: " + utterance)

a_listener_belief_initial = a.get_belief()
b_listener_belief_initial = b.get_belief()

a.update_belief_after_utterance(utterance) 
b.update_belief_after_utterance(utterance) 

a_listener_belief_new = a.get_belief()
b_listener_belief_new = b.get_belief()


print('Vigilant prior belief in world state: ' + str(np.round(np.sum(b_listener_belief_initial, axis =0),4)))
print('Vigilant posterior belief in world state: ' + str(np.round(np.sum(b_listener_belief_new, axis =0),4)))

print('Naive prior belief in world state: ' + str(np.round(np.sum(a_listener_belief_initial, axis =0),4)))
print('Naive posterior belief in world state: ' + str(np.round(np.sum(a_listener_belief_new, axis =0),4)))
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

        # Define a color map where the highest belief in the highest rate corresponds to black,
        # and the highest belief in the lowest rate corresponds to white.
        color_map = []
        for agent_belief in beliefs:
            # Assuming that the highest belief in the highest rate is the darkest color (black)
            # and the highest belief in the lowest rate is the lightest color (white).
            # Calculate the weighted average belief where the highest rate has the highest weight.
            weighted_avg_belief = np.average(agent_belief, weights=self.states)
            # Map the weighted average belief to a grayscale value
            color_value = weighted_avg_belief / max(self.states)
            color_map.append((color_value, color_value, color_value))
        
        # Draw the network
        plt.figure(figsize=(10, 8))
        pos = nx.spring_layout(self.network)
        nx.draw(self.network, pos, node_color=color_map, with_labels=True)
        plt.show()

    #forked from princeton social sheaves -editing 
    #investigating structure of all_opinion_probs - 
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


test_suite_speakers = [[1, 0, 0],[.9, .05, .05], [.8, .1, .1],[.7, .15, .15], [.6, .2, .2], [.5, .25, .25], [.4, .3, .3], [.3, .35, .35], [.2, .4, .4], [.1, .45, .45], [0, .5, .5]]
x_labels = [x[1] + x[2] for x in test_suite_speakers]

test_suite_listeners = [[round(1-i,1), round(i,1)] for i in np.linspace(0, 1, num=11)] 
percent_vigilant = [x[1] for x in test_suite_listeners]

#MAIN SIMULATION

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
        sims[0].plot_network_with_belief_colors()
        mean_error = sum(errors) / trials
        mean_errors_by_listener.append(mean_error)
    print(mean_errors_by_listener, len(mean_errors_by_listener))
    mean_errors_to_plot[vig_rate] = mean_errors_by_listener




mean_errors_to_plot.to_csv('mean_errors_to_plot18.csv')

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
