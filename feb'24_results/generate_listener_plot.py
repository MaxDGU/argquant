import numpy as np
import scipy as scp
from scipy.stats import poisson, norm
import random
import pandas as pd
from scipy.special import softmax
from joblib import Parallel, delayed

import math
import random
import matplotlib.pyplot as plt
import networkx as nx
import seaborn as sns
sns.set_theme(style="whitegrid")

#simple baseline 
setup = pd.read_csv('RSArgNet-statePrior-lookup.csv')

#simple arginfo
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
s1 = pd.read_csv('SP1_LU_probnorm.csv')
s2 = pd.read_csv('SP2_LU_probnorm.csv')
s3 = pd.read_csv('SP3_LU_probnorm.csv')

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
            #listener_likelihood[r,i] = 1/len(binomial_rates) * np.sum( np.array([o_prior[o] * speaker[o] for o in range(len(observations))]))
            listener_likelihood_LU[s,r,i] = np.dot(speaker.T, o_prior) 


#a = speaker_types[1]
#state = np.random.choice(observations,p=setup[f'state_prob_theta_{0.8}'].values)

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
        #print(a[a['row_number']==observation][sentence_columns].values)
        utterance_choice_probabilities = a[a['row_number']==observation][sentence_columns].values[0]
        return np.random.choice(sentence_columns, p=utterance_choice_probabilities)

    def update_belief_after_utterance(self, observed_sentence): #maybe experiment with a softer form of updating? 
        idx = sentence_columns.index(observed_sentence)
        X = self.belief * listener_likelihood_LU[:,:,idx]
        self.belief = X / np.sum(X)
    
    def get_belief(self):
        return(self.belief)

#TESTING LISTENERS 

arg_ordered_utterances = list(sentence_arginfo.sort_values(by=['argStr_expRate'])['sentence'].values)

#listener: vig vs cred comparison
#all utterances
beliefs_vig = []
beliefs_cred = []
num_runs = 10
for u in arg_ordered_utterances:
    mean_creds = 0
    mean_vigs = 0
    for i in range(num_runs): #average over runs
        cred = Agent(1,2,0)
        vig = Agent(2,2,1)

        cred_init = cred.get_belief()
        vig_init = np.sum(vig.get_belief(), axis =0)
        
        cred.update_belief_after_utterance(u)
        vig.update_belief_after_utterance(u)

        cred_new = cred.get_belief()[0]
        vig_new = np.sum(vig.get_belief(), axis =0)

        exp_cred = 0
        exp_vig = 0
        for i in range(1,10): #get mean belief
            exp_cred += i*cred_new[i-1]
            exp_vig += i*vig_new[i-1]

        mean_creds += exp_cred
        mean_vigs += exp_vig
    mean_creds/=num_runs
    mean_vigs/=num_runs

    beliefs_cred.append(mean_creds)
    beliefs_vig.append(mean_vigs)

#print(beliefs_vig)
#print(beliefs_cred)



# Your x-coordinates are the string labels for each utterance
x_labels = arg_ordered_utterances

# Constructing a DataFrame for Seaborn
data = {
    'Utterance': x_labels * 2,  # Each utterance label repeated for both listener types
    'Expected Belief': beliefs_cred + beliefs_vig,  # Beliefs for both listeners concatenated
    'Listener Type': ['Credulous'] * len(beliefs_cred) + ['Vigilant'] * len(beliefs_vig)  # Labels for listener types
}

df = pd.DataFrame(data)

# Plotting with Seaborn
sns.set(style="whitegrid")
plt.figure(figsize=(10, 6))
ax = sns.lineplot(data=df, x='Utterance', y='Expected Belief', hue='Listener Type', marker='o')
plt.xticks(rotation=90)  # Rotate the x-axis labels to fit them nicely
plt.tight_layout()  # Adjust the layout so everything fits without overlap
plt.show()
