import numpy as np
import scipy as scp
from scipy.stats import poisson, norm
import random
import pandas as pd
from joblib import Parallel, delayed
from matplotlib.animation import FuncAnimation
import math
import matplotlib.pyplot as plt
import networkx as nx
import seaborn as sns
from scipy.special import softmax


'''
Brief Explainer of data/language structures:

2 main lookup files:
'sentence_arginfo': _RSArgNet-info-argSrt-lookup.csv: the main argumentativity/informativity lookup table for all 32 utterance types
'setup': RSArgNet-statePrior-lookup.csv: the main prior probability/truth table for all possibly observable samples note: the setup/arginfo files for the simple language are named w/ '..._smpl'

2 languages/experimental setups: 
simple: 1 observed number (0-10) -> 11 possible observations -> 8 possible utterances of (1 quantifier (some, all, most, none), 1 boolean (right, wrong)) (eg. 'some|right') 
(all files with the _smpl appendage belong to this language) 
complex: 5 observed numbers (0-10) -> 161,051 possible observations -> 32 possible utterances of (2 quantifiers (some, all, most, none), 1 boolean) (eg. 'some|some|right')
(all files without the _smpl appendage belong to this language)

2 ways of quantifiying argumentativity: 
expected rate: (denoted as exp_rate)
derived from log-likelihood: (denoted as argStr_for_0.8)

Speaker model: speaker types (inf, arg_up, arg_down are instantiated with set informativity / argumentativity) as follows: 
informative: phi = 1, arg = 0, alpha = 1.5 
argup: phi = 0.65, arg = 1 (polarisation), alpha = 1.5 
argdown: phi = 0.65, arg = -1 (anti-polarisation), alpha = 1.5 
Once these speaker type files are generated (50MB+ for complex case!), just read them in from csv after. 

Listener model: listener types (vigilant, credulous) a belief is held as an initially flat 3x9 row stochastic matrix across the 9 distinct world rates and 3 speaker types. 
Vigilant listeners marginalize uncertainty across the 3 speaker types, the (160,000 or 11, depending on language) observations, and the 9 world rates, while credulous listeners marginalize while naively maintaining beliefs in only informative speakers (behavior for all 3 parameters can be observed at the utterance level).
'''


#complex baseline 
setup = pd.read_csv('data/RSArgNet-statePrior-lookup.csv')

#complex arginfo - expected rate version
sentence_arginfo = pd.read_csv('data/RSArgNet-infor-argSrt-lookup.csv')
sentence_info = sentence_arginfo.set_index('sentence')[['informativity', 'argStr_expRate']]

setup['row_number'] = setup[['x_1', 'x_2', 'x_3', 'x_4', 'x_5']].values.tolist()
setup['row_number'] = setup['row_number'].astype(str)

sentence_columns = [col for col in setup.columns if '|' in col]
observations = list(setup['row_number'].values)
len_obs = len(observations) 

''' #SIMPLE LANGUAGE FILES

#simple baseline 

setup = pd.read_csv('RSArgNet-statePrior-lookup_smpl.csv')

#simple arginfo
sentence_arginfo = pd.read_csv('RSArgNet-infor-argSrt-lookup_smpl.csv')
sentence_info = sentence_arginfo.set_index('sentence')[['informativity', 'argStr_expRate']]

setup['row_number'] = setup['x_1'].values.tolist()
setup['row_number'] = setup['row_number'].astype(str)

sentence_columns = [col for col in setup.columns if '|' in col]
observations = list(setup['row_number'].values)
len_obs = len(observations) 

'''

'''# EXTENDED LANGUAGE FILES(simple)
setup = pd.read_csv('RSArgNet-statePrior-ext-lookup.csv')

#extended arginfo
sentence_arginfo = pd.read_csv('RSArgNet-infor-argSrt-ext-lookup.csv')
sentence_info = sentence_arginfo.set_index('sentence')[['informativity', 'argStr_expRate']]

setup['row_number'] = setup[['x_1', 'x_2', 'x_3', 'x_4', 'x_5']].values.tolist()
setup['row_number'] = setup['row_number'].astype(str)

sentence_columns = [col for col in setup.columns if '|' in col]
observations = list(setup['row_number'].values)
len_obs = len(observations) 
'''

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

def create_speaker_lookup(df, phi, alpha = 10, arg = 1):
    df_short = df[sentence_columns]
    for sentence in sentence_info.index:
        informativity = sentence_info.loc[sentence, 'informativity']
        argumentativity = sentence_info.loc[sentence, 'argStr_expRate']
        if arg == -1:
            argumentativity = 1 - argumentativity #flip the polarisation of the speaker's utilities 
        df_short[sentence] = alpha*(np.log(df_short[sentence]) + phi * informativity + (1 - phi) * argumentativity) #main utility tradeoff 
    return df_short

SP1_LU  = create_speaker_lookup(setup, phi = 1)
SP2_LU = create_speaker_lookup(setup, phi = .05, arg = 1)
SP3_LU = create_speaker_lookup(setup, phi = .05, arg = -1) 


# NORMALIZED speaker probability lookups
s1 = softmax_dataframe(SP1_LU)
s2 = softmax_dataframe(SP2_LU)
s3 = softmax_dataframe(SP3_LU)

#adding observation types 
s1['row_number'] = observations
s2['row_number'] = observations
s3['row_number'] = observations

 #initialize listener parameters 
binomial_rates = [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]
speaker_types = [s1,s2,s3]

'''
#LISTENER TABLE CREATION
'''

def create_listener_lookup():

    listener_likelihood_LU = np.zeros((len(speaker_types), len(binomial_rates), len(sentence_columns))) #3x9x32

    #creating the main (pre-computed) listener lookup used in updating 
    for r, rate in enumerate(binomial_rates):
        for i in range(len(sentence_columns)):
            for s,S in enumerate(speaker_types):
                speaker = S[sentence_columns[i]].values #160.000 - p(o|u) ; probabilities of each observation, given utterance  
                o_prior = setup[f'state_prob_theta_{rate}'].values #160,000 - p(o|r) ; probabilities of each observation, given rate
                listener_likelihood_LU[s,r,i] = np.dot(speaker.T, o_prior) 
    return listener_likelihood_LU

listener_likelihood_LU = create_listener_lookup()

#AGENT CLASS - speaker and listener functions for interpreting observation o as utterance u given speaker type (s)
# speaker types  ::: 0 informative, 1 arg up, 2 arg down
# listener types ::: 0 credulous, 1 vigilant
#add [0] index to utterance_choice_probabilities lines for complex language 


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
        self.diffs = []
    
    def print_types(self):
        speaker_type = ['informative', 'arg_up', 'arg_down'][self.speaker_type]
        listener_type = ['credulous', 'vigilant'][self.listener_type]
        return speaker_type, listener_type
       
    def Speaker(self, observation):
    
        a = speaker_types[self.speaker_type]
        utterance_choice_probabilities = a[a['row_number']==observation][sentence_columns].values[0]
        return np.random.choice(sentence_columns, p=utterance_choice_probabilities)

    def update_belief_after_utterance(self, observed_sentence):
        idx = sentence_columns.index(observed_sentence)
        init_mean = self.get_mean_belief()
        X = self.belief * listener_likelihood_LU[:,:,idx]
        self.belief = X / np.sum(X)
        end_mean = self.get_mean_belief()
        diff = np.abs(end_mean-init_mean)
        self.diffs.append(diff)
    
        
    
    def get_mean_belief(self):
        mean_belief = 0
        if self.listener_type == 0: 
            agent_belief = self.get_belief()[0]
        else:
            agent_belief = np.sum(self.get_belief(), axis =0)
        for i in range(1,10): 
            mean_belief += i*agent_belief[i-1]
        return mean_belief
            
    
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