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


##HELPER FUNCTIONS
#gets truth values for each row_number in main lookup
def get_utterance_truths(row_number, dataframe):
    matching_row = dataframe.loc[row_number]
    sentence_values = {sentence: matching_row[sentence] for sentence in sentence_info}
    return sentence_values

def softmax_dataframe(df):
    df = df.fillna(0)  # Replace NaN values with zeros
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


binomial_rates = [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]


#AGENT CLASS - speaker and listener functions for interpreting observation o as utterance u given speaker type (s)
# speaker types  ::: 0 informative, 1 arg up, 2 arg down
# listener types ::: 0 credulous, 1 vigilant
#add [0] index to utterance_choice_probabilities lines for complex language 


class Agent:
    def __init__(self, agent_id, speaker_types, listener_LU, speaker_type = 0, listener_type = 0):
        self.agent_id = agent_id
        self.speaker_type = speaker_type
        self.listener_type = listener_type
        self.speaker_types = speaker_types
        self.belief = np.ones((len(self.speaker_types), len(binomial_rates))) * 1/len(self.speaker_types) * 1/len(binomial_rates)

        if self.listener_type == 0:
            self.belief = self.belief * np.array([1,0,0])[:,np.newaxis]
        self.belief = self.belief / np.sum(self.belief)
        self.observation = None
        
        self.listener_LU = listener_LU 
        self.diffs = []
    
    def print_types(self):
        speaker_type = ['informative', 'arg_up', 'arg_down'][self.speaker_type]
        listener_type = ['credulous', 'vigilant'][self.listener_type]
        return speaker_type, listener_type
       
    def Speaker(self, observation):
        if observation == '[0,0,0,0,0]':
            return np.random.choice(['all|all|wrong', 'all|some|wrong', 'all|none|right', 'none|some|right', 'none|all|right'], p = [1/5, 1/5, 1/5, 1/5, 1/5])
        if observation == '[10,10,10,10,10]':
            return np.ranom.choice(['all|all|right', 'all|some|right', 'all|none|wrong', 'none|all|wrong', 'none|some|wrong'], p = [1/5, 1/5, 1/5, 1/5, 1/5])
            
        a = self.speaker_types[self.speaker_type]
        utterance_choice_probabilities = a[a['row_number']==observation][sentence_columns].values[0]
        utterance_choice_probabilities = [0 if math.isnan(x) else x for x in utterance_choice_probabilities] #TODO fix - maybe softmax exponentiation error 
        if sum(utterance_choice_probabilities) == 0: #TODO fix, always happens at 0,0,0,0,0 and 10,10,10,10,10
            print(f'oops - 0 probability happened w/ speaker type {self.speaker_type} on observation {observation}. The probability was {utterance_choice_probabilities}')
            utterance_choice_probabilities = softmax(utterance_choice_probabilities)

        return np.random.choice(sentence_columns, p=utterance_choice_probabilities)

    
    
    def update_belief_after_utterance(self, observed_sentence):
        idx = sentence_columns.index(observed_sentence)
        init_mean = self.get_mean_belief()
        X = self.belief * self.listener_LU[:,:,idx]
        self.belief = X / np.sum(X)
        
        #for tracking belief change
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
