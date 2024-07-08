import numpy as np
import scipy as scp
from scipy.stats import poisson, norm
import random
import pandas as pd
from scipy.special import softmax

import math
import random
import matplotlib.pyplot as plt
import networkx as nx
import seaborn as sns
sns.set_theme(style="whitegrid")

from joblib import Parallel, delayed
from agent import *
from Simulation import *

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


#SPEAKER TABLE CREATION: generating speaker's utilities based on types for each utterance 

#TO CHANGE LANGUAGES/SPEAKER_TYPES:
#add '_smpl' to file names to change languages
#change arg to {0: informative, 1: argup, -1: argdown}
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

#dropping useless column
##SP1_LU = SP1_LU.drop('Unnamed: 0', axis =1)
##SP2_LU = SP2_LU.drop('Unnamed: 0', axis =1)
#SP3_LU = SP3_LU.drop('Unnamed: 0', axis =1)

# NORMALIZED speaker probability lookups
s1 = softmax_dataframe(SP1_LU)
s2 = softmax_dataframe(SP2_LU)
s3 = softmax_dataframe(SP3_LU)
#adding observation types 
s1['row_number'] = observations
s2['row_number'] = observations
s3['row_number'] = observations

#optional, save to dir
#s1.to_csv('data/SP1_LU_probnorm_exp_phi.1.csv')
#s2.to_csv('data/SP2_LU_probnorm_exp_phi.1.csv')
#s3.to_csv('data/SP3_LU_probnorm_exp_phi.1.csv')



########SPEAKER TEST#########
#Agent(id, speaker, listener)
#speaker types  ::: 0 informative, 1 arg up, 2 arg down
#listener types ::: 0 credulous, 1 vigilant

binomial_rates = [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]
speaker_types = [s1,s2,s3]

#give an ambiguous observation
observation = '[1, 0, 0, 0, 0]'


#first, test an arg_up agent
s_type = 1
arg_up = Agent(1,s_type,1) 
arg_up.print_types()

print('arg_up observed: ' + observation)
s_t = speaker_types[s_type]
prob = s_t[s_t['row_number']==observation][sentence_columns]
row = prob.iloc[0]

#only consider possible (true) utterances
filtered_row = row[row > 0]

#argup plot of production probabilities
plt.figure(figsize=(10, 6))
filtered_row.plot(kind='bar')
plt.xlabel('Sentence')
plt.ylabel('Probability')
plt.title('Argup Probability of Possible Sentences given: ' + observation)
plt.xticks(rotation=90)  
plt.tight_layout()
plt.show()


#now, compare an arg_down speaker
s_type = 2
arg_down = Agent(2,s_type,1) 
arg_down.print_types()

s_t = speaker_types[s_type]
prob = s_t[s_t['row_number']==observation][sentence_columns]

row = prob.iloc[0]

# Filter out columns with zero probabilities
filtered_row = row[row > 0]

#argdown plot 
plt.figure(figsize=(10, 6))
filtered_row.plot(kind='bar')
plt.xlabel('Sentence')
plt.ylabel('Probability')
plt.title('Argdown Probability of Possible Sentences given: ' + observation)
plt.xticks(rotation=90)  # Rotate labels to fit long sentences
plt.tight_layout()
plt.show()



#now, compare an inf speaker
s_type = 0
arg_down = Agent(2,s_type,1) 
arg_down.print_types()

s_t = speaker_types[s_type]
prob = s_t[s_t['row_number']==observation][sentence_columns]

row = prob.iloc[0]

# Filter out columns with zero probabilities
filtered_row = row[row > 0]

#argdown plot 
plt.figure(figsize=(10, 6))
filtered_row.plot(kind='bar')
plt.xlabel('Sentence')
plt.ylabel('Probability')
plt.title('Informative Probability of Possible Sentences given: ' + observation)
plt.xticks(rotation=90)  # Rotate labels to fit long sentences
plt.tight_layout()
plt.show()

'''

####LISTENER TEST####

#ambiguous utterance 
utterance = 'all|some|right'
a = Agent(1,2,0) #cred
b = Agent(2,2,1) #vig
#listener test
a_listener_belief_initial = a.get_belief()
b_listener_belief_initial = b.get_belief()

a.update_belief_after_utterance(utterance) 
b.update_belief_after_utterance(utterance) 

a_listener_belief_new = a.get_belief()
b_listener_belief_new = b.get_belief()


#Plotting vigilant vs credulous rate beliefs
sums = b_listener_belief_new.sum(axis=1)
max_vector_index = np.argmax(sums)
#beliefs = b_listener_belief_new[max_vector_index]

beliefs = np.sum(b_listener_belief_new, axis=0)

plt.figure(figsize=(10, 6))
plt.bar(binomial_rates, beliefs, width=0.1, align='center')
plt.xlabel('Rates')
plt.ylabel('Total Belief Probability')
plt.title('Vigilant Listener\'s Rate Beliefs')
plt.xticks(binomial_rates, labels=[f"{rate:.1f}" for rate in binomial_rates])
plt.grid(True)
plt.show()


#cred

total_beliefs = np.sum(a_listener_belief_new, axis=0)

plt.figure(figsize=(10, 6))
plt.bar(binomial_rates, total_beliefs, width=0.1, align='center')
plt.xlabel('Rates')
plt.ylabel('Total Belief Probability')
plt.title('Credulous Listener\'s Rate Beliefs')
plt.xticks(binomial_rates, labels=[f"{rate:.1f}" for rate in binomial_rates])
plt.grid(True)
plt.show()
'''
