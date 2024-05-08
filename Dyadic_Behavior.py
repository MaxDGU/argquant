#Dyadic Behavior 

from agent import *
from marginalized_beliefs import *


def create_listener_lookup(speaker_types):
        listener_likelihood_LU = np.zeros((len(speaker_types), len(binomial_rates), len(sentence_columns))) #3x9x32
        #creating the main (pre-computed) listener lookup used in updating 
        for r, rate in enumerate(binomial_rates):
            for i in range(len(sentence_columns)):
                for s,S in enumerate(speaker_types):
                    speaker = S[sentence_columns[i]].values #160.000 - p(o|u) ; probabilities of each observation, given utterance  
                    o_prior = setup[f'state_prob_theta_{rate}'].values #160,000 - p(o|r) ; probabilities of each observation, given rate
                    listener_likelihood_LU[s,r,i] = np.dot(speaker.T, o_prior) 
        return listener_likelihood_LU

speaker_types = create_speaker_lookups(alpha = 10) #fix alpha in the dyadic setting 
listener_LU = create_listener_lookup(speaker_types=speaker_types)

########speaker test#########
#Agent(id, speaker, listener)
#speaker types  ::: 0 informative, 1 arg up, 2 arg down
#listener types ::: 0 credulous, 1 vigilant


#fix a given ambiguous observation
observation = '[3, 4, 4, 4, 2]'

speaker_indices = {0: 'informative', 1: 'arg_up', 2: 'arg_down'}
#loop this over speakers, generate plots in loop
for index, type in speaker_indices.items():
    s_type = index
    a = Agent(index, speaker_types, listener_LU=listener_LU, speaker_type=s_type, listener_type = 1) 

    s_t = speaker_types[index]
    prob = s_t[s_t['row_number']==observation][sentence_columns]
    row = prob.iloc[0]
    #only consider possible (true) utterances
    filtered_row = row[row > 0]

    #plot
    plt.figure(figsize=(10, 6))
    filtered_row.plot(kind='bar')
    plt.xlabel('Sentence')
    plt.ylabel('Probability')
    plt.title('Argup Probability of Possible Sentences')
    plt.xticks(rotation=90)  # Rotate labels to fit long sentences
    plt.tight_layout()
    plt.show()




######LISTENER TESTS######


#numerical observations, followed by bar charts 
#fix a given ambiguous utterance 
utterance = 'some|some|right'
a = Agent(1, speaker_types, listener_LU=listener_LU, speaker_type=s_type, listener_type = 0)  #cred
b = Agent(2, speaker_types, listener_LU=listener_LU, speaker_type=s_type, listener_type = 1)  #vig
#listener test
a_listener_belief_initial = a.get_belief()
b_listener_belief_initial = b.get_belief()

a.update_belief_after_utterance(utterance) 
b.update_belief_after_utterance(utterance) 

a_listener_belief_new = a.get_belief()
b_listener_belief_new = b.get_belief()

#collapse naive listener (who only contains beliefs about 1 type of speaker), but not vigilant
print('Vigilant prior belief in world state: ' + str(b_listener_belief_initial))
print('Vigilant posterior belief in world state: ' + str(b_listener_belief_new))

print('Credulous prior belief in world state: ' + str(np.round(np.sum(a_listener_belief_initial, axis =0),4)))
print('Credulous posterior belief in world state: ' + str(np.round(np.sum(a_listener_belief_new, axis =0),4)))

#Plotting vigilant vs credulous rate beliefs
sums = b_listener_belief_new.sum(axis=1)
max_vector_index = np.argmax(sums)
max_vector = b_listener_belief_new[max_vector_index]


plt.figure(figsize=(10, 6))
plt.bar(binomial_rates, max_vector, width=0.1, align='center')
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




####LISTENER TEST: SPEAKER TYPES#####

#vigilant vs credulous speaker type belief plots 

speaker_beliefs = np.sum(b_listener_belief_new, axis=1)
total_belief = np.sum(b_listener_belief_new)
relative_strengths = speaker_beliefs / (total_belief - speaker_beliefs)

types = ['Informative', 'Argumentative Up', 'Argumentative Down']

plt.figure(figsize=(10, 6))
plt.bar(types, relative_strengths)
plt.xlabel('Speaker Type')
plt.ylabel('Relative Strength')
plt.title('Vigilant Listener Beliefs About Speaker Types')
plt.grid(True)
plt.show()

#cred

speaker_beliefs = np.sum(a_listener_belief_new, axis=1)
total_belief = np.sum(a_listener_belief_new)
relative_strengths = speaker_beliefs / (total_belief - speaker_beliefs)

speaker_types = ['Informative', 'Argumentative Up', 'Argumentative Down']

plt.figure(figsize=(10, 6))
plt.bar(types, relative_strengths)
plt.xlabel('Speaker Type')
plt.ylabel('Relative Strength')
plt.title('Credulous Listener Beliefs About Speaker Types')
plt.grid(True)
plt.show()