from agent import *
#import plotnine 
import pandas as pd
import itertools

def generate_simplex_combinations(step=0.1):
    base_combinations = []
    for inf in range(0, int(1/step) + 1):
        for arg_plus in range(0, int(1/step) + 1):
            for arg_minus in range(0, int(1/step) + 1):
                if inf * step + arg_plus * step + arg_minus * step == 1:
                    base_combinations.append([round(inf * step,1), round(arg_plus * step,1), round(arg_minus * step,1)])

    all_combinations = set()
    for combo in base_combinations:
        permutations = itertools.permutations(combo)
        for perm in permutations:
            all_combinations.add(perm)

    return list(all_combinations)



def plot_errors(df, cols):
        #df = df.drop('Unnamed: 0', axis=1)
        sns.set_style("whitegrid")
        plt.figure(figsize=(10, 6))
        palette = sns.light_palette("navy", n_colors=len(df.columns))

        # each alpha-valued sim is a line in the plot
        for i, column in enumerate(df.columns):
            sns.lineplot(x=cols, y=df[column], label=column, color=palette[i])

        plt.xlabel('Argumentative Speaker Ratio')
        plt.ylabel('Mean Belief Error')
        plt.title('Belief Error by Increasing Alpha and Argumentative Proportion')
        plt.legend(title='Alpha', loc='center left', bbox_to_anchor=(1, 0.5), frameon=False)

        plt.tight_layout(rect=[0, 0, 0.85, 1])  
        plt.show()
        plt.savefig('mean_errors_over_alphas.png')

#SPEAKER LOOKUPS#

def create_speaker_lookups(alpha):
    def create_speaker_lookup(df, phi, alpha = alpha, arg = 1):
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
    return [s1,s2,s3]


#listener lookup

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




# class for constructing the digraph between 1 listener and n speakers (10 here): checking for convergence after every update
class One_Way_Sim:
    def __init__(self, num_agents, rounds, rate, arg_prop, alpha, listener_type):
        # num agents will be listeners (1) + speakers (n)
        self.listener_type = listener_type
        self.num_agents = num_agents
        self.rate = rate
        self.arg_prop = arg_prop
        self.rounds = rounds
        self.listener = None
        self.speakers = []
        self.alpha = alpha
        self.agents = []
        self.speaker_types = None
        self.simID = None
    
    # create a non-random network aka Digraph
    def create_fixed_network(self):
        G = nx.DiGraph()
        for agent in self.agents:
            G.add_node(agent.agent_id, agent=agent)
            if agent.agent_id == 0:
                self.listener = agent
            else:
                self.speakers.append(agent)

        for speaker in self.speakers:
            G.add_edge(speaker.agent_id, self.listener.agent_id)

        self.network = G

    def draw_network(self):
        pos = nx.spring_layout(self.network) 
        nx.draw(self.network, pos, with_labels=True)

        labels = nx.get_edge_attributes(self.network, 'weight')
        nx.draw_networkx_edge_labels(self.network, pos, edge_labels=labels)
        plt.show()

    def check_for_convergence(self, round):
        epsilon = 0.000005  # needs to be tweaked empirically
        if abs(self.listener.diffs[round] - self.listener.diffs[round - 1]) < epsilon:
            return True
        else:
            return False

    def get_mean_listener_error(self):
        mean_belief = self.listener.get_mean_belief()
        rate = self.rate * 10
        error = abs(mean_belief - rate)
        return error

        

    

    def run_simulation(self):
        
        p_inf = round(self.arg_prop[0], 2)
        self.simID = f'{self.rate}_{self.alpha}_{p_inf}_{self.listener_type}'
        #record intra-sim, errors and belief at every round!!!
        errors_by_round = pd.DataFrame(columns = ['Round', 'Belief', 'Error'], dtype=object)
        #errors_by_round['Belief'] = errors_by_round['Belief'].astype(object)

        speaker_types = create_speaker_lookups(alpha = self.alpha) #create speaker/listener LU's here to control for alpha 
        self.speaker_types = speaker_types
        listener_LU = create_listener_lookup(speaker_types)

        # create agents here
        for i in range(self.num_agents):
            speaker_type = np.random.choice([0, 1, 2], p=self.arg_prop)
            self.agents.append(Agent(agent_id= i, speaker_types = self.speaker_types, listener_LU = listener_LU, speaker_type = speaker_type, listener_type= self.listener_type))
        self.create_fixed_network()

        #initiate uni-lateral communication
        #should all speakers make the same observation and then produce utterances based on that?

        #lookup_df has KEYS(SIMID): VALUES (alpha, rate, proportion, listener_type)
        lookup_df = pd.DataFrame(columns = ['alpha', 'rate', 'proportion', 'listener_type'])
        lookup_df.loc[self.simID] = [self.alpha, self.rate, self.arg_prop, self.listener_type]

        for i in range(self.rounds):
            #new round ID for every round
            round_id = self.simID + '_' + str(i)
            for speaker in self.speakers:
                a = [x for x in range(len(observations))]
                state_idx = np.random.choice(a, p=setup[f"state_prob_theta_{self.rate}"].values)  # random draw from rate distribution
                state = observations[state_idx]
                utterance = speaker.Speaker(state)
                self.listener.update_belief_after_utterance(utterance)
                #to-do: also try wrapping this as a full belief, not summed 
                listener_belief = self.listener.get_belief()
                #data_df has KEY (SIMID): VALUES (round, belief, error)
                #to-do replace this with a roundID - should it be unique? 
                errors_by_round.at[round_id, 'Round'] = i
                errors_by_round.at[round_id, 'Belief'] = listener_belief
                errors_by_round.at[round_id, 'Error'] = self.get_mean_listener_error()
                

                if i > 1 and i % 100 == 0:
                    if self.check_for_convergence(i):  # if converged, exit loop, print round number
                        # print(f'Converged at round: {i} with final listener belief: {self.listener.get_mean_belief()}')
                        return lookup_df, errors_by_round
        return lookup_df, errors_by_round
        






def main():
    #one sim, each has a sim_ID, combine w round_ID, get sim_round ID
    #TO-DO: 1) do the loop over parameters (rate, prop, alpha, vig);
    #       2) save all results into 1 data CSV, 1 LU CSV

    #initial test 
    #a = One_Way_Sim(10, 1000, 0.3, [1/7, 3/7, 3/7], 64, 1)
    #lookup_df, data_df = a.run_simulation()
    #lookup_df.to_csv('lookup3.csv')
    #data_df.to_csv('data3.csv')

    
    alpha_range = [1,2,4,8,16,32,64,128]
    #to-do: interpolate over simplex of proportions 

    #props_arg = [[1-x, x/2, x/2] for x in np.linspace(0,1,num=11)]
    proportions = generate_simplex_combinations()
    listener_types = [0,1]
    rounds = 1000
    num_agents = 11 #10 speakers, 1 listener
    data_frames = []
    lookup_frames =[]
    for listener_type in listener_types: # x2
        for r, rate in enumerate(binomial_rates): # x9 
            for a, alpha in enumerate(alpha_range): # x8
                for prop in proportions: # x 66
                    #how many agents should there be? account for variance of utterance production 
                    s = One_Way_Sim(num_agents, rounds, rate, prop, alpha, listener_type)
                    lookup_frame, data_frame = s.run_simulation()
                    data_frames.append(data_frame)
                    lookup_frames.append(lookup_frame)

    final_lookup = pd.concat(lookup_frames)
    final_data_frame = pd.concat(data_frames) # 9504 DF simulations in total 
    final_data_frame.to_csv('final_data_frame_digraph.csv')
    final_lookup.to_csv('final_lookup_digraph.csv')

if __name__ == "__main__":
    main()


