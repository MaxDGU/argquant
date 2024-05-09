from agent import *
import plotnine 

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




# class for constructing the digraph between 1 listener and n speakers (10 here): checking for convergence after every update
class One_Way_Sim:
    def __init__(self, num_agents, rounds, rate, arg_prop, alpha):
        # num agents will be listeners (1) + speakers (n)
        self.num_agents = num_agents
        self.rate = rate
        self.arg_prop = arg_prop
        self.rounds = rounds
        self.listener = None
        self.speakers = []
        self.alpha = alpha
        self.agents = []
        self.speaker_types = None
    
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

        

    #listener lookup

    def create_listener_lookup(self):
        listener_likelihood_LU = np.zeros((len(self.speaker_types), len(binomial_rates), len(sentence_columns))) #3x9x32
        #creating the main (pre-computed) listener lookup used in updating 
        for r, rate in enumerate(binomial_rates):
            for i in range(len(sentence_columns)):
                for s,S in enumerate(self.speaker_types):
                    speaker = S[sentence_columns[i]].values #160.000 - p(o|u) ; probabilities of each observation, given utterance  
                    o_prior = setup[f'state_prob_theta_{rate}'].values #160,000 - p(o|r) ; probabilities of each observation, given rate
                    listener_likelihood_LU[s,r,i] = np.dot(speaker.T, o_prior) 
        return listener_likelihood_LU

    def run_simulation(self):
        speaker_types = create_speaker_lookups(alpha = self.alpha) #create speaker/listener LU's here to control for alpha 
        self.speaker_types = speaker_types
        listener_LU = self.create_listener_lookup()

        # create agents here
        for i in range(self.num_agents):
            speaker_type = np.random.choice([0, 1, 2], p=self.arg_prop)
            self.agents.append(Agent(agent_id= i, speaker_types = self.speaker_types, listener_LU = listener_LU, speaker_type = speaker_type, listener_type= 1))
        #place agents on digraph   
        self.create_fixed_network()
        #self.draw_network() #make sure it's correct 

        #initiate uni-lateral communication
        #should all speakers make the same observation and then produce utterances based on that?

        for i in range(1, self.rounds):
            for speaker in self.speakers:
                a = [x for x in range(len(observations))]
                state_idx = np.random.choice(a, p=setup[f"state_prob_theta_{self.rate}"].values)  # random draw from rate distribution
                state = observations[state_idx]
                utterance = speaker.Speaker(state)
                self.listener.update_belief_after_utterance(utterance)
            if i > 1 and i % 10 == 0:
                if self.check_for_convergence(i):  # if converged, exit loop, print round number
                    # print(f'Converged at round: {i}')
                    # print(f'final listener belief: {self.listener.get_mean_belief()}')
                    return self.get_mean_listener_error()
        return self.get_mean_listener_error()


def main():
    '''
    alpha = 10
    s = One_Way_Sim(11, 2, 0.5, [1,0,0], alpha = alpha)
    s.run_simulation()
    speaker_types = s.agents[0].speaker_types
    listener_LU = s.agents[0].listener_LU

    # ---------------------------------1) EXPECTED RATES-------------------------------------- #
    #get expected average belief, marginalized over rates and speaker types:
    #Should we also get average beliefs over all values of alpha here? Easy to do 

    rate_cols = [
        column for column in setup.columns if column.startswith("state_prob_theta")
    ]
    X = setup[rate_cols]  # P(o|r)

    # Fix the true rate
    rate_priors = np.zeros(len(binomial_rates))
    rate_priors[2] = 1

    # a) get utterance priors 
    
    u_prior = np.zeros((3,32)) #1: inf, 2: arg+, 3: arg-
    for i, s in enumerate(speaker_types):
        Y = s[sentence_columns]  # P(u|o)
        Z = np.dot(X.T, Y)  # P(u|r), 9x32
        u = np.dot(Z.T, rate_priors.T)  # P(u|SP1), 32x1
        u_prior[i] = u

    print(u_prior)

    # b) weigh average vigilant belief change across all utterances
    mean_vigilant_belief_by_speaker_type = np.zeros(3)
    for i, u in enumerate(sentence_columns):
        for t, s in enumerate(speaker_types):
            a = Agent(1, speaker_types, listener_LU, 0, 1)  # vigilant listener
            # update listener posterior, weight by p(u), average over all u
            a.update_belief_after_utterance(u)
            weighted_update = a.get_mean_belief() * u_prior[t, i]
            mean_vigilant_belief_by_speaker_type[t] += weighted_update

    print(f"vigilant mean belief at alpha = {alpha} : {mean_vigilant_belief_by_speaker_type}")
    # [2.71662063 4.9236158  3.1924758 ]


    # c) get average credulous beliefs across all utterances
    mean_credulous_belief_by_speaker_type = np.zeros(3)
    for i, u in enumerate(sentence_columns):
        for t, s in enumerate(speaker_types):
            a = Agent(1, speaker_types, listener_LU, 0, 0)   # cred listener
            a.update_belief_after_utterance(u)
            weighted_update = a.get_mean_belief() * u_prior[t, i]
            mean_credulous_belief_by_speaker_type[t] += weighted_update

    print(f"credulous mean belief :{mean_credulous_belief_by_speaker_type}")
    #[2.92666631 4.91263835 3.4672971 ]
    '''

    # --------------------------------2) SIMULATION-------------------------------------------- #
    # get average belief across (iterated) interaction, varying alpha and proportions of arg_speakers (now connected in a digraph network)
    # What we are trying to get: graph of increasing speaker argumentativity/alpha vs. (probably) increasing belief error
    # if we set rounds=2, then we get a single update posterior, otherwise testing with rounds == 100 and checking for convergence every 10 rounds.


    props_arg = [[1-x, x/2, x/2] for x in np.linspace(0,1,num=11)]
    cols = [x[1] + x[2] for x in props_arg]
    alpha_range = [1,2,4,8,16,32,64,128]

    def plot_errors(df):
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

    #rate = 0.7
    #prop = [1/3, 1/3, 1/3] #if fixing arg_prop, tweak alpha only 
    belief_errors_by_increasing_alpha = pd.DataFrame(np.zeros((len(alpha_range), len(binomial_rates))))
    belief_errors_by_increasing_alpha = belief_errors_by_increasing_alpha.astype('object')

    for r, rate in enumerate(binomial_rates):
        errors_in_rate = []
        for a, alpha in enumerate(alpha_range):
            for prop in props_arg:
                #how many agents should there be? account for variance of utterance production 
                s = One_Way_Sim(11, 100000, rate, prop, alpha)
                b_m = s.run_simulation()
                errors_in_rate.append(b_m)
            belief_errors_by_increasing_alpha[r][a] = errors_in_rate
    
    print(belief_errors_by_increasing_alpha)
    belief_errors_by_increasing_alpha.to_csv('mean_errors_by_increasing_alpha_and_rate.csv')
    #plot_errors(belief_errors_by_increasing_alpha)


if __name__ == "__main__":
    main()


#oops - 0 probability happened w/ speaker type 0 on observation [0, 0, 0, 0, 0]