from agent import *

# class for constructing the digraph between 1 listener and n speakers (10 here): checking for convergence after every update
class One_Way_Sim:
    def __init__(self, num_agents, rounds, rate, arg_prop):
        # num agents will be listeners (1) + speakers (n)
        self.num_agents = num_agents
        self.rate = rate
        self.arg_prop = arg_prop
        self.rounds = rounds
        self.listener = None
        self.speakers = []
        self.agents = []

    # create agents
    # fix listener type as credulous or vigilant, vary only speaker type, according to p_arg ([p_inf, p_arg_up, p_arg_down])
    def create_agent(self, id, proportion_arg):
        speaker_type = np.random.choice([0, 1, 2], p=proportion_arg)
        return Agent(id, speaker_type, 1)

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

    def check_for_convergence(self, round):
        epsilon = 0.00005  # needs to be tweaked empirically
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
        # create agents here
        self.agents = [
            self.create_agent(i, self.arg_prop) for i in range(self.num_agents)
        ]
        self.create_fixed_network()

        for i in range(1, self.rounds):
            for speaker in self.speakers:
                a = [x for x in range(len(observations))]
                state_idx = np.random.choice(
                    a, p=setup[f"state_prob_theta_{self.rate}"].values
                )  # random draw from rate distribution
                state = observations[state_idx]
                utterance = speaker.Speaker(state)
                self.listener.update_belief_after_utterance(utterance)
            if i > 1 and i % 10 == 0:
                if self.check_for_convergence(
                    i
                ):  # if converged, exit loop, print round number
                    # print(f'Converged at round: {i}')
                    # print(f'final listener belief: {self.listener.get_mean_belief()}')
                    return self.get_mean_listener_error()
        return self.get_mean_listener_error()


def main():

    # ---------------------------------1) EXPECTED RATES-------------------------------------- #
    #get expected average belief, marginalized over rates and speaker types:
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
            a = Agent(1, 0, 1)  # vigilant listener
            # update listener posterior, weight by p(u), average over all u
            a.update_belief_after_utterance(u)
            weighted_update = a.get_mean_belief() * u_prior[t, i]
            mean_vigilant_belief_by_speaker_type[t] += weighted_update

    print(f"vigilant mean belief :{mean_vigilant_belief_by_speaker_type}")
    # [2.71662063 4.9236158  3.1924758 ]


    # c) get average credulous beliefs across all utterances
    mean_credulous_belief_by_speaker_type = np.zeros(3)
    for i, u in enumerate(sentence_columns):
        for t, s in enumerate(speaker_types):
            a = Agent(1, 0, 0)  # cred listener
            a.update_belief_after_utterance(u)
            weighted_update = a.get_mean_belief() * u_prior[t, i]
            mean_credulous_belief_by_speaker_type[t] += weighted_update

    print(f"credulous mean belief :{mean_credulous_belief_by_speaker_type}")
    #[2.92666631 4.91263835 3.4672971 ]



    # --------------------------------2) SIMULATION-------------------------------------------- #
    # get average belief across (iterated) interaction, varying proportions of arg_speakers (now connected in a digraph network)
    # What we are trying to get: graph of increasing speaker argumentativity vs. (probably) increasing belief error
    # if we set rounds=2, then we get a single update posterior, otherwise testing with rounds == 100 and checking for convergence every 10 rounds.



    props_arg = [[1-x, x/2, x/2] for x in np.linspace(0,1,num=11)]
    time_series_to_plot = {}
    cols = [x[1] + x[2] for x in props_arg]

    rate = 0.3
    for i, prop in enumerate(props_arg):
        # if we set rounds=2, then we get a single update posterior
        s = One_Way_Sim(11, 50, rate, prop)
        b_m = s.run_simulation()
        time_series_to_plot[cols[i]] = b_m

    print(time_series_to_plot)
    # plot this is as a graph
    # plot as x(arg_proportion), y(mean belief)
    plt.figure(figsize=(10, 6))
    keys = list(time_series_to_plot.keys())
    values = list(time_series_to_plot.values())

    plt.plot(keys, values, marker="x", linestyle="-", color="blue")  # Line with markers

    plt.xlabel("Ratio of Argumentative Neighbors")
    plt.ylabel("Mean Belief")
    plt.title("Mean Belief Error by Increasing Neighbor Argumentativity")
    plt.show()

    # print(s.listener.get_belief(), s.listener.get_mean_belief())


if __name__ == "__main__":
    main()
