#TIME SERIES OF AGENT BELIEFS OVER SIMULATION 
from agent import *
from Simulation import * 
# **world rate set in Simulation class**

rates = [3]

for rate in rates: 
    #for now, do this without marginalizing over all possible listener/speaker ratios (think about later)
    s = Simulation(rate/10, 10, 1000, [.5, .5], [1/3, 1/3, 1/3])
    mean_beliefs = s.run_simulation()
    #mean_beliefs -> [[10 agents' mean beliefs]...(recorded every 10 trials)] (100x10)
    mean_beliefs = np.array(mean_beliefs)

    sns.set(style="whitegrid", context='talk')
    plt.figure(figsize=(15, 8))

    for i in range(mean_beliefs.shape[1]):  # Assuming 10 agents
        plt.plot(range(1, mean_beliefs.shape[0] + 1), mean_beliefs[:, i], label=f'Agent {i+1}')

    #true mean belief 
    plt.axhline(y=rate, color='r', linestyle='--', label='True Mean Belief')

    plt.xlabel('Trial Intervals')
    plt.ylabel('Mean Belief')
    plt.title('Mean Beliefs of Agents Over Trials')
    plt.legend()  
    plt.show()

    s.draw_network_colored()


'''
#MAIN SIMULATION

errors_to_plot = pd.DataFrame(columns = percent_vigilant, index = x_labels) 
for p_l in test_suite_listeners:
    vig_rate = p_l[1]
    errors_by_listener = []
    for p_s in test_suite_speakers:
        s = Simulation(10, 1000, p_l, p_s)
        error = s.run_simulation()  
        #reach in here to Sim() <- agents <- get_belief <- get mean belief 

        errors_by_listener.append(error)

    print(errors_by_listener, len(errors_by_listener))
    errors_to_plot[vig_rate] = errors_by_listener
'''
