# Goal
In this project, we instantiate RSA agents with varying informative and argumentative social goals on a random network, and observe the spread of misinformation while varying the proportion of vigilant listeners and argumentative speakers.

# Running simulations
To fully examine the behavior of our agents and the resulting spread of misinformation, we analyze 3 different levels of interaction: 
1) the Dyad: 1 listener, 1 speaker
2) the Digraph: 1 listener, multiple (10) speakers
3) the Random Network: 10 agents who alternate between speaker, listener roles

To run the complex language in the random network simulation, run agent_complex_parallel_new.py;
to run the complex language in the Digraph simulation, run DiGraph.py;
to observe the resulting listener/speaker behavior plots on ambiguous samples/utterances, run Dyadic_Behavior.py

# File overview
* `agent.py`: implementation and technical overview of the RSA agent model lives here 
* `simulation.py`: specifications and implementation of the network simulation live here 
* `argquant1.5.ipynb` pulls from `agent.py` and `simulation.py` to test behavior - plotting functions to observe behavior live here as well.
* `generate-setup.py`: code for generating the 2 main lookup files (`RSArgNet-statePrior-lookup.csv`, `RSArgNet-infor-argSrt-lookup.csv`)
## Data 
Speaker and utterance informativity/argumentativity lookup files of the languages live here. 
* `RSArgNet-statePrior-lookup.csv`: main truth table lookup for all possible observations (160,000 complex and 11 simple)
* `RSArgNet-infor-argSrt-lookup.csv`: main info/arg strength lookup for all possible utterances (32 complex and 8 simple)
* `SP1...SP3_LU_probnorm_exp.csv`: speaker lookup tables with normalized probabilities: $p(u|o)$ for each of the 3 distinct speaker types
  * SP1: informative, SP2: argumentative (high), SP3: argumentative (low)

## Figures
Plots, GIF's of opinion dynamics. 








