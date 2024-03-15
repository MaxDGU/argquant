# Goal
In this project, we instantiate RSA agents with varying informative and argumentative social goals on a random network, and observe the spread of misinformation under varying conditions.
Our operating thesis is that increasing vagueness in language results in implicatures which can exacerbate the spread of misinformation. Thus, we have two languages: a simple language consisting of a single quantifier, and a complex language consisting of a double quantifier (allowing for more vagueness in RSA expression). 

# Running simulations
To run the full complex language simulation, run agent_complex_parallel_new.py 
and to run the full simple language simulation, run agent_simple_new.py. 

# File overview
* Agent.Py: implementation and technical overview of the RSA agent model lives here 
* Simulation.Py: specifications and implementation of the network simulation live here 
* Argquant1.5.ipynb pulls from Agent.Py and Simulation.Py to test behavior - plotting functions to observe behavior live here as well.
* Generate-setup.py: code for generating the 2 main lookup files (RSArgNet-statePrior-lookup.csv, RSArgNet-infor-argSrt-lookup.csv)
## Data 
Speaker and utterance informativity/argumentativity lookup files of the languages live here. 
* RSArgNet-statePrior-lookup.csv: main truth table lookup for all possible observations (160,000 complex and 11 simple)
* RSArgNet-infor-argSrt-lookup.csv: main info/arg strength lookup for all possible utterances (32 complex and 8 simple)
* SP1...SP3_LU_probnorm_exp.csv: speaker lookup tables with normalized probabilities: p(u|o) for each of the 3 distinct speaker types
  * SP1: informative, SP2: argumentative (high), SP3: argumentative (low)

## Figures
Plots, GIF's of opinion dynamics. 








