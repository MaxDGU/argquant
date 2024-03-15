This description gives a technical (non-verbal) overview of where files live and what they contain. A more thorough write-up of the problem description and initial results in the ArgQuant overleaf). 

2 main lookup files: 
- 'sentence_arginfo': _RSArgNet-info-argSrt-lookup.csv: the main argumentativity/informativity lookup table for all 32 utterance types 
- 'setup': RSArgNet-statePrior-lookup.csv: the main prior probability/truth table for all possibly observable samples
*note*: the setup/arginfo files for the simple language are named w/ '..._smpl' 

2 languages/experimental setups:
**simple**: 1 observed number (0-10) -> 11 possible observations -> 8 possible utterances of (1 quantifier (some, all, most, none), 1 boolean (right, wrong)) (eg. 'some|right')
(all files with the _smpl appendage belong to this language)
**complex**: 5 observed numbers (0-10) -> 161,051 possible observations -> 32 possible utterances of (2 quantifiers (some, all, most, none), 1 boolean) (eg. 'some|some|right')  
(all files without the _smpl appendage belong to this language)

2 ways of quantifiying argumentativity:
expected rate: (denoted as exp_rate): derived from 
log-likelihood: (denoted as argStr_for_0.8): defined as log-likelihood of h0 versus h1 (alternative)

**speaker model:**
speaker types (inf, arg_up, arg_down are instantiated with set informativity / argumentativity) as follows:
informative: phi = 1, arg = 0, alpha = 1.5
argup: phi = 0.65, arg = 1 (polarisation), alpha = 1.5
argdown: phi = 0.65, arg = -1 (anti-polarisation), alpha = 1.5
*Once these speaker type files are generated, just read them in from csv after*

**Listener model:**
listener types (vigilant, credulous)
belief matrix is held an initially flat matrix across the 9 distinct world rates and 3 speaker types. vigilant listeners marginalize uncertainty across the 3 speaker types, the (160,000 or 11, depending on language)
observations, and the 9 world rates, while credulous listeners marginalize while naively maintaining beliefs in only informative speakers (behavior for all 3 parameters can be observed at the utterance level). 

**Simulation:**
We construct a Erdos-Renyi-Gilbert network of RSA agents instantiating the above protocols. We initialize 20 agents
as nodes on the graph, with connection probability = 0.9. Dyadic interactions are simulated randomly, over 1000
rounds, one at a time between neighboring agents. In each round, we randomly sample a graph edge and assign a speaker
role and a listener role to each agent on the edge’s vertices. The speaker observes a sample randomly generated from the
probability distribution informed by the world rate, which is fixed at the beginning of the simulation (we set r = 0.5). 
According to the RSA model defined above, the speaker then selects an utterance from their softmax utilities, given the rate.
This utterance is passed to the listener, who then updates their beliefs across world rates and (if vigilant) speaker types based
on the informational and argumentative content of the utterance, as shown above. The final posterior beliefs are stored in each agents memory and measured against the ground truth after simulation results have been averaged.








