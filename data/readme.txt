- mean_errors_to_plot17.csv : generated from 'agent_complex_parallel_new.py' (on GH), 
contains an 11x11 matrix where columns are increasing rates from 0-1 of listener vigilance 
and rows are increasing rates from 0-1 of speaker argumentativity. 
Beliefs are averaged over 100 trials for each ratio cell (detailed in the Python file).

- mean_errors_to_plot_smpl18.csv : generated from 'agent_simple_new.py' (on GH)
contains an 11x11 matrix where columns are increasing rates from 0-1 of listener vigilance 
and rows are increasing rates from 0-1 of speaker argumentativity. 
Beliefs are averaged over 1000 trials for each ratio cell (detailed in the Python file).

*-* gen_listener_plot.py : generates the 'complex_behavior1.png' plot. 
This calculates the mean belief update from an initial vigilant versus naive listener and charts over all possible utterances in order of increasing expected rate argumentativity. 
The puzzling part here (as you'll see from the plot) is that there is no significant delta in listener types except for phrases involving 'some'. 
The same behavior was observed for the simple language case. Wondering if I'm doing something wrong here, but also realizing that 'some' introduces the most vagueness and so perhaps 
                        we simply need to add more vague quantifiers for this effect to be more noticeable? 
