import numpy as np
import math
import pandas as pd
import itertools

#######################################################################
## helper functions
#######################################################################

def generate_combinations_dataframe(N, M):
    """
    Generate a Pandas DataFrame with N columns (x_1, ..., x_N).
    Each row contains all combinations of integers from 0 to M for each column.

    Parameters:
    N (int): Number of columns.
    M (int): Maximum integer value in each column (from 0 to M).

    Returns:
    pd.DataFrame: DataFrame containing all combinations.
    """

    # Generate column names
    column_names = [f'x_{i+1}' for i in range(N)]

    # Generate all combinations
    combinations = itertools.product(range(M + 1), repeat=N)

    # Create the DataFrame
    df = pd.DataFrame(combinations, columns=column_names)

    return df

# Example usage
N = 2   # number of students
M = 3  # number of questions
df = generate_combinations_dataframe(N, M)
df.head(10)  # Display the first 10 rows for brevity

#######################################################################

def binomial_probability(S, N, Theta):
    """
    Calculate the joint probability of observing each count in S
    when flipping a biased coin N times with bias Theta.

    Parameters:
    S (list): List of integer counts.
    N (int): Total number of flips.
    Theta (float): Probability of heads (success).

    Returns:
    float: The joint probability of observing each count in S.
    """

    def binomial_coeff(n, k):
        """Calculate the binomial coefficient."""
        return math.comb(n, k)

    def probability(k, n, theta):
        """Calculate the binomial probability."""
        return binomial_coeff(n, k) * (theta ** k) * ((1 - theta) ** (n - k))

    joint_probability = 1
    for s in S:
        joint_probability *= probability(s, N, Theta)

    return joint_probability

# Example usage
S = [12, 9, 9, 3, 9]
N = 12
Theta = 0.85
binomial_probability(S, N, Theta)

#######################################################################

def add_binomial_probabilities(df, total_flips, theta):
    """
    Add a column to the DataFrame containing the binomial probabilities.

    Parameters:
    df (pd.DataFrame): DataFrame with combinations of integers.
    total_flips (int): Total number of coin flips (N in binomial_probability function).
    theta (float): Probability of heads (Theta in binomial_probability function).

    Returns:
    pd.DataFrame: The updated DataFrame with a new column for binomial probabilities.
    """
    x_columns = df.filter(like='x_')

    # Define a helper function to apply to each row
    def calculate_probability(row):
        S = row.tolist()  # Convert the row to a list
        return binomial_probability(S, total_flips, theta)

    # Apply the function to each row and add the results as a new column
    df['state_prob_theta_'+str(theta)] = x_columns.apply(calculate_probability, axis=1)
    return df

#######################################################################

## define semantics, quantifiers and predicates
semantics = {
    'all'  : lambda x, N : int(x == N),
    'some' : lambda x, N : int(x >= 1),
    'none' : lambda x, N : int(x == 0),
    'most' : lambda x, N : int(x > N/2)
}
quantifiers = list(semantics.keys())
predicates  = ["right", "wrong"]

#######################################################################

def get_truth_value(S, sentence, M):
    """
    Compute truth values for a situation S, a sentence, and a
    maximum number M of successes.

    Parameters:
    S (list of integers): Number of successes for each unit.
    sentence (str): Sentence in the form "most|some|right".
    M (int): Maximum possible number of successes (number of flips).

    Returns:
    TV_outer: Truth value of the sentence.
    """
    q_outer, q_inner, predicate = sentence.split("|")
    S = S if predicate == "right" else [M - s for s in S]
    TV_inner = [semantics[q_inner](s,M) for s in S]
    TV_outer = semantics[q_outer](sum(TV_inner), len(TV_inner))
    return(TV_outer)

# Example usage
S = [0,1,3,2,2]
S = [1,0,0,3,2]
sentence = "most|all|wrong"
M = 3
get_truth_value(S, sentence, M)

#######################################################################

def add_semantics(df, M):
    """
    Add columns to the DataFrame for each element in the Cartesian product
    of quantifiers X quantifiers X predicates.
    Fill the rows for each new column with the corresponding truth-values.

    Parameters:
    df (pd.DataFrame): Input DataFrame.
    M (integer): Maximum number of successes.

    Returns:
    pd.DataFrame: The updated DataFrame.
    """
    # Cartesian product of the sets
    all_sentences = itertools.product(quantifiers, quantifiers, predicates)
    x_columns = df.filter(like='x_')

    # Add new columns
    for sentence in all_sentences:
        column_name = '|'.join(sentence)
        df[column_name] = x_columns.apply(lambda row: get_truth_value(row.tolist(), column_name, M), axis=1)

    return df


#######################################################################
## create look up for situations, priors and semantics
#######################################################################

# TODO: add column(s) for N and M information

def create_lookup_situations_priors_semantics(N=5, M=10):

    # Generate all situation
    df_combinations = generate_combinations_dataframe(N, M)

    # Add columns with binomial probabilities
    # TODO: refactor for other sets of rate parameters
    df_with_probabilities = add_binomial_probabilities(df_combinations, M, 0.1)
    df_with_probabilities = add_binomial_probabilities(df_with_probabilities, M, 0.2)
    df_with_probabilities = add_binomial_probabilities(df_with_probabilities, M, 0.3)
    df_with_probabilities = add_binomial_probabilities(df_with_probabilities, M, 0.4)
    df_with_probabilities = add_binomial_probabilities(df_with_probabilities, M, 0.5)
    df_with_probabilities = add_binomial_probabilities(df_with_probabilities, M, 0.6)
    df_with_probabilities = add_binomial_probabilities(df_with_probabilities, M, 0.7)
    df_with_probabilities = add_binomial_probabilities(df_with_probabilities, M, 0.8)
    df_with_probabilities = add_binomial_probabilities(df_with_probabilities, M, 0.9)

    # Add columns with semantics
    df = add_semantics(df_with_probabilities, M)

    # Add situation types
    relevant_columns = [col for col in df.columns if '|' in col]
    group_ids = df.groupby(relevant_columns).ngroup()
    df['situation_type'] = group_ids

    return(df)

lu_sps = create_lookup_situations_priors_semantics(5, 10)

#######################################################################
## create lookup for informativity and arg-strenght
##
## calculate informativity of each message
##
## NB: informativity of a message/utterance can be calculated from
##     literal listener and utilities like so:
##     - P_LL(t | u) \propto S(t,u) * P(t)
##       where P(t) is prior for state t, and S(t,u) \in [0;1]
##       is the truth-value of u in t
##     - speaker utility:
##       U(t,u) = log P_LL(t | u)
##              = log S(t,u)  - log \sum_{t'} S(t', u) [ass. flat P(t)]
## Important: informativity depends on:
##    1. set of states / partition on states (QUD)
##    2. state priors
## Assume here: QUD = which of all atomic states are we in?
##    + flat priors on these
##
##
## calculate argumentative strength for each message / utterance
##   as "weight of evidence" for pair of competing hypothesis Theta1,
##   Theta2, which are Bernoulli rates:
##
##     ArgStr(u) = log[ P(u is true | Theta1) / P(u is true | Theta2) ]
##
##     where P(u is true | Theta) = \sum_{t} S(t,u) P(t | Theta)
#######################################################################

# add mean situation probability (assuming flat prior over rates)


# testing function
def get_argStr_message(sentence, pro = 0.8, con = 0.2):
    state_probs_pro = lu_sps['state_prob_theta_' + str(pro)].values
    state_probs_con = lu_sps['state_prob_theta_' + str(con)].values
    TVs = lu_sps[sentence].values
    argStr = np.log(np.sum(state_probs_pro * TVs)) - np.log(np.sum(state_probs_con * TVs))
    return(argStr)

    get_argStr_message("all|all|right", pro = 0.8, con = 0.2)


def create_lookup_infArg(lu_sps):

    # Compute informativity
    ### informativity based on flat prior over situations
    filtered_columns = lu_sps.filter(regex='\|')
    informativity = filtered_columns.sum() / len(lu_sps)
    ### informativity based on flat prior over rates / world states
    situation_priors = [col for col in lu_sps if col.startswith("state_prob_theta_")]
    mean_situation_prior = lu_sps[situation_priors].mean(axis=1)
    informativity_meanRatePrior = (filtered_columns.mul(mean_situation_prior, axis=0)).sum().values

    # Add informativity
    infoArg_lookUp = pd.DataFrame({
        'sentence': informativity.index,
        'informativity': - np.log(informativity.values),
        'informativity_meanRatePrior': -np.log(informativity_meanRatePrior)
    })

    # Compute and add argStr
    prob_true_H0 = (filtered_columns.mul(lu_sps['state_prob_theta_0.8'], axis=0)).sum().values
    prob_true_H1 = (filtered_columns.mul(lu_sps['state_prob_theta_0.2'], axis=0)).sum().values
    infoArg_lookUp['argStr_for_0.8'] = np.log(prob_true_H0) - np.log(prob_true_H1)

    return(infoArg_lookUp)

lu_ia = create_lookup_infArg(lu_sps)

#######################################################################
## store look-up tables
#######################################################################

lu_sps.to_csv('~/Desktop/RSArgNet-statePrior-lookup.csv', index=False)
lu_ia.to_csv('~/Desktop/RSArgNet-infor-argSrt-lookup.csv', index=False)
