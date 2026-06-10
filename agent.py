from logging import raiseExceptions
import numpy as np
from math import floor
from scipy.ndimage import convolve
from config import POMDPConfig
import random
import itertools as IT


class Agent:

    def __init__(self, pos_init, config: POMDPConfig):
        self.config = config
        self.r = config.r
        self.n = config.n

        # initial belief of mine distribution
        # self.mine_belief = np.full((config.n, config.n), config.rho_mine)
        self.mine_belief = np.zeros((config.n, config.n, 3))
        self.mine_belief[:,:,0] = 1 - config.rho_mine - config.rho_obj
        self.mine_belief[:,:,1] = config.rho_mine
        self.mine_belief[:,:,2] = config.rho_obj

        # self.object_belief = np.ones(n) * config.rho_obj
        self.position_belief = np.zeros((config.n, config.n))
        self.position_belief[pos_init[0], pos_init[1]] = 1

        self.actions = config.actions
        self.lambda_prox = config.lambda_prox
        self.d_min = config.d_min

        self.prob_thresh = config.prob_thresh
        self.beta = config.beta
        self.max_depth = config.max_depth

        self.delta_p = config.delta_p

        self.use_pos_update = config.use_pos_update

    def confusion(self, obs, true_class, d):
        eps = self.config.epsilon
        if true_class == 0:
            probs = [eps*d + (1-eps), (eps/2)*(1-d), (eps/2)*(1-d)]
        elif true_class == 1:
            probs = [eps*(1-d), ((1+eps)/2)*d + (1-eps)/2, ((1-eps)/2)*(1-d)]
        else:  
            probs = [eps*(1-d), ((1-eps)/2)*(1-d), ((1+eps)/2)*d + (1-eps)/2]
        return probs[obs]


    def update_belief_static(self, curr_pos_belief, curr_mine_belief, observations, prev_action):
        updated_pos = self.update_pos_belief(observations, curr_pos_belief, prev_action)
        updated_mine = self.update_mine_belief(updated_pos, curr_mine_belief, observations)
        return updated_pos, updated_mine

    def update_belief(self, observations, prev_action):
        self.position_belief = self.update_pos_belief(observations, self.position_belief, prev_action)
        self.mine_belief = self.update_mine_belief(self.position_belief, self.mine_belief, observations)

    def update_pos_belief(self, observations, position_belief, prev_action):

        update_belief = np.zeros((self.n, self.n))

        slip = self.config.slip_prob

        # before the slip, could have been in any of these 9 squares.
        kernel = np.full((3,3), slip / 8)
        kernel[1,1] = (1 - slip)
        
        # USE NUMPY CONVOLVE FUNCTION, REPLACE BELOW
        for row in range(self.n):
            for col in range(self.n):

                prob = position_belief[row, col]
                if prob != 0:

                    for displacement in self.actions:
                        r = row + prev_action[0] + displacement[0]
                        c = col + prev_action[1] + displacement[1]

                        if r < 0 or r >= self.n or c < 0 or c >= self.n:
                            continue

                        val = kernel[displacement[0]+1, displacement[1]+1] * prob 
                        
                        if self.use_pos_update:
                            val *= self.lambda_p(observations, np.array([r, c]))

                        if val < self.config.prob_thresh:
                            val = 0.0
                        
                        update_belief[r, c] += val 
        
        total = update_belief.sum()

        if total == 0:
            return position_belief
            # shouldnt happen

        return update_belief / total

    def lambda_p(self, observation, pos):

        product = 1.0

        for delta in self.delta_p[tuple(pos)]:
            y_p = None
            for d, obs in observation:
                if d[0] == delta[0] and d[1] == delta[1]:
                    y_p = obs
                    break
            if y_p is None:
                return 0.0


            loc = pos + delta
            sum_value = 0.0
            dist_ratio = 1 - np.sqrt(delta[0]**2 + delta[1]**2) / self.r

            for m_k in range(3):
                sum_value += self.mine_belief[loc[0], loc[1], m_k] * self.confusion(y_p, m_k, dist_ratio)

            product *= sum_value

        return product


    def update_mine_belief(self, position_belief, mine_belief, observations):
        
        likelihood = np.ones((self.n, self.n, 3))

        for row in range(self.n):
            for col in range(self.n):

                p_weight = position_belief[row, col]
                if p_weight == 0:
                    continue
  
                for delta, obs in observations:
                    dr, dc = delta
                    kr, kc = row + dr, col + dc

                    if kr < 0 or kr >= self.n or kc < 0 or kc >= self.n:
                        continue
                    
                    dist_ratio = 1 - np.sqrt(dr*dr + dc*dc) / self.r
                    if dist_ratio < 0:
                        continue

                    for m_k in range(3):
                        likelihood[kr, kc, m_k] += p_weight * self.confusion(obs, m_k, dist_ratio)

        updated_mine_belief = mine_belief * likelihood
        updated_mine_belief /= updated_mine_belief.sum(axis=2, keepdims=True)

        return updated_mine_belief

    def proximity_cost(self, action):
        
        object_prob =  1 - self.mine_belief[:,:,0]
        proximity = 0.0

        for row in range(self.n):
            for col in range(self.n):

                if object_prob[row,col] < self.prob_thresh:
                    continue

                marginal = 0.0
                for kr in range(-floor(self.d_min), floor(self.d_min)+1):
                    x = int(floor(np.sqrt(self.d_min*self.d_min - kr*kr)))
                    for kc in range(-x, x+1):
                        
                        r = row - kr
                        c = col - kc
                        if 0 <= r < self.n and 0 <= c < self.n:
                            marginal += self.position_belief[row, col]

                proximity += self.lambda_prox * object_prob[row, col] * marginal

        return proximity
 
    def entropy(self, pos_belief, mine_belief):

        entropy = 0.0
        for i in range(self.n):
            for j in range(self.n):
                
                p_pos = pos_belief[i,j]
                if p_pos >= self.prob_thresh:
                    entropy -= np.log(p_pos) * p_pos
                
                for v in [0,1,2]:
                    p_mine_k = mine_belief[i,j, v]
                    if p_mine_k >= self.prob_thresh:
                        entropy -= np.log(p_mine_k) * p_mine_k

        return entropy

    def expected_info_gain(self, action):

        entropy = self.entropy(self.position_belief, self.mine_belief)
        return entropy

        # expected_entropy = 0.0

        # for (row, col), observations in self.possible_obs.items():
            
        #     p_cell = self.position_belief[row,col]
        #     if p_cell < self.prob_thresh:
        #         continue
            
        #     for y in observations:
        #         pos_belief, mine_belief = self.update_belief_static(self.position_belief.copy(), self.mine_belief.copy(), y, action)

        #         p_y = self.probability_of_observation(y, (row,col), action)

        #         expected_entropy += p_y * p_cell * self.entropy(pos_belief, mine_belief)

        # return entropy - expected_entropy

    def probability_of_observation(self, observation, pos_belief, mine_belief, action):
        pass

    def lifted_cost(self, action):
        return self.proximity_cost(action) - self.expected_info_gain(action) 

    def get_action(self):

        # assume greedy approach for now, 
        # choose best action out of actions available now
        # later will be solved with Dynamic Programming

        best_score = np.inf
        best_action = self.actions[0]

        for action in self.actions:

            score = self.lifted_cost(action)

            if score < best_score:
                best_score = score
                best_action = action

        return best_action
            

