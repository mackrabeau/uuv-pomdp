# from grid import Grid, Vector
from math import floor
from typing import Any

from scipy.integrate._ivp.radau import P
from agent import Agent

import numpy as np
import random as rnd

from config import POMDPConfig

class Environment:

    def __init__(self, config: POMDPConfig):

        # grid size
        self.n = config.n

        # detection radius
        self.r = config.detection_radius

        # false observation probability (from confusion matrix)
        self.EPSILON = config.epsilon

        # prob of a cell having a mine and object 
        self.RHO_MINE, self.RHO_OBJ = config.rho_mine, config.rho_obj

        self.rng = np.random.default_rng(seed = config.seed)

        self.grid = np.array( self.rng.choice([0, 1, 2], size = (self.n, self.n), 
                    p = [1 - self.RHO_MINE - self.RHO_OBJ, self.RHO_MINE, self.RHO_OBJ]))

        self.actions = config.actions

        self.neighbours = self._precompute_neighbours()
        self.observeation_probs = self._precompute_observation_probs()
        # self.transition = self._precompute_transition()

        # initial posiiton of UUV
        self.uuv_position = np.array([self.n // 2, self.n // 2])

        # ==== slip probability constants ====
        self.SLIP_PROB = config.slip_prob
        self.SLIP_DIST = [1 - self.SLIP_PROB] + [self.SLIP_PROB / 8] * 8

        # ==== agent ====
        self.agent = Agent(self.uuv_position, config)


    def _precompute_neighbours(self):

        neighbours = {}

        for row in range(self.n):
            for col in range(self.n):
                
                neighbours[(row,col)] = []

                for j in [-1, 0, 1]:
                    for i in [-1, 0, 1]:

                        if row + i >= 0 and row + i < self.n and col + j >= 0 and col + j < self.n:
                            neighbours[(row,col)] += [(row + i, col + j)]
        return neighbours

    def _precompute_observation_probs(self):

        observations = {}

        # loop over coordinates of a circle of radius r  
        for row in range(-self.r, self.r + 1):

            # can represent j as a function of i as
            # row^2 + col^2 <= r^2
            # col <= sqrt( r^2 - row^2 )
            x = floor(np.sqrt(self.r * self.r - row*row))
            for col in range(-x, x + 1):

                delta = np.array([row, col]) 
                delta_norm = np.linalg.norm(delta)

                if delta_norm > self.r: # this should always false
                    print("logic errror")
                    continue
                
                d = 1 - delta_norm / self.r
                # d = 1

                # NO OBJECT, m_{pt_delta} = 0
                observations[tuple(delta), 0] = [
                    self.EPSILON * d + (1- self.EPSILON),
                    self.EPSILON * (1- d) / 2,
                    self.EPSILON * (1- d) / 2
                ]

                # MINE, m_{pt_delta} = 1
                observations[tuple(delta), 1] = [
                    self.EPSILON * (1- d),
                    (d * (1 + self.EPSILON) + 1 - self.EPSILON) / 2,
                    (1 - d) * (1 - self.EPSILON) / 2
                ]

                # OBJECT (NOT MINE), m_{pt_delta} = 2
                observations[tuple(delta), 2] = [
                    self.EPSILON * (1- d),
                    (1 - d) * (1 - self.EPSILON) / 2,
                    (d * (1 + self.EPSILON) + 1 - self.EPSILON) / 2
                ]

        return observations

    def _precompute_transition(self):

        pass

    def transition(self, action):

        slip_cell_idx = self.rng.choice(9, p=self.SLIP_DIST)
        self.uuv_position += action + self.actions[slip_cell_idx]

        for i in range(len(self.uuv_position)):
            if self.uuv_position[i] < 0:
                self.uuv_position[i] = 0
            elif self.uuv_position[i] >= self.n:
                self.uuv_position[i] = self.n - 1

    def step(self):
        observations = self.create_observations()
        action = self.agent.get_action(observations)
        self.transition(action)
        return observations

    def create_observations(self):
        y = []
        # same logic when precomputing observations
        for row in range(- self.r, self.r + 1):
            x = floor(np.sqrt(self.r * self.r - row*row))
            for col in range(-x, x + 1):
                
                delta = np.array([row,col])
                pos_delta = self.uuv_position + delta

                # make sure object is in the grid
                if pos_delta[0] >= self.n or pos_delta[0] <  0 or pos_delta[1] >= self.n or pos_delta[1] <  0:
                    continue
                
                # choose object from precomputed distribution
                object = self.rng.choice(3, p=self.observeation_probs[tuple(delta), int(self.grid[pos_delta[0], pos_delta[1]]) ])

                y.append([delta, object])
        return y

    def print_observations(self, observations):
        obs_by_pos = {}
        for delta, obj in observations:
            pos = tuple(self.uuv_position + delta)
            obs_by_pos[pos] = obj

        for row in range(self.n):
            line = "[ "
            for col in range(self.n):
                if np.array_equal([row, col], self.uuv_position):
                    line += "X"
                elif (row, col) in obs_by_pos:
                    line += str(obs_by_pos[(row, col)])
                else:
                    line += " "
                
                if col < self.n - 1:
                    line += " "
            print(line + "]")

